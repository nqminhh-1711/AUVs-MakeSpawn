"""Objective/routing tests plus real CPU learning tests for both retained models."""
import contextlib
import heapq
import io
import itertools
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch
from stable_baselines3.common.env_checker import check_env
from stable_baselines3.common.buffers import NStepReplayBuffer
from gymnasium import spaces

from auv_astar_edge_delay import Grid, UnderwaterEnvironment, astar_edge_delay, compute_grid_transition_delay
from auv_ga_ndqn import GANDQNAlgorithm
from auv_qrdqn_ga import GA_QRDQNAlgorithm
from dataset_makespan import _checksum, generate_scenario, load_scenario, save_scenario
from makespan_rl import Incumbent, UWSNTaskAllocationEnv
from routing_makespan import RoutingEvaluator, genetic_assignment, route_delay

MATRIX = np.array([[0, 2, 8, 3], [7, 0, 4, 5], [1, 6, 0, 2], [9, 3, 7, 0]], dtype=float)


class RoutingTests(unittest.TestCase):
    def test_single_sensor_includes_outbound_and_return(self):
        evaluator = RoutingEvaluator(MATRIX, 2)
        delay, route = evaluator.path([1])
        self.assertEqual(route, [0, 1, 0])
        self.assertEqual(delay, 9)
        self.assertEqual(evaluator.path([]), (0, [0, 0]))

    def test_directed_closed_tours_match_bruteforce(self):
        rng = np.random.default_rng(42)
        for n in range(1, 7):
            matrix = rng.uniform(1, 20, (n + 1, n + 1))
            np.fill_diagonal(matrix, 0)
            value, route = RoutingEvaluator(matrix, 1).path(range(1, n + 1))
            expected = min(route_delay(matrix, [0, *order, 0])
                           for order in itertools.permutations(range(1, n + 1)))
            self.assertAlmostEqual(value, expected)
            self.assertEqual(route[0], 0)
            self.assertEqual(route[-1], 0)
            self.assertEqual(sorted(route[1:-1]), list(range(1, n + 1)))

    def test_makespan_is_max_not_sum(self):
        evaluator = RoutingEvaluator(MATRIX, 3)
        value, allocation, routes = evaluator.evaluate([0, 1, 0])
        self.assertEqual(value, max(r["return_time_s"] for r in routes.values()))
        self.assertEqual(allocation[2], [])
        self.assertEqual(routes[2]["return_time_s"], 0)
        self.assertEqual(sorted(i for group in allocation.values() for i in group), [1, 2, 3])

    def test_heuristic_route_is_feasible_and_cached(self):
        evaluator = RoutingEvaluator(MATRIX, 1, exact_cutoff=0, cache_size=1)
        value, route = evaluator.path([3, 1, 2])
        self.assertEqual(sorted(route[1:-1]), [1, 2, 3])
        self.assertEqual(value, route_delay(MATRIX, route))
        self.assertEqual(evaluator.path([1, 2, 3]), (value, route))
        self.assertEqual(evaluator.cache_hits, 1)
        evaluator.path([1])
        self.assertEqual(len(evaluator._cache), 1)

    def test_ga_same_evaluator_and_seed(self):
        evaluator = RoutingEvaluator(MATRIX, 2)
        first = genetic_assignment(evaluator, 6, 3, seed=11)
        second = genetic_assignment(evaluator, 6, 3, seed=11)
        self.assertEqual(first, second)
        self.assertEqual(first[1], evaluator.evaluate(first[0][0])[0])

    def test_single_task_and_extra_auvs(self):
        evaluator = RoutingEvaluator(np.array([[0, 2], [3, 0]]), 4)
        pool, value = genetic_assignment(evaluator, 3, 2)
        self.assertEqual(value, 5)
        self.assertEqual(len(pool[0]), 1)

    def test_invalid_inputs(self):
        with self.assertRaises(ValueError):
            RoutingEvaluator(np.array([[0, np.inf], [1, 0]]), 1)
        evaluator = RoutingEvaluator(MATRIX, 2)
        for assignment in ([0, 1], [0, 1, 2], [0.0, 1.0, 0.0]):
            with self.assertRaises(ValueError):
                evaluator.evaluate(assignment)
        with self.assertRaises(ValueError):
            evaluator.path([0, 1])


class EnvironmentTests(unittest.TestCase):
    def test_gymnasium_contract(self):
        check_env(UWSNTaskAllocationEnv(MATRIX, 2, [0, 1, 0]), warn=True)

    def test_every_assignment_has_telescoping_return_and_terminal_cost(self):
        for assignment in itertools.product(range(2), repeat=3):
            env = UWSNTaskAllocationEnv(MATRIX, 2, [0, 1, 0])
            obs, _ = env.reset()
            total = 0
            for i, action in enumerate(assignment):
                obs, reward, done, truncated, info = env.step(action)
                total += reward
                self.assertTrue(env.observation_space.contains(obs))
                self.assertEqual(done, i == 2)
                self.assertFalse(truncated)
            expected = env.evaluator.evaluate(list(assignment))[0]
            self.assertEqual(info["makespan_s"], expected)
            self.assertAlmostEqual(total, (env.baseline_makespan - expected) / env.reward_scale)
            with self.assertRaises(RuntimeError):
                env.step(0)

    def test_incumbent_never_forgets_good_solution(self):
        evaluator = RoutingEvaluator(MATRIX, 2)
        incumbent = Incumbent(evaluator)
        assignments = list(itertools.product(range(2), repeat=3))
        good = min(assignments, key=lambda a: evaluator.evaluate(list(a))[0])
        bad = max(assignments, key=lambda a: evaluator.evaluate(list(a))[0])
        incumbent.consider(list(good), "good")
        value = incumbent.makespan
        self.assertFalse(incumbent.consider(list(bad), "bad"))
        self.assertEqual(incumbent.makespan, value)
        self.assertEqual(incumbent.source, "good")


class DatasetAndAStarTests(unittest.TestCase):
    def test_astar_matches_dijkstra_on_directed_grid(self):
        env = UnderwaterEnvironment(3, 3, 2, grid_size=10, current_max=0.6, seed=21)
        for src, dst in ((Grid(0, 0, 0), Grid(2, 2, 1)),
                         (Grid(2, 2, 1), Grid(0, 0, 0)),
                         (Grid(0, 2, 1), Grid(2, 0, 0))):
            heap, distances = [(0.0, src)], {src: 0.0}
            while heap:
                cost, node = heapq.heappop(heap)
                if cost > distances[node]:
                    continue
                for other in env.get_neighbors(node):
                    candidate = cost + compute_grid_transition_delay(env, node, other, 1.5)
                    if candidate < distances.get(other, float("inf")):
                        distances[other] = candidate
                        heapq.heappush(heap, (candidate, other))
            actual, path = astar_edge_delay(env, src, dst, 1.5)
            self.assertAlmostEqual(actual, distances[dst])
            self.assertEqual((path[0], path[-1]), (src, dst))

    def test_new_dataset_roundtrip_and_explicit_depot(self):
        scenario = generate_scenario(0, 3, 3, 2, 50, 1.5, 0.2, space_size=100)
        self.assertEqual(scenario.delay_matrix.shape, (4, 4))
        self.assertEqual(scenario.metadata["n_nodes"], 3)
        self.assertNotIn("energy_model", scenario.metadata)
        self.assertNotIn(Grid(0, 0, 0), scenario.sensor_grids)
        with tempfile.TemporaryDirectory() as temp:
            loaded = load_scenario(save_scenario(scenario, temp))
            np.testing.assert_array_equal(loaded.delay_matrix, scenario.delay_matrix)

    def test_legacy_adapter_keeps_every_sensor_and_original_files(self):
        with tempfile.TemporaryDirectory() as temp:
            folder = Path(temp)
            old = np.array([[0., 4.], [7., 0.]])
            metadata = {"scenario_id": 9, "n_nodes": 2, "n_auvs": 2,
                        "grid_dims": [2, 2, 2], "grid_size_m": 10, "auv_speed_ms": 1,
                        "checksum_sha256": _checksum(old)}
            (folder / "metadata.json").write_text(json.dumps(metadata))
            np.savez(folder / "arrays.npz", delay_matrix=old,
                     current_field=np.zeros((2, 2, 2, 3)), sensor_grids=[[1, 0, 0], [0, 1, 0]])
            original = (folder / "arrays.npz").read_bytes()
            loaded = load_scenario(folder)
            self.assertEqual(loaded.delay_matrix.shape, (3, 3))
            np.testing.assert_array_equal(loaded.delay_matrix[1:, 1:], old)
            self.assertEqual(len(loaded.sensor_grids), 2)
            self.assertAlmostEqual(loaded.delay_matrix[0, 1], 10)
            self.assertAlmostEqual(loaded.delay_matrix[1, 0], 10)
            self.assertEqual((folder / "arrays.npz").read_bytes(), original)


class LearningTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_n_step_returns_do_not_cross_episode_boundaries(self):
        buffer = NStepReplayBuffer(16, spaces.Box(0, 1, shape=(1,), dtype=np.float32),
                                   spaces.Discrete(2), device="cpu", n_steps=3, gamma=1.0)
        for index, reward in enumerate((1., 2., 3., 10., 20., 30.)):
            buffer.add(np.array([[0.]], dtype=np.float32), np.array([[0.]], dtype=np.float32),
                        np.array([0]), np.array([reward]), np.array([index % 3 == 2]), [{}])
        sample = buffer._get_samples(np.array([0, 1, 2]))
        np.testing.assert_allclose(sample.rewards.cpu().numpy().ravel(), [6, 5, 3])
        np.testing.assert_allclose(sample.dones.cpu().numpy().ravel(), [1, 1, 1])
        np.testing.assert_allclose(sample.discounts.cpu().numpy().ravel(), [1, 1, 1])

    def test_real_ndqn_and_qrdqn_training_updates_and_preserves_solution(self):
        for cls in (GANDQNAlgorithm, GA_QRDQNAlgorithm):
            with self.subTest(model=cls.algorithm), tempfile.TemporaryDirectory() as temp:
                agent = cls(MATRIX, 2, output_dir=temp, ga_pop_size=4, ga_generations=1,
                            device="cpu", tensorboard=False, net_arch=[16, 16],
                            batch_size=8, n_quantiles=8, buffer_size=256,
                            eval_freq=24, checkpoint_freq=24, verbose=0)
                before = [p.detach().clone() for p in agent.model.policy.parameters()]
                try:
                    self.assertIsInstance(agent.model.replay_buffer, NStepReplayBuffer)
                    self.assertEqual(agent.model.n_steps, 3)
                    self.assertEqual(agent.model.gamma, 1.0)
                    with contextlib.redirect_stdout(io.StringIO()):
                        agent.train(72)
                    self.assertGreater(agent.model._n_updates, 0)
                    self.assertTrue(any(not torch.equal(a, b) for a, b in zip(before, agent.model.policy.parameters())))
                    best_before_load = agent.incumbent.makespan
                    agent.load_best_model()
                    self.assertEqual(agent.model.replay_buffer.n_steps, 3)
                    self.assertEqual(agent.model.replay_buffer.gamma, 1.0)
                    allocation, cost, routes = agent.get_best_strategy()
                    self.assertLessEqual(cost, agent.ga_delay + 1e-9)
                    self.assertLessEqual(cost, best_before_load + 1e-9)
                    self.assertAlmostEqual(cost, max(r["path_delay"] for r in routes.values()))
                    self.assertEqual(sorted(i for nodes in allocation.values() for i in nodes), [1, 2, 3])
                    saved = json.loads((Path(temp) / "best_solution.json").read_text())
                    self.assertAlmostEqual(saved["makespan_s"], cost)
                    self.assertEqual(saved["units"], "seconds")
                    self.assertTrue((Path(temp) / "best_model/best_model.zip").exists())
                finally:
                    agent.close()

    def test_hpo_runs_native_learning_for_each_model(self):
        for cls in (GANDQNAlgorithm, GA_QRDQNAlgorithm):
            with self.subTest(model=cls.algorithm), tempfile.TemporaryDirectory() as temp:
                agent = cls(MATRIX, 2, output_dir=temp, ga_pop_size=3, ga_generations=0,
                            use_hpo=True, n_hpo_trials=1, hpo_timesteps=12,
                            learning_starts=0, buffer_size=256, device="cpu", tensorboard=False, verbose=0)
                try:
                    self.assertEqual(agent.best_params["gamma"], 1.0)
                    self.assertTrue((Path(temp) / "optuna/best_params.json").exists())
                finally:
                    agent.close()


if __name__ == "__main__":
    unittest.main()
