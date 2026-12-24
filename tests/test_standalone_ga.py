"""Standalone GA operators and depot objective from presentation slides 35--44."""
import contextlib
import io
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from auv_ga import GAAlgorithm, LKHRouteEvaluator, first_routing, main, run_ga
from dataset_makespan import generate_scenario, save_scenario
from routing_makespan import route_delay


def euclidean_matrix(points):
    points = np.asarray(points, dtype=float)
    return np.linalg.norm(points[:, None] - points[None, :], axis=-1)


MATRIX = euclidean_matrix([[0, 0], [5, 0], [6, 0], [-5, 0], [-6, 0]])


class StandaloneGATests(unittest.TestCase):
    def solver(self, matrix=MATRIX, fleet=2, **kwargs):
        return GAAlgorithm(matrix, fleet, route_backend="shared", **kwargs)

    def test_slide_defaults_and_initialization_ratio(self):
        ga = self.solver()
        self.assertEqual((ga.pop_size, ga.n_generations, ga.tournament_size), (100, 150, 5))
        self.assertEqual((ga.crossover_rate, ga.mutation_rate, ga.local_search_interval, ga.lkh_runs),
                         (0.85, 0.25, 5, 5))
        population = ga.initialize_population()
        self.assertEqual(ga.initialization_counts, {"cluster": 40, "greedy": 40, "random": 20})
        self.assertEqual(len(population), 100)
        for chromosome in population:
            self.assertEqual(ga.evaluator.validate_assignment(chromosome), chromosome)

    def test_symmetrization_is_only_used_for_clustering(self):
        matrix = np.array([[0, 2, 8], [7, 0, 4], [1, 6, 0]], dtype=float)
        ga = self.solver(matrix)
        initializer = first_routing.PopulationInitializer(ga.evaluator, rng=ga.rng)
        self.assertEqual(initializer.clustering_distances[0, 1], 5)
        self.assertEqual(ga.fitness([0, 0]), -7)  # 0->1->2->0 = 2+4+1.
        self.assertEqual(ga.evaluator.delay_matrix[1, 2], 4)
        self.assertEqual(ga.evaluator.delay_matrix[2, 1], 6)

    def test_greedy_optimizes_whole_fleet_not_number_of_nodes(self):
        matrix = np.array([[0, 1, 10], [1, 0, 1], [10, 1, 0]], dtype=float)
        ga = self.solver(matrix)
        initializer = first_routing.PopulationInitializer(ga.evaluator, rng=ga.rng)
        for _ in range(10):
            seed = initializer._greedy_seed()
            self.assertEqual(seed[0], seed[1])
            self.assertEqual(ga.makespan(seed), 12)  # Splitting the tasks costs 20.

    def test_cluster_crossover_preserves_selected_membership(self):
        ga = self.solver(fleet=3, crossover_rate=1)
        first, second = [0, 1, 1, 2], [1, 0, 2, 1]
        with patch.object(ga.rng, "randrange", return_value=1):
            child1, child2 = ga.cluster_crossover(first, second)
        self.assertEqual([i for i, label in enumerate(child1) if label == 1], [1, 2])
        self.assertEqual([i for i, label in enumerate(child2) if label == 1], [0, 3])
        self.assertEqual(first, [0, 1, 1, 2])
        self.assertEqual(second, [1, 0, 2, 1])
        ga.evaluator.validate_assignment(child1)
        ga.evaluator.validate_assignment(child2)

    def test_mutation_accepts_improvement_and_rejects_neutral_move(self):
        ga = self.solver(mutation_rate=1)
        original = [0, 0, 0, 0]
        with patch.object(ga.rng, "choice", side_effect=[0, 1, 4]):
            improved = ga.load_directed_mutation(original)
        self.assertLess(ga.makespan(improved), ga.makespan(original))
        with patch.object(ga.rng, "choice", side_effect=[0, 1, 1]):
            neutral = ga.load_directed_mutation(original)
        self.assertEqual(neutral, original)
        self.assertEqual(original, [0, 0, 0, 0])

    def test_local_search_relocate(self):
        ga = self.solver()
        initial = [0, 0, 0, 0]
        self.assertLess(ga.makespan(ga.local_search(initial)), ga.makespan(initial))

    def test_swap_used_when_relocate_cannot_improve(self):
        square = euclidean_matrix([[0, 0], [1, 0], [-1, 0], [0, 1], [0, -1]])
        ga = self.solver(square)
        initial = [0, 0, 1, 1]
        value = ga.makespan(initial)
        for index in (0, 1):
            candidate = initial[:]
            candidate[index] = 1
            self.assertGreaterEqual(ga.makespan(candidate), value)
        better = ga.local_search(initial)
        self.assertLess(ga.makespan(better), value)
        self.assertEqual(better.count(0), 2)
        self.assertEqual(better.count(1), 2)

    def test_elitism_local_search_schedule_and_reproducibility(self):
        ga = self.solver(pop_size=10, n_generations=7, seed=81)
        result = ga.run()
        self.assertEqual(ga.local_search_generations, [5, 7])
        values = [entry["makespan_s"] for entry in result.history]
        self.assertEqual(len(values), 8)
        self.assertTrue(all(right <= left for left, right in zip(values, values[1:])))
        other = self.solver(pop_size=10, n_generations=7, seed=81).run()
        self.assertEqual(result.assignment, other.assignment)
        self.assertEqual(result.history, other.history)
        self.assertEqual(result.fitness, -result.makespan_s)
        self.assertEqual(result.makespan_s, max(route["path_delay"] for route in result.routes.values()))
        for route in result.routes.values():
            self.assertEqual((route["visit_order"][0], route["visit_order"][-1]), (0, 0))
            self.assertAlmostEqual(route["path_delay"], route_delay(MATRIX, route["visit_order"]))
        self.assertEqual(sorted(node for nodes in result.allocation.values() for node in nodes), [1, 2, 3, 4])

    def test_single_sensor_and_unused_auvs(self):
        for fleet in (1, 5):
            result = self.solver(np.array([[0, 2], [3, 0]]), fleet=fleet,
                                  pop_size=5, n_generations=2).run()
            self.assertEqual(result.makespan_s, 5)
            self.assertEqual(sum(len(nodes) for nodes in result.allocation.values()), 1)

    def test_convenience_api_and_validation(self):
        assignment, value = run_ga(MATRIX, 2, pop_size=5, n_generations=0, route_backend="shared")
        self.assertEqual(self.solver().makespan(assignment), value)
        for settings in ({"pop_size": 4}, {"mutation_rate": 1.1},
                         {"local_search_interval": 0}, {"n_generations": -1}):
            with self.assertRaises(ValueError):
                self.solver(**settings)

    def test_explicit_fallback_and_strict_lkh_mode(self):
        with patch("lkh_routing.load_elkai", side_effect=ImportError("test: unavailable")):
            ga = GAAlgorithm(MATRIX, 2, route_backend="auto")
            self.assertEqual(ga.route_backend, "shared")
            with self.assertRaisesRegex(RuntimeError, "elkai"):
                GAAlgorithm(MATRIX, 2, route_backend="lkh")

    def test_lkh_adapter_closes_rotates_and_uses_original_float_costs(self):
        matrix = np.array([[0, 2.25, 8], [7, 0, 4.5], [1.75, 6, 0]])
        seen = {}
        class FakeNative:
            def solve_problem(self, params, problem):
                seen["params"] = params
                data = problem.split('EDGE_WEIGHT_SECTION\n')[1].split('\nEOF')[0]
                seen["weights"] = [[int(x) for x in row.split()] for row in data.splitlines()]
                return [3, 1, 2]
        with patch("lkh_routing.load_elkai", return_value=SimpleNamespace(_elkai=FakeNative())):
            evaluator = LKHRouteEvaluator(matrix, 1, runs=5)
            value, route = evaluator.path([2, 1])
            self.assertEqual(route, [0, 1, 2, 0])
            self.assertEqual(value, 8.5)
            self.assertIn('RUNS = 5', seen["params"])
            self.assertNotEqual(seen["weights"][1][2], seen["weights"][2][1])
            self.assertEqual(evaluator.path([1, 2]), (value, route))
            self.assertEqual(evaluator.cache_hits, 1)

    def test_cli_with_real_shared_solver_writes_traceable_result(self):
        with tempfile.TemporaryDirectory() as temp:
            folder = Path(temp)
            scenario = generate_scenario(0, 42, 4, 2, 50, 1.5, 0, space_size=100)
            save_scenario(scenario, folder / "dataset")
            (folder / "dataset/index.json").write_text(json.dumps({"records": [{"scenario_id": 0}]}))
            args = ["auv_ga.py", "--dataset-dir", str(folder / "dataset"), "--pop-size", "10",
                    "--generations", "7", "--route-backend", "shared", "--output-dir", str(folder / "result")]
            with patch("sys.argv", args), contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(main(), 0)
            payload = json.loads((folder / "result/ga_solution.json").read_text())
            self.assertEqual(payload["route_backend"], "shared")
            self.assertEqual(payload["objective"], "makespan")
            self.assertEqual(payload["initialization_counts"], {"cluster": 4, "greedy": 4, "random": 2})
            self.assertEqual(len(payload["history"]), 8)
            self.assertNotIn("energy", payload)


if __name__ == "__main__":
    unittest.main()
