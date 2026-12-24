"""Native LKH execution, deterministic reward evaluation and strict failure."""
import itertools
import unittest
from unittest.mock import patch

import numpy as np

from lkh_routing import LKHRouteEvaluator
from makespan_rl import UWSNTaskAllocationEnv
from routing_makespan import route_delay


class NativeLKHTests(unittest.TestCase):
    def test_real_native_directed_closed_tour_and_float_sum(self):
        matrix = np.array([[0, 2.25, 8], [7, 0, 4.5], [1.75, 6, 0]])
        evaluator = LKHRouteEvaluator(matrix, 1, runs=2)
        value, route = evaluator.path([2, 1])
        self.assertEqual(route, [0, 1, 2, 0])
        self.assertEqual(value, 8.5)
        self.assertEqual(evaluator.native_calls, 1)
        self.assertFalse(evaluator.audit()['fallback'])
        self.assertEqual(evaluator.path([1, 2]), (value, route))
        self.assertEqual(evaluator.native_calls, 1)

    def test_seed_stability_after_eviction_and_interleaved_evaluators(self):
        rng = np.random.default_rng(51)
        matrix = rng.uniform(1, 100, (8, 8))
        np.fill_diagonal(matrix, 0)
        left = LKHRouteEvaluator(matrix, 2, runs=2, cache_size=1)
        right = LKHRouteEvaluator(matrix, 2, runs=2, cache_size=1)
        route = left.path([1, 2, 3, 4, 5])
        for nodes in ([2, 3, 6], [1, 5, 7], [3, 4, 6, 7]):
            left.path(nodes)
            right.path(nodes)
        self.assertEqual(route, left.path([5, 4, 3, 2, 1]))
        self.assertEqual(route, right.path([1, 2, 3, 4, 5]))
        self.assertEqual(route[0], route_delay(matrix, route[1]))
        self.assertGreaterEqual(left.native_calls, 5)

    def test_rewards_use_native_lkh_cost_at_every_assignment_step(self):
        rng = np.random.default_rng(14)
        matrix = rng.integers(1, 50, (5, 5)).astype(float)
        np.fill_diagonal(matrix, 0)
        env = UWSNTaskAllocationEnv(matrix, 2, [0, 0, 1, 1])
        self.assertIsInstance(env.evaluator, LKHRouteEvaluator)
        for actions in itertools.product(range(2), repeat=4):
            env.reset()
            old = env.baseline_makespan
            total = 0
            for action in actions:
                _, reward, done, _, info = env.step(action)
                value = env.evaluator.evaluate(env._full)[0]
                self.assertAlmostEqual(reward, (old-value)/env.reward_scale)
                total += reward
                old = value
            self.assertTrue(done)
            self.assertAlmostEqual(total, (env.baseline_makespan-old)/env.reward_scale)
        self.assertGreater(env.evaluator.native_calls, 0)
        env.close()

    def test_missing_native_backend_never_silently_falls_back(self):
        with patch('lkh_routing.load_elkai', side_effect=RuntimeError('native unavailable')):
            with self.assertRaisesRegex(RuntimeError, 'native unavailable'):
                UWSNTaskAllocationEnv(np.array([[0, 1], [1, 0]]), 1, [0])


if __name__ == '__main__':
    unittest.main()
