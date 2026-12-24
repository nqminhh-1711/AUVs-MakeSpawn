"""Verify component removal semantics and unchanged full-mmGA behavior."""
import unittest
from unittest.mock import patch
import numpy as np
from auv_mm_ga import MemeticGA
from mmga_ablation import AblationMMGA, VARIANTS


class AblationTests(unittest.TestCase):
    def matrix(self):
        rng = np.random.default_rng(7)
        matrix = rng.uniform(1, 20, (7, 7))
        np.fill_diagonal(matrix, 0)
        return matrix

    def solver(self, variant):
        return AblationMMGA(self.matrix(), 2, variant=variant, pop_size=6,
                           n_generations=4, vnd_budget=30, seed=42)

    def test_full_matches_production(self):
        a = self.solver('full')
        b = MemeticGA(self.matrix(), 2, pop_size=6, n_generations=4,
                      vnd_budget=30, seed=42)
        ar, br = a.run(), b.run()
        self.assertEqual(ar.routes, br.routes)
        self.assertEqual([h['makespan_s'] for h in ar.history],
                         [h['makespan_s'] for h in br.history])

    def test_vnd_is_bypassed_even_with_explicit_budget(self):
        for name in ('no_vnd', 'no_crossover_no_vnd'):
            solver = self.solver(name)
            routes = ((1, 2, 3), (4, 5, 6))
            with patch.object(MemeticGA, 'vnd', side_effect=AssertionError('VND called')):
                self.assertEqual(solver.vnd(routes, 200), routes)
                result = solver.run()
            self.assertEqual(solver.operator_calls['vnd'], 0)
            self.assertEqual(result.config['init_vnd_budget'], 0)

    def test_mutation_removal_includes_forced_branch(self):
        solver = self.solver('no_mutation')
        routes = ((1, 2, 3), (4, 5, 6))
        with patch.object(MemeticGA, 'mutate', side_effect=AssertionError('mutation called')):
            self.assertEqual(solver.mutate(routes, force=True), routes)
            solver.run()
        self.assertEqual(solver.operator_calls['mutation'], 0)

    def test_no_crossover_has_parent_candidates_and_shared_initialization(self):
        reference = None
        for name in VARIANTS:
            solver = self.solver(name)
            result = solver.run()
            initial = solver.initial_assignments
            if reference is None:
                reference = initial
            self.assertEqual(initial, reference)
            self.assertEqual(len(result.history), 5)
            solver.validate(result.routes)
            if name in ('no_crossover', 'no_crossover_no_vnd'):
                self.assertEqual(solver.operator_calls['crossover'], 0)
            if name == 'no_restart':
                self.assertEqual(result.history[-1]['restarts'], 0)
