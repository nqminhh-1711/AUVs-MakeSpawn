import unittest
import numpy as np
from unittest.mock import patch
from auv_ga import GAAlgorithm

from auv_mm_ga import MemeticGA, ab_cycles, canonical, encode


class DirectedMMGATest(unittest.TestCase):
    def test_tournament_uses_sampled_best_and_excludes_clones(self):
        s = self.solver(tournament_size=2)
        a, b, c = canonical([[1,2,3],[4,5,6]]), canonical([[1,2],[3,4,5,6]]), canonical([[1],[2,3,4,5,6]])
        with patch.object(s.rng, 'sample', side_effect=[[b,c], [a,c]]) as sample:
            with patch.object(s, 'score', side_effect=lambda r: {a:1,b:2,c:3}[r]):
                first, second = s.select_parents([a,b,b,c])
        self.assertEqual((first,second), (b,a))
        self.assertEqual(sample.call_args_list[1].args[0], [a,c])

    def test_selection_small_pools_clones_and_legacy_random(self):
        s = self.solver()
        a, b = canonical([[1,2,3],[4,5,6]]), canonical([[1],[2,3,4,5,6]])
        self.assertEqual(s.select_parents([a,a]), (a,a))
        self.assertEqual(set(s.select_parents([a,b])), {a,b})
        s.config['parent_selection'] = 'random'
        with patch.object(s.rng, 'sample', return_value=[b,a]) as sample:
            self.assertEqual(s.select_parents([a,b]), (b,a))
        sample.assert_called_once_with([a,b], 2)
        with self.assertRaises(ValueError):
            self.solver(parent_selection='invalid')

    def test_shared_initial_population_and_no_initial_vnd(self):
        s = self.solver()
        baseline = GAAlgorithm(s.D, s.m, pop_size=4, tournament_size=2,
                               n_generations=0, seed=42, lkh_runs=1)
        chromosomes = baseline.initialize_population()
        routes = s.initialize_population()
        self.assertEqual(chromosomes, s.initial_assignments)
        self.assertEqual(baseline.rng.getstate(), s.rng.getstate())
        expected = []
        for chromosome in chromosomes:
            expected.append(canonical([baseline.evaluator.path(
                [i+1 for i, owner in enumerate(chromosome) if owner == k])[1][1:-1]
                for k in range(s.m)]))
        self.assertEqual(routes, expected)
        s.config['n_generations'] = 0
        with patch.object(s, 'vnd', side_effect=AssertionError('Initial VND is forbidden')):
            result = s.run()
        self.assertEqual(result.history[0]['population_size'], 4)
        self.assertEqual(result.makespan_s, min(baseline.makespan(c) for c in chromosomes))

    def solver(self, n=6, m=2, **kwargs):
        rng = np.random.default_rng(9)
        d = rng.uniform(1, 100, (n+1, n+1))
        np.fill_diagonal(d, 0)
        return MemeticGA(d, m, pop_size=4, n_generations=3,
                         vnd_budget=100, init_vnd_budget=20, **kwargs)

    def test_pdf_example(self):
        solver = self.solver()
        a = encode([[1, 2, 3], [4, 5, 6]])
        b = encode([[1, 5, 3], [4, 2, 6]])
        cycles = ab_cycles(a, b)
        self.assertEqual({frozenset(c) for c in cycles}, {frozenset([1, 4]), frozenset([2, 5])})
        child = dict(a)
        for u in [1, 4]:
            child[u] = b[u]
        self.assertEqual(solver.repair(child), canonical([[1, 5, 6], [4, 2, 3]]))

    def test_isolated_cycle_empty_route_and_direction(self):
        s = self.solver(n=4, m=3)
        repaired = s.repair({-1: 1, 1: -1, -2: -2, -3: -3, 2: 3, 3: 4, 4: 2})
        s.validate(repaired)
        # Directed 2->3->4->2 retains two of its three internal arcs.
        edges = s.edges(repaired)
        self.assertEqual(len(edges & {(2, 3), (3, 4), (4, 2)}), 2)

    def test_all_neighborhoods_preserve_nodes_and_cost(self):
        s = self.solver(n=6, m=3)
        routes = canonical([[1, 2, 3], [4, 5, 6], []])
        for neighborhood in range(1, 6):
            count = 0
            for value, child in s.neighbors(routes, neighborhood):
                s.validate(child)
                self.assertAlmostEqual(value, s.score(child))
                count += 1
            self.assertGreater(count, 0)

    def test_lkh_never_worsens_incumbent_and_vnd_improves(self):
        s = self.solver()
        routes = canonical([[3, 1, 2], [6, 4, 5]])
        self.assertLessEqual(s.score(s.optimize_routes(routes)), s.score(routes))
        self.assertLessEqual(s.score(s.vnd(routes)), s.score(routes))

    def test_reproducible_elitism_restart(self):
        a = self.solver(stagnation=1).run()
        b = self.solver(stagnation=1).run()
        self.assertEqual(a.routes, b.routes)
        self.assertEqual([p['makespan_s'] for p in a.history], [p['makespan_s'] for p in b.history])
        self.assertTrue(all(y['makespan_s'] <= x['makespan_s'] for x, y in zip(a.history, a.history[1:])))
        self.assertGreater(a.routing_audit['regular']['native_calls'], 0)

    def test_single_sensor_surplus_fleet(self):
        s = self.solver(n=1, m=4)
        result = s.run()
        s.validate(result.routes)
        self.assertAlmostEqual(result.makespan_s, s.D[0, 1] + s.D[1, 0])

    def test_random_assembly_properties(self):
        s = self.solver(n=12, m=4)
        for _ in range(30):
            a, b = s.construct('random'), s.construct('random')
            for child in s.crossover(a, b):
                s.validate(child)
        self.assertEqual(canonical([[1, 2], [3]]), canonical([[3], [1, 2]]))
        self.assertNotEqual(canonical([[1, 2], [3]]), canonical([[2, 1], [3]]))


if __name__ == '__main__':
    unittest.main()
