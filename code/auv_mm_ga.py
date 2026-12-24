"""Directed-mEAX + inter-tour VND + LKH for closed-depot minmax mATSP.

Implements the supplied updated workflow. Routes contain sensors only (1..N).
Canonicalization relabels identical AUVs without reversing any directed route.
Search budgets are explicit; elite ejection-chain optimization is optional.
"""
from project_paths import RESULT_DIR, DATASET_DIR
import argparse
from dataclasses import asdict, dataclass
import hashlib
import json
from pathlib import Path
import random
import time

import numpy as np

from lkh_routing import LKHRouteEvaluator
from auv_ga import first_routing
from routing_makespan import route_delay, validate_matrix


def canonical(routes):
    return tuple(sorted(tuple(r) for r in routes))


def encode(routes):
    """Negative integers identify virtual depots; all have physical cost 0."""
    successor = {}
    for k, route in enumerate(canonical(routes), 1):
        tour = [-k, *route, -k]
        successor.update(zip(tour, tour[1:]))
    return successor


def ab_cycles(first, second):
    if set(first) != set(second) or set(first.values()) != set(first):
        raise ValueError('Parents must be permutations on the same node set.')
    if set(second.values()) != set(second):
        raise ValueError('Second parent is not a permutation.')
    inverse = {v: u for u, v in first.items()}
    q = {u: inverse[second[u]] for u in first}
    unseen, cycles = set(q), []
    while unseen:
        u = min(unseen)
        cycle = []
        while u in unseen:
            unseen.remove(u)
            cycle.append(u)
            u = q[u]
        if len(cycle) > 1:
            cycles.append(tuple(cycle))
    return cycles


@dataclass
class MMGAResult:
    routes: list
    route_times_s: list
    assignment: list
    makespan_s: float
    fitness: float
    runtime_s: float
    history: list
    config: dict
    routing_audit: dict


class MemeticGA:
    def __init__(self, delay_matrix, n_auvs, pop_size=100, n_generations=150,
                 offspring_pool=20, max_esets=8, gamma=2, mutation_rate=0.2,
                 segment_limit=3, vnd_budget=2000, init_vnd_budget=200,
                 stagnation=30, restart_fraction=0.4, lkh_runs=1,
                 elite_lkh_runs=3, ejection_budget=0, seed=42,
                 time_limit=None, parent_selection='tournament', tournament_size=5):
        self.D = validate_matrix(delay_matrix).copy()
        counts = (n_auvs, pop_size, offspring_pool, max_esets, gamma,
                  segment_limit, stagnation, lkh_runs, elite_lkh_runs, tournament_size)
        if any(isinstance(x, bool) or not isinstance(x, (int, np.integer)) or x < 1 for x in counts):
            raise ValueError('Fleet, population and operator counts must be positive integers.')
        for x in (n_generations, vnd_budget, init_vnd_budget, ejection_budget):
            if isinstance(x, bool) or not isinstance(x, (int, np.integer)) or x < 0:
                raise ValueError('Iteration and search budgets must be nonnegative integers.')
        if pop_size < 2 or not 0 <= mutation_rate <= 1 or not 0 < restart_fraction <= 1:
            raise ValueError('Invalid population size or probability.')
        if time_limit is not None and (not np.isfinite(time_limit) or time_limit <= 0):
            raise ValueError('time_limit must be finite and positive.')
        if parent_selection not in ('random', 'tournament'):
            raise ValueError('parent_selection must be random or tournament.')
        self.n, self.m = len(self.D) - 1, n_auvs
        self.config = dict(pop_size=pop_size, n_generations=n_generations,
                           offspring_pool=offspring_pool, max_esets=max_esets,
                           gamma=gamma, mutation_rate=mutation_rate,
                           segment_limit=segment_limit, vnd_budget=vnd_budget,
                           init_vnd_budget=init_vnd_budget, stagnation=stagnation,
                           restart_fraction=restart_fraction, lkh_runs=lkh_runs,
                           elite_lkh_runs=elite_lkh_runs, ejection_budget=ejection_budget,
                           seed=seed, time_limit=time_limit,
                           parent_selection=parent_selection, tournament_size=tournament_size)
        self.rng = random.Random(seed)
        self.evaluator = LKHRouteEvaluator(self.D, self.m, runs=lkh_runs)
        self.elite_evaluator = LKHRouteEvaluator(self.D, self.m, runs=elite_lkh_runs)
        self.route_best = {}
        self.deadline = float('inf')

    def validate(self, routes):
        nodes = [v for r in routes for v in r]
        if len(routes) != self.m or sorted(nodes) != list(range(1, self.n + 1)):
            raise ValueError('Expected exactly m routes covering every sensor once.')
        return canonical(routes)

    def cost(self, route):
        return route_delay(self.D, [0, *route, 0]) if route else 0.0

    def costs(self, routes):
        return [self.cost(r) for r in routes]

    def score(self, routes):
        return max(self.costs(routes))

    def expired(self):
        return time.perf_counter() >= self.deadline

    def optimize_routes(self, routes, elite=False):
        evaluator = self.elite_evaluator if elite else self.evaluator
        improved = []
        for route in routes:
            if self.expired():
                improved.append(tuple(route))
                continue
            value, tour = evaluator.path(route)
            key = tuple(sorted(route))
            choices = [(self.cost(route), tuple(route)), (value, tuple(tour[1:-1]))]
            if key in self.route_best:
                choices.append(self.route_best[key])
            winner = min(choices)
            self.route_best[key] = winner
            improved.append(winner[1])
        return canonical(improved)

    def construct(self, mode):
        routes = [[] for _ in range(self.m)]
        nodes = list(range(1, self.n + 1))
        self.rng.shuffle(nodes)
        if mode == 'random':
            for node in nodes:
                routes[self.rng.randrange(self.m)].append(node)
        elif mode == 'cluster':
            # Directed round-trip dissimilarity is only a clustering feature;
            # all construction and objective costs use the original directed D.
            centers = [nodes[0]]
            while len(centers) < min(self.m, self.n):
                candidates = [v for v in nodes if v not in centers]
                centers.append(max(candidates, key=lambda v: min(
                    self.D[v, c] + self.D[c, v] for c in centers)))
            groups = [[] for _ in centers]
            for v in nodes:
                k = centers.index(v) if v in centers else min(range(len(centers)),
                    key=lambda k: self.D[v, centers[k]] + self.D[centers[k], v])
                groups[k].append(v)
            for k, group in enumerate(groups):
                last = 0
                while group:
                    v = min(group, key=lambda v: self.D[last, v])
                    routes[k].append(v)
                    group.remove(v)
                    last = v
        else:
            for v in nodes:
                options = []
                costs = self.costs(routes)
                for k, r in enumerate(routes):
                    for pos in range(len(r) + 1):
                        trial = r[:pos] + [v] + r[pos:]
                        value = self.cost(trial)
                        makespan = max([value] + costs[:k] + costs[k+1:])
                        options.append((makespan, value, k, pos))
                _, _, k, pos = min(options)
                routes[k].insert(pos, v)
        return self.validate(routes)

    def repair(self, successor):
        if set(successor.values()) != set(successor):
            raise ValueError('Edge assembly must preserve predecessor/successor degree one.')
        routes, isolated = [[] for _ in range(self.m)], []
        unseen = set(successor)
        while unseen:
            u, cycle = min(unseen), []
            while u in unseen:
                unseen.remove(u)
                cycle.append(u)
                u = successor[u]
            depots = [i for i, v in enumerate(cycle) if v < 0]
            if not depots:
                isolated.append(cycle)
                continue
            for pos in depots:
                route, j = [], (pos + 1) % len(cycle)
                while cycle[j] > 0:
                    route.append(cycle[j])
                    j = (j + 1) % len(cycle)
                routes[-cycle[pos]-1] = route
        for cycle in isolated:
            best = None
            costs = self.costs(routes)
            for k, route in enumerate(routes):
                for pos in range(len(route) + 1):
                    for cut in range(len(cycle)):
                        # Cut u->v, insert v,...,u at a->b without reversal.
                        segment = cycle[cut:] + cycle[:cut]
                        joined = route[:pos] + segment + route[pos:]
                        value = self.cost(joined)
                        rank = (max([value] + costs[:k] + costs[k+1:]), value, k, pos, cut)
                        if best is None or rank < best[0]:
                            best = rank, k, joined
            _, k, routes[k] = best
        return self.validate(routes)

    def crossover(self, first, second):
        a, b = encode(first), encode(second)
        cycles = ab_cycles(a, b)
        if not cycles:
            return [canonical(first)]
        sets = [frozenset([i]) for i in range(min(len(cycles), self.config['max_esets']))]
        attempts = 0
        while len(sets) < self.config['max_esets'] and attempts < 40:
            attempts += 1
            chosen = frozenset(i for i in range(len(cycles)) if self.rng.random() < .5)
            if chosen and chosen not in sets and (len(chosen) < len(cycles) or len(cycles) == 1):
                sets.append(chosen)
        children = set()
        for chosen in sets:
            child = dict(a)
            for i in chosen:
                for u in cycles[i]:
                    child[u] = b[u]
            children.add(self.repair(child))
        return sorted(children, key=lambda r: (self.score(r), r))[:self.config['gamma']]

    def mutate(self, routes, force=False):
        if not force and self.rng.random() >= self.config['mutation_rate']:
            return routes
        routes = [list(r) for r in routes]
        k = self.rng.choice([k for k, r in enumerate(routes) if r])
        start = self.rng.randrange(len(routes[k]))
        size = self.rng.randint(1, min(self.config['segment_limit'], len(routes[k]) - start))
        segment = routes[k][start:start+size]
        del routes[k][start:start+size]
        other = self.rng.randrange(self.m)
        pos = self.rng.randrange(len(routes[other]) + 1)
        routes[other][pos:pos] = segment
        return canonical(routes)

    def neighbors(self, routes, neighborhood):
        costs = self.costs(routes)
        # Include every tied bottleneck; strict improvement is still required.
        donors = [k for k, c in enumerate(costs) if c >= max(costs) - 1e-10]
        for k in donors:
            a = routes[k]
            for l, b in enumerate(routes):
                if l == k:
                    continue
                for i in range(len(a) + (neighborhood == 3)):
                    for j in range(len(b) + (neighborhood in (1, 3))):
                        if neighborhood == 1:
                            pairs = [(a[:i] + a[i+1:], b[:j] + a[i:i+1] + b[j:])]
                        elif neighborhood == 2:
                            pairs = [(a[:i] + b[j:j+1] + a[i+1:], b[:j] + a[i:i+1] + b[j+1:])]
                        elif neighborhood == 3:
                            pairs = [(a[:i] + b[j:], b[:j] + a[i:])]
                        else:
                            pairs = []
                            for na in range(1, min(self.config['segment_limit'], len(a)-i) + 1):
                                for nb in range(1, min(self.config['segment_limit'], len(b)-j) + 1):
                                    sa, sb = a[i:i+na], b[j:j+nb]
                                    if neighborhood == 4:
                                        pairs.append((a[:i]+sb+a[i+na:], b[:j]+sa+b[j+nb:]))
                                    else:
                                        pairs.extend([(a[:i]+sb[::-1]+a[i+na:], b[:j]+sa+b[j+nb:]),
                                                      (a[:i]+sb+a[i+na:], b[:j]+sa[::-1]+b[j+nb:])])
                        for ra, rb in pairs:
                            trial = list(routes)
                            trial[k], trial[l] = ra, rb
                            # Full directed costs include internal reversed arcs in M5.
                            value = max([self.cost(ra), self.cost(rb)] +
                                        [c for t, c in enumerate(costs) if t not in (k, l)])
                            yield value, canonical(trial)

    def vnd(self, routes, budget=None):
        remaining = self.config['vnd_budget'] if budget is None else budget
        neighborhood, value = 1, self.score(routes)
        while neighborhood <= 5 and remaining > 0 and not self.expired():
            improved = False
            for candidate_value, candidate in self.neighbors(routes, neighborhood):
                remaining -= 1
                if candidate_value < value - 1e-10:
                    routes, value, neighborhood = candidate, candidate_value, 1
                    improved = True
                    break
                if remaining <= 0 or self.expired():
                    break
            if not improved:
                neighborhood += 1
        return routes

    def elite(self, routes):
        best, remaining = routes, self.config['ejection_budget']
        if remaining:
            for _, intermediate in self.neighbors(routes, 1):
                for value, child in self.neighbors(intermediate, 1):
                    remaining -= 1
                    if value < self.score(best) - 1e-10:
                        best = child
                    if remaining <= 0 or self.expired():
                        break
                if remaining <= 0 or self.expired():
                    break
        return self.optimize_routes(best, elite=True)

    @staticmethod
    def edges(routes):
        return frozenset((a, b) for r in routes if r for a, b in zip((0, *r), (*r, 0)))

    def survivors(self, population, count):
        population = sorted(set(population), key=lambda r: (self.score(r), r))
        if len(population) <= count:
            return population
        # Combined objective/diversity rank; preserve the best unconditionally.
        edges = {r: self.edges(r) for r in population}
        novelty = {r: min(1 - len(edges[r] & edges[s]) / max(1, len(edges[r] | edges[s]))
                          for s in population if s != r) for r in population}
        diversity = sorted(population, key=lambda r: (-novelty[r], r))
        ranks = {r: i for i, r in enumerate(diversity)}
        quality = {r: i for i, r in enumerate(population)}
        return [population[0]] + sorted(population[1:],
            key=lambda r: (quality[r] + .2 * ranks[r], quality[r]))[:count-1]

    def select_parents(self, population):
        """Tournament size is capped by the available candidate pool.

        Keep random mode identical to the original experiment. Tournament
        mode excludes clones of the first winner from the second tournament
        whenever another route structure exists.
        """
        if len(population) < 2:
            raise ValueError('Parent selection needs at least two individuals.')
        if self.config['parent_selection'] == 'random':
            return tuple(self.rng.sample(population, 2))
        def tournament(pool):
            candidates = self.rng.sample(pool, min(self.config['tournament_size'], len(pool)))
            return min(candidates, key=self.score)
        first = tournament(population)
        alternatives = [r for r in population if canonical(r) != canonical(first)]
        second = tournament(alternatives) if alternatives else first
        return first, second

    def run(self):
        started = time.perf_counter()
        self.deadline = started + (self.config['time_limit'] or float('inf'))
        self.rng = random.Random(self.config['seed'])
        self.route_best = {}
        population = self.initialize_population()
        history = []
        best = min(population, key=self.score)
        last_improvement, restarts = 0, 0
        def record(iteration):
            history.append(dict(iteration=iteration, makespan_s=self.score(best),
                                elapsed_seconds=time.perf_counter()-started,
                                population_size=len(population), restarts=restarts))
        record(0)
        for iteration in range(1, self.config['n_generations'] + 1):
            if self.expired():
                break
            if len(population) >= 2:
                a, b = self.select_parents(population)
                children = self.crossover(a, b)
            else:
                children = [self.mutate(best, force=True)]
            for child in children:
                child = self.mutate(child, force=child in population)
                child = self.optimize_routes(self.vnd(self.optimize_routes(child)))
                if self.score(child) < self.score(best) - 1e-10:
                    child = self.elite(child)
                    best, last_improvement = child, iteration
                if child not in population:
                    population.append(child)
                if len(population) >= self.config['pop_size'] + self.config['offspring_pool']:
                    population = self.survivors(population, self.config['pop_size'])
                if self.expired():
                    break
            if iteration-last_improvement >= self.config['stagnation'] and not self.expired():
                keep = max(1, int(self.config['pop_size'] * (1-self.config['restart_fraction'])))
                population = self.survivors(population + [best], keep)
                for _ in range(self.config['pop_size']-len(population)):
                    child = self.optimize_routes(self.construct(self.rng.choice(['cluster','insertion','random'])))
                    child = self.optimize_routes(self.vnd(child, self.config['init_vnd_budget']))
                    population.append(child)
                    if self.score(child) < self.score(best) - 1e-10:
                        best = self.elite(child)
                        population.append(best)
                    if self.expired():
                        break
                population = self.survivors(population + [best], self.config['pop_size'])
                last_improvement, restarts = iteration, restarts+1
            record(iteration)
        best = self.validate(best)
        assignment = [0]*self.n
        for k, route in enumerate(best):
            for v in route:
                assignment[v-1] = k
        value = self.score(best)
        return MMGAResult([list(r) for r in best], self.costs(best), assignment,
                          value, -value, time.perf_counter()-started, history,
                          dict(self.config), {'regular': self.evaluator.audit(),
                                              'elite': self.elite_evaluator.audit()})

    def initialize_population(self):
        """Same assignment multiset, RNG stream and LKH tours as ordinary GA.

        Conversion only: no VND, elite optimization, deduplication or survivor
        selection before iteration zero. Duplicate individuals remain present.
        """
        assignments, self.initialization_counts = first_routing.initialize_population(
            self.evaluator, pop_size=self.config['pop_size'], rng=self.rng)
        self.initial_assignments = [list(c) for c in assignments]
        population = []
        for chromosome in assignments:
            routes = []
            for owner in range(self.m):
                nodes = [i+1 for i, k in enumerate(chromosome) if k == owner]
                _, tour = self.evaluator.path(nodes)
                routes.append(tour[1:-1])
            population.append(self.validate(routes))
        self.initial_routes = list(population)
        return population


GAAlgorithm = MemeticGA


def main():
    from dataset_makespan import ScenarioLoader
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset-dir', default=str(DATASET_DIR))
    parser.add_argument('--scenario-id', type=int, default=0)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--pop-size', type=int, default=100)
    parser.add_argument('--generations', type=int, default=150)
    parser.add_argument('--vnd-budget', type=int, default=2000)
    parser.add_argument('--lkh-runs', type=int, default=1)
    parser.add_argument('--elite-lkh-runs', type=int, default=3)
    parser.add_argument('--ejection-budget', type=int, default=0)
    parser.add_argument('--time-limit', type=float)
    parser.add_argument('--parent-selection', choices=['random', 'tournament'], default='tournament')
    parser.add_argument('--tournament-size', type=int, default=5)
    parser.add_argument('--output-dir', type=Path, default=Path(str(RESULT_DIR / 'mm_ga')))
    args = parser.parse_args()
    scenario = ScenarioLoader(args.dataset_dir).load(args.scenario_id)
    solver = MemeticGA(scenario.delay_matrix, scenario.metadata['n_auvs'],
                       pop_size=args.pop_size, n_generations=args.generations,
                       seed=args.seed, vnd_budget=args.vnd_budget, lkh_runs=args.lkh_runs,
                       elite_lkh_runs=args.elite_lkh_runs, ejection_budget=args.ejection_budget,
                       time_limit=args.time_limit, parent_selection=args.parent_selection,
                       tournament_size=args.tournament_size)
    result = solver.run()
    payload = dict(objective='makespan', units='seconds', depot_index=0,
                   scenario_id=args.scenario_id,
                   delay_matrix_sha256=hashlib.sha256(solver.D.tobytes()).hexdigest(),
                   **asdict(result))
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir/'mm_ga_solution.json').write_text(json.dumps(payload, indent=2), encoding='utf-8')
    print(f'Makespan: {result.makespan_s:.6f} s; runtime: {result.runtime_s:.3f} s')


if __name__ == '__main__':
    main()
