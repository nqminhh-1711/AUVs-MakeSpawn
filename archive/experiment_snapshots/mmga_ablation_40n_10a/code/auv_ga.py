"""Standalone memetic GA from slides 35--44 of the supplied presentation.

Chromosome c[i] is the owner of sensor i+1 (matrix index 0 is the depot).
Defaults: population 100; generations 150; initialization 40/40/20;
tournament 5; cluster crossover .85; load-directed mutation .25;
local search every 5 generations and on the final generation.

Earlier project requirements take precedence over the slide's open routes and
energy reporting: use closed depot tours, makespan seconds, and no energy term.
The standalone GA does not replace the smaller GA used to initialize DRL.
"""
from project_paths import RESULT_DIR, DATASET_DIR
import argparse
from dataclasses import asdict, dataclass, field
import hashlib
import importlib
import importlib.util
import json
from pathlib import Path
import random
import time

import numpy as np

from routing_makespan import RoutingEvaluator, route_delay

# Keep the user-requested filename: '-' cannot appear in a Python import statement.
_initialization_spec = importlib.util.spec_from_file_location(
    "first_routing", Path(__file__).with_name("first-routing.py"))
if _initialization_spec is None or _initialization_spec.loader is None:
    raise ImportError("Cannot load population initialization from first-routing.py")
first_routing = importlib.util.module_from_spec(_initialization_spec)
_initialization_spec.loader.exec_module(first_routing)


from lkh_routing import LKHRouteEvaluator


@dataclass
class GAResult:
    assignment: list
    allocation: dict
    routes: dict
    makespan_s: float
    fitness: float
    history: list
    runtime_s: float
    route_backend: str
    initialization_counts: dict
    convergence: list = field(default_factory=list)


class GAAlgorithm:
    """Hybrid initialization + cluster crossover + improving load moves + local search.

    The default 'lkh' requires the native solver, as in NDQN/QRDQN rewards.
    Legacy 'shared' and explicit 'auto' are retained for diagnostic comparisons.
    """
    def __init__(self, delay_matrix, n_auvs, pop_size=100, n_generations=150,
                 tournament_size=5, crossover_rate=0.85, mutation_rate=0.25,
                 local_search_interval=5, swap_node_limit=8, lkh_runs=5,
                 seed=42, route_backend="lkh", cache_size=20000):
        integer_settings = (n_auvs, pop_size, n_generations, tournament_size,
                            local_search_interval, swap_node_limit, lkh_runs, cache_size)
        if any(isinstance(v, bool) or not isinstance(v, (int, np.integer)) for v in integer_settings):
            raise ValueError("Fleet and GA counts must be integers.")
        if pop_size < 2 or not 2 <= tournament_size <= pop_size or n_generations < 0:
            raise ValueError("Use pop_size >= tournament_size >= 2 and n_generations >= 0.")
        if min(local_search_interval, swap_node_limit, lkh_runs, cache_size) < 1:
            raise ValueError("Local search interval, swap limit, LKH runs and cache size must be positive.")
        if not 0 <= crossover_rate <= 1 or not 0 <= mutation_rate <= 1:
            raise ValueError("Crossover and mutation probabilities must be in [0, 1].")
        if route_backend not in ("auto", "lkh", "shared"):
            raise ValueError("route_backend must be auto, lkh or shared.")
        self.pop_size, self.n_generations = pop_size, n_generations
        self.tournament_size = tournament_size
        self.crossover_rate, self.mutation_rate = crossover_rate, mutation_rate
        self.local_search_interval, self.swap_node_limit = local_search_interval, swap_node_limit
        self.seed, self.rng = seed, random.Random(seed)
        self.requested_backend = route_backend
        self.lkh_runs = lkh_runs
        if route_backend in ("auto", "lkh"):
            try:
                self.evaluator = LKHRouteEvaluator(delay_matrix, n_auvs, lkh_runs, cache_size)
                self.route_backend = "lkh"
            except (ImportError, RuntimeError) as exc:
                if route_backend == "lkh":
                    raise RuntimeError("LKH was requested but elkai is unavailable. Install elkai, or choose --route-backend shared.") from exc
                self.evaluator = RoutingEvaluator(delay_matrix, n_auvs,
                                                    improvement_passes=lkh_runs, cache_size=cache_size)
                self.route_backend = "shared"
        else:
            self.evaluator = RoutingEvaluator(delay_matrix, n_auvs,
                                                improvement_passes=lkh_runs, cache_size=cache_size)
            self.route_backend = "shared"
        self.n_nodes, self.n_auvs = self.evaluator.n_nodes, n_auvs
        # Cache full evaluations, not just fitness: LKH may be stochastic and
        # route-cache eviction must not change an already accepted chromosome.
        self._evaluation_cache = {}
        self.history = []
        self.convergence = []
        self.local_search_generations = []
        self.best_result = None

    def _evaluate(self, chromosome):
        chromosome = self.evaluator.validate_assignment(chromosome)
        key = tuple(chromosome)
        if key not in self._evaluation_cache:
            self._evaluation_cache[key] = self.evaluator.evaluate(chromosome)
        return self._evaluation_cache[key]

    def makespan(self, chromosome):
        return self._evaluate(chromosome)[0]

    def fitness(self, chromosome):
        return -self.makespan(chromosome)

    def initialize_population(self):
        population, self.initialization_counts = first_routing.initialize_population(
            self.evaluator, pop_size=self.pop_size, rng=self.rng)
        self.initial_assignments = [list(c) for c in population]
        return population

    def tournament_select(self, population):
        contestants = self.rng.sample(population, self.tournament_size)
        return max(contestants, key=self.fitness)[:]

    def cluster_crossover(self, first, second):
        """Preserve the selected q cluster exactly, including its membership.

        Copy the other parent's genes outside q. Where those genes also equal q,
        use the donor's non-q label so no extra sensor is inserted into q.
        """
        first = self.evaluator.validate_assignment(first)
        second = self.evaluator.validate_assignment(second)
        if self.rng.random() >= self.crossover_rate or self.n_auvs == 1:
            return first[:], second[:]
        label = self.rng.randrange(self.n_auvs)
        def child(donor, other):
            return [label if donor[i] == label else (other[i] if other[i] != label else donor[i])
                    for i in range(self.n_nodes)]
        return child(first, second), child(second, first)

    def load_directed_mutation(self, chromosome):
        chromosome = self.evaluator.validate_assignment(chromosome)
        if self.n_auvs == 1 or self.rng.random() >= self.mutation_rate:
            return chromosome[:]
        value, allocation, routes = self._evaluate(chromosome)
        nonempty = [k for k in allocation if allocation[k]]
        largest = max(routes[k]["path_delay"] for k in nonempty)
        donor = self.rng.choice([k for k in nonempty if routes[k]["path_delay"] == largest])
        others = [k for k in allocation if k != donor]
        smallest = min(routes[k]["path_delay"] for k in others)
        recipient = self.rng.choice([k for k in others if routes[k]["path_delay"] == smallest])
        sensor = self.rng.choice(allocation[donor])
        candidate = chromosome[:]
        candidate[sensor - 1] = recipient
        return candidate if self.makespan(candidate) < value - 1e-10 else chromosome[:]

    def local_search(self, chromosome):
        """One first-improving relocate, otherwise one bounded first-improving swap."""
        chromosome = self.evaluator.validate_assignment(chromosome)
        value, allocation, routes = self._evaluate(chromosome)
        donor = max((k for k in allocation if allocation[k]), key=lambda k: routes[k]["path_delay"])
        others = sorted((k for k in allocation if k != donor), key=lambda k: routes[k]["path_delay"])
        for sensor in allocation[donor]:
            for recipient in others:
                candidate = chromosome[:]
                candidate[sensor - 1] = recipient
                if self.makespan(candidate) < value - 1e-10:
                    return candidate
        for sensor in allocation[donor][:self.swap_node_limit]:
            for recipient in others:
                for other_sensor in allocation[recipient][:self.swap_node_limit]:
                    candidate = chromosome[:]
                    candidate[sensor - 1], candidate[other_sensor - 1] = recipient, donor
                    if self.makespan(candidate) < value - 1e-10:
                        return candidate
        return chromosome[:]

    def _record_progress(self, generation, best, started):
        point = {"generation": generation, "makespan_s": self.makespan(best),
                 "fitness": self.fitness(best)}
        self.history.append(point)
        self.convergence.append({**point, "elapsed_seconds": time.perf_counter() - started})

    def run(self):
        started = time.perf_counter()
        self.rng = random.Random(self.seed)
        self.history = []
        self.convergence = []
        self.local_search_generations = []
        population = self.initialize_population()
        best = max(population, key=self.fitness)[:]
        self._record_progress(0, best, started)
        for generation in range(1, self.n_generations + 1):
            next_population = [best[:]]  # Global elitism; selection never mutates parents.
            while len(next_population) < self.pop_size:
                children = self.cluster_crossover(self.tournament_select(population),
                                                   self.tournament_select(population))
                for child in children:
                    if len(next_population) == self.pop_size:
                        break
                    next_population.append(self.load_directed_mutation(child))
            candidate = max(next_population, key=self.fitness)
            if self.fitness(candidate) > self.fitness(best):
                best = candidate[:]
            if generation % self.local_search_interval == 0 or generation == self.n_generations:
                self.local_search_generations.append(generation)
                best = self.local_search(best)
                # Put the refined elite into the actual population for subsequent selection.
                next_population[0] = best[:]
            population = next_population
            self._record_progress(generation, best, started)
        value, allocation, routes = self._evaluate(best)
        self.best_result = GAResult(best[:], allocation, routes, value, -value,
                                    list(self.history), time.perf_counter() - started,
                                    self.route_backend, dict(self.initialization_counts), list(self.convergence))
        return self.best_result

    def get_best_strategy(self):
        result = self.best_result if self.best_result is not None else self.run()
        return result.allocation, result.makespan_s, result.routes


def run_ga(delay_matrix, n_auvs, **kwargs):
    """Convenience API matching the project's (assignment, makespan) convention."""
    result = GAAlgorithm(delay_matrix, n_auvs, **kwargs).run()
    return result.assignment, result.makespan_s


def main():
    from dataset_makespan import ScenarioLoader
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset-dir", "--dataset_dir", default=str(DATASET_DIR))
    parser.add_argument("--scenario-id", "--scenario_id", type=int, default=0)
    parser.add_argument("--output-dir", "--output_dir", type=Path, default=Path(str(RESULT_DIR / 'ga')))
    parser.add_argument("--pop-size", type=int, default=100)
    parser.add_argument("--generations", type=int, default=150)
    parser.add_argument("--lkh-runs", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--route-backend", choices=["auto", "lkh", "shared"], default="lkh")
    args = parser.parse_args()
    try:
        scenario = ScenarioLoader(args.dataset_dir).load(args.scenario_id)
        solver = GAAlgorithm(scenario.delay_matrix, scenario.metadata["n_auvs"],
                              pop_size=args.pop_size, n_generations=args.generations,
                              lkh_runs=args.lkh_runs, seed=args.seed, route_backend=args.route_backend)
        print(f"Routing backend: {solver.route_backend} (requested: {args.route_backend})")
        result = solver.run()
    except (ValueError, FileNotFoundError, RuntimeError) as exc:
        parser.error(str(exc))
    args.output_dir.mkdir(parents=True, exist_ok=True)
    payload = {"objective": "makespan", "units": "seconds", "depot_index": 0,
               "scenario_id": args.scenario_id, "seed": args.seed,
               "n_nodes": solver.n_nodes, "n_auvs": solver.n_auvs,
               "delay_matrix_sha256": hashlib.sha256(solver.evaluator.delay_matrix.tobytes()).hexdigest(),
               "pop_size": args.pop_size, "generations": args.generations,
               "tournament_size": solver.tournament_size, "crossover_rate": solver.crossover_rate,
               "mutation_rate": solver.mutation_rate, "local_search_interval": solver.local_search_interval,
               "swap_node_limit": solver.swap_node_limit, "lkh_runs": args.lkh_runs,
               "requested_backend": args.route_backend,
               "runtime_scope": "GA only; excludes dataset loading and A*", **asdict(result)}
    (args.output_dir / "ga_solution.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"Makespan = {result.makespan_s:.6f} s; fitness = {result.fitness:.6f}")
    for owner, route in result.routes.items():
        print(f"AUV {owner}: {route['visit_order']}; return={route['path_delay']:.6f} s")
    print(f"Result: {args.output_dir / 'ga_solution.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
