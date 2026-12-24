"""Shared directed, closed-depot routing objective. Matrix index 0 is the depot.

Task IDs are matrix indices 1..N. An assignment has N entries (AUV IDs).
All delays are seconds; there is no energy or service-time term.
"""
from collections import OrderedDict
from dataclasses import dataclass
import itertools
import random

import numpy as np


def validate_matrix(delay_matrix):
    matrix = np.asarray(delay_matrix, dtype=np.float64)
    if matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1] or len(matrix) < 2:
        raise ValueError("Expected an (N+1)x(N+1) matrix: depot 0 and N >= 1 sensors.")
    if not np.isfinite(matrix).all() or (matrix < 0).any():
        raise ValueError("Travel times must be finite and nonnegative; check unreachable A* edges.")
    if not np.allclose(np.diag(matrix), 0):
        raise ValueError("The delay matrix diagonal must be zero.")
    return matrix


def route_delay(matrix, route):
    return float(sum(matrix[a, b] for a, b in zip(route, route[1:])))


def _held_karp(matrix, nodes):
    """Exact asymmetric depot TSP for a small assigned subset."""
    size = len(nodes)
    dp = {(1 << j, j): (float(matrix[0, node]), -1)
          for j, node in enumerate(nodes)}
    for count in range(2, size + 1):
        for subset in itertools.combinations(range(size), count):
            mask = sum(1 << j for j in subset)
            for j in subset:
                previous = mask ^ (1 << j)
                dp[mask, j] = min(
                    (dp[previous, k][0] + matrix[nodes[k], nodes[j]], k)
                    for k in subset if k != j)
    mask = (1 << size) - 1
    _, last = min((dp[mask, j][0] + matrix[nodes[j], 0], j) for j in range(size))
    reverse = []
    while last != -1:
        reverse.append(nodes[last])
        parent = dp[mask, last][1]
        mask ^= 1 << last
        last = parent
    route = [0] + list(reversed(reverse)) + [0]
    return route_delay(matrix, route), route


def _directed_insertion(matrix, nodes, passes):
    """Deterministic cheapest insertion, then directed 2-opt (full edge costs)."""
    remaining = set(nodes)
    route = [0, 0]
    while remaining:
        _, node, position = min(
            (matrix[a, node] + matrix[node, b] - matrix[a, b], node, pos)
            for node in sorted(remaining)
            for pos, (a, b) in enumerate(zip(route, route[1:])))
        route.insert(position + 1, node)
        remaining.remove(node)
    value = route_delay(matrix, route)
    for _ in range(passes):
        improved = False
        for left in range(1, len(route) - 2):
            for right in range(left + 1, len(route) - 1):
                candidate = route[:left] + route[left:right + 1][::-1] + route[right + 1:]
                cost = route_delay(matrix, candidate)
                if cost < value - 1e-10:
                    route, value, improved = candidate, cost, True
        if not improved:
            break
    return value, route


@dataclass
class RoutingEvaluator:
    """Identical deterministic route costs in GA, reward and final evaluation."""
    delay_matrix: np.ndarray
    n_auvs: int
    exact_cutoff: int = 7
    improvement_passes: int = 2
    cache_size: int = 20000

    def __post_init__(self):
        self.delay_matrix = validate_matrix(self.delay_matrix).copy()
        self.delay_matrix.flags.writeable = False
        if self.n_auvs < 1 or self.exact_cutoff < 0 or self.improvement_passes < 0 or self.cache_size < 1:
            raise ValueError("Invalid fleet size or routing settings.")
        self.n_nodes = len(self.delay_matrix) - 1
        self._cache = OrderedDict()
        self.cache_hits = self.cache_misses = 0

    def path(self, nodes):
        key = tuple(sorted(int(node) for node in nodes))
        if len(set(key)) != len(key) or any(node < 1 or node > self.n_nodes for node in key):
            raise ValueError("Routes must contain unique sensor IDs in 1..N; depot 0 is implicit.")
        if key in self._cache:
            self.cache_hits += 1
            self._cache.move_to_end(key)
            value, route = self._cache[key]
            return value, list(route)
        self.cache_misses += 1
        if not key:
            value, route = 0.0, [0, 0]
        elif len(key) <= self.exact_cutoff:
            value, route = _held_karp(self.delay_matrix, key)
        else:
            value, route = _directed_insertion(self.delay_matrix, key, self.improvement_passes)
        self._cache[key] = (value, tuple(route))
        if len(self._cache) > self.cache_size:
            self._cache.popitem(last=False)
        return value, list(route)

    def validate_assignment(self, assignment):
        values = np.asarray(assignment)
        if values.shape != (self.n_nodes,) or not np.issubdtype(values.dtype, np.integer):
            raise ValueError("Assignment must have N integer AUV IDs; depot is not a task.")
        if (values < 0).any() or (values >= self.n_auvs).any():
            raise ValueError("Assignment contains an invalid AUV ID.")
        return values.astype(int).tolist()

    def evaluate(self, assignment):
        assignment = self.validate_assignment(assignment)
        allocation = {k: [i + 1 for i, owner in enumerate(assignment) if owner == k]
                      for k in range(self.n_auvs)}
        results = {}
        for k, nodes in allocation.items():
            delay, route = self.path(nodes)
            results[k] = {"path_delay": delay, "return_time_s": delay,
                          "visit_order": route, "solver": "exact" if len(nodes) <= self.exact_cutoff else "heuristic"}
        return max(result["path_delay"] for result in results.values()), allocation, results


def genetic_assignment(evaluator, pop_size=20, n_generations=30,
                       crossover_rate=0.8, mutation_rate=0.1, seed=42, top_k=1):
    if pop_size < 3 or n_generations < 0 or top_k < 1:
        raise ValueError("GA requires pop_size >= 3, n_generations >= 0 and top_k >= 1.")
    if not 0 <= crossover_rate <= 1 or not 0 <= mutation_rate <= 1:
        raise ValueError("GA probabilities must be in [0, 1].")
    rng = random.Random(seed)
    n, fleet = evaluator.n_nodes, evaluator.n_auvs
    # Include a balanced seed, while allowing unused AUVs in every solution.
    population = [[i % fleet for i in range(n)]]
    population += [[rng.randrange(fleet) for _ in range(n)] for _ in range(pop_size - 1)]
    hall = {}
    def cost(chromosome):
        key = tuple(chromosome)
        if key not in hall:
            hall[key] = evaluator.evaluate(chromosome)[0]
        return hall[key]
    def select():
        return min(rng.sample(population, 3), key=cost)[:]
    for _ in range(n_generations):
        new = [min(population, key=cost)[:]]
        while len(new) < pop_size:
            first, second = select(), select()
            if n > 1 and rng.random() < crossover_rate:
                cut = rng.randrange(1, n)
                first, second = first[:cut] + second[cut:], second[:cut] + first[cut:]
            for child in (first, second):
                new.append([rng.randrange(fleet) if rng.random() < mutation_rate else gene for gene in child])
        population = new[:pop_size]
    for item in population:
        cost(item)
    ranked = sorted(hall, key=lambda key: (hall[key], key))[:top_k]
    return [list(item) for item in ranked], float(hall[ranked[0]])


def ensure_depot(scenario):
    """Upgrade legacy sensor-only matrices in memory, preserving all sensor tasks.

    Depot is the center of grid cell (0,0,0), not the geometric corner of that cell.
    Existing sensor-to-sensor A* entries are reused; only 2N depot legs are added.
    Legacy files on disk are never rewritten by this adapter.
    """
    from auv_astar_edge_delay import Grid, astar_edge_delay
    metadata = scenario.metadata
    count = len(scenario.sensor_grids)
    if metadata.get("matrix_layout") == "depot_then_sensors":
        if metadata.get("depot_grid") != [0, 0, 0] or metadata.get("depot_index") != 0:
            raise ValueError("This project uses the common depot at grid (0,0,0), matrix index 0.")
        if np.shape(scenario.delay_matrix) != (count + 1, count + 1):
            raise ValueError("Depot metadata does not match matrix shape.")
        validate_matrix(scenario.delay_matrix)
        return scenario
    if np.shape(scenario.delay_matrix) != (count, count):
        raise ValueError("Unknown matrix layout: depot identity must be explicit.")
    matrix = np.zeros((count + 1, count + 1), dtype=np.float64)
    matrix[1:, 1:] = scenario.delay_matrix
    depot = Grid(0, 0, 0)
    speed = float(metadata["auv_speed_ms"])
    for i, sensor in enumerate(scenario.sensor_grids, 1):
        matrix[0, i] = astar_edge_delay(scenario.env, depot, sensor, speed)[0]
        matrix[i, 0] = astar_edge_delay(scenario.env, sensor, depot, speed)[0]
    scenario.delay_matrix = validate_matrix(matrix)
    metadata.update(matrix_layout="depot_then_sensors", depot_index=0,
                    depot_grid=[0, 0, 0], n_nodes=count,
                    objective="makespan", service_time_s=0.0,
                    legacy_sensor_edges_reused=True)
    return scenario
