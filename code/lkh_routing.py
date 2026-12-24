"""Strict native LKH routing, shared by GA, DQN rewards and final evaluation."""
import hashlib
import importlib
import importlib.util
import json
from pathlib import Path
import sys
import threading
import time

import numpy as np

from routing_makespan import RoutingEvaluator, route_delay

_LKH_LOCK = threading.Lock()


def load_elkai():
    """Use installed elkai or the verified, locally compiled vendor package."""
    try:
        return importlib.import_module('elkai')
    except ImportError:
        root = Path(__file__).resolve().parent.parent / 'third_party/elkai-2.0.1/elkai'
        if not (root / '_elkai.pyd').exists():
            raise RuntimeError('Native elkai/LKH is required. Install elkai, or run '
                               'python third_party/build_elkai.py on this Windows environment.')
        spec = importlib.util.spec_from_file_location('elkai', root / '__init__.py',
                                                     submodule_search_locations=[str(root)])
        module = importlib.util.module_from_spec(spec)
        sys.modules['elkai'] = module
        try:
            spec.loader.exec_module(module)
        except BaseException:
            sys.modules.pop('elkai', None)
            raise
        return module


class LKHRouteEvaluator(RoutingEvaluator):
    """LKH on each assigned subset; closed depot tour, directed delay matrix.

    Empty/single-sensor routes are unique and evaluated directly. Every cache
    miss with >=2 sensors calls native LKH, with no Held--Karp/2-opt fallback.
    The seed depends only on the full matrix and sensor subset, making route
    costs stable after cache eviction and equal across algorithms/seeds.
    """
    backend = 'lkh'

    def __init__(self, delay_matrix, n_auvs, runs=2, cache_size=20000):
        super().__init__(delay_matrix, n_auvs, exact_cutoff=1,
                         improvement_passes=0, cache_size=cache_size)
        if isinstance(runs, bool) or not isinstance(runs, (int, np.integer)) or runs < 1:
            raise ValueError('LKH runs must be a positive integer.')
        self.elkai = load_elkai()
        self.native = self.elkai._elkai
        self.runs = int(runs)
        self.matrix_hash = hashlib.sha256(self.delay_matrix.tobytes()).hexdigest()
        self.scale = min(1000.0, 1_000_000.0 / max(1.0, float(self.delay_matrix.max())))
        self.weights = np.rint(self.delay_matrix * self.scale).astype(np.int64)
        self.weights[(self.delay_matrix > 0) & (self.weights == 0)] = 1
        self.native_calls = 0
        self.native_seconds = 0.0
        self.trivial_calls = 0

    def path(self, nodes):
        key = tuple(sorted(int(node) for node in nodes))
        if len(set(key)) != len(key) or any(node < 1 or node > self.n_nodes for node in key):
            raise ValueError('Route sensors must be unique indices 1..N; depot is implicit.')
        if key in self._cache:
            self.cache_hits += 1
            self._cache.move_to_end(key)
            value, route = self._cache[key]
            return value, list(route)
        self.cache_misses += 1
        if len(key) < 2:
            self.trivial_calls += 1
            route = [0, *key, 0]
        else:
            indices = [0, *key]
            submatrix = self.weights[np.ix_(indices, indices)]
            seed = 1 + int.from_bytes(hashlib.sha256(
                (self.matrix_hash + ':' + ','.join(map(str, key))).encode('ascii')).digest()[:4],
                'little') % (2 ** 30)
            parameters = (f'RUNS = {self.runs}\nSEED = {seed}\nTRACE_LEVEL = 0\n'
                          'PROBLEM_FILE = :stdin:\n')
            problem = (f'TYPE : ATSP\nDIMENSION : {len(indices)}\n'
                       'EDGE_WEIGHT_TYPE : EXPLICIT\nEDGE_WEIGHT_FORMAT : FULL_MATRIX\n'
                       'EDGE_WEIGHT_SECTION\n' + '\n'.join(
                           ' '.join(map(str, row)) for row in submatrix) + '\nEOF\n')
            started = time.perf_counter()
            with _LKH_LOCK:
                tour = [int(node) - 1 for node in self.native.solve_problem(parameters, problem)]
            self.native_seconds += time.perf_counter() - started
            self.native_calls += 1
            if sorted(tour) != list(range(len(indices))):
                raise RuntimeError('Native LKH returned an invalid permutation.')
            start = tour.index(0)
            tour = tour[start:] + tour[:start]
            route = [indices[index] for index in tour] + [0]
        value = route_delay(self.delay_matrix, route) if key else 0.0
        self._cache[key] = value, tuple(route)
        if len(self._cache) > self.cache_size:
            self._cache.popitem(last=False)
        return value, list(route)

    def evaluate(self, assignment):
        value, allocation, results = super().evaluate(assignment)
        for owner, nodes in allocation.items():
            results[owner]['solver'] = 'lkh' if len(nodes) > 1 else 'trivial'
        return value, allocation, results

    def audit(self):
        binary = Path(self.native.__file__)
        return {'route_backend': 'lkh', 'implementation': 'elkai native LKH-3.0.8',
                'native_module': str(binary.resolve()),
                'native_binary_sha256': hashlib.sha256(binary.read_bytes()).hexdigest(),
                'native_calls': self.native_calls, 'native_seconds': self.native_seconds,
                'cache_hits': self.cache_hits, 'cache_misses': self.cache_misses,
                'trivial_calls': self.trivial_calls, 'cache_size': self.cache_size,
                'lkh_runs': self.runs, 'integer_scale': self.scale,
                'cost_sum': 'original float delay matrix, including depot return',
                'seed_rule': 'SHA256(full matrix hash + sorted sensor subset)',
                'delay_matrix_sha256': self.matrix_hash, 'fallback': False}

    def save_audit(self, path):
        Path(path).write_text(json.dumps(self.audit(), indent=2), encoding='utf-8')


def make_evaluator(matrix, fleet, backend='lkh', runs=2, exact_cutoff=7, cache_size=20000):
    if backend == 'lkh':
        return LKHRouteEvaluator(matrix, fleet, runs=runs, cache_size=cache_size)
    if backend == 'shared':
        return RoutingEvaluator(matrix, fleet, exact_cutoff, runs, cache_size)
    raise ValueError('Use route_backend=lkh (native required) or explicit shared legacy mode.')
