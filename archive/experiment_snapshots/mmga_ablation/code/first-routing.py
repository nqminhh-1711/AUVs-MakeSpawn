"""Independent hybrid population initialization for the standalone GA.

40% distance clustering, 40% whole-fleet makespan greedy, 20% random.
The supplied evaluator defines the route solver; no dependency on auv_ga.py.
Sensor IDs are matrix indices 1..N; depot 0 is never a chromosome gene.
"""
from numbers import Integral
import random


class PopulationInitializer:
    def __init__(self, evaluator, pop_size=100, seed=42, rng=None):
        if isinstance(pop_size, bool) or not isinstance(pop_size, Integral) or pop_size < 1:
            raise ValueError("Population size must be a positive integer.")
        self.evaluator = evaluator
        self.pop_size = pop_size
        self.n_nodes, self.n_auvs = evaluator.n_nodes, evaluator.n_auvs
        # Share the GA's generator when supplied, preserving the evolution RNG stream.
        self.rng = rng if rng is not None else random.Random(seed)
        matrix = evaluator.delay_matrix[1:, 1:]
        # Symmetrize only for clustering; greedy route times use directed D.
        self.clustering_distances = (matrix + matrix.T) / 2.0

    def _cluster_seed(self):
        count = min(self.n_nodes, self.n_auvs)
        centers = [self.rng.randrange(self.n_nodes)]
        while len(centers) < count:
            remaining = [i for i in range(self.n_nodes) if i not in centers]
            separation = {i: min(self.clustering_distances[i, c] for c in centers) for i in remaining}
            farthest = max(separation.values())
            centers.append(self.rng.choice([i for i in remaining if separation[i] == farthest]))
        labels = self.rng.sample(range(self.n_auvs), count)
        chromosome = [labels[min(range(count), key=lambda j: self.clustering_distances[i, centers[j]])]
                      for i in range(self.n_nodes)]
        # Tied/zero distances must not erase a selected center's cluster.
        for center, label in zip(centers, labels):
            chromosome[center] = label
        return chromosome

    def _greedy_seed(self):
        order = list(range(1, self.n_nodes + 1))
        self.rng.shuffle(order)
        groups = [[] for _ in range(self.n_auvs)]
        times = [0.0] * self.n_auvs
        chromosome = [-1] * self.n_nodes
        for sensor in order:
            candidates = []
            for owner in range(self.n_auvs):
                new_time = self.evaluator.path(groups[owner] + [sensor])[0]
                other_max = max((times[k] for k in range(self.n_auvs) if k != owner), default=0.0)
                candidates.append((max(new_time, other_max), owner, new_time))
            best = min(item[0] for item in candidates)
            _, owner, new_time = self.rng.choice([item for item in candidates if item[0] == best])
            chromosome[sensor - 1] = owner
            groups[owner].append(sensor)
            times[owner] = new_time
        return chromosome

    def initialize_population(self):
        cluster_count = self.pop_size * 40 // 100
        greedy_count = self.pop_size * 40 // 100
        random_count = self.pop_size - cluster_count - greedy_count
        counts = {"cluster": cluster_count, "greedy": greedy_count, "random": random_count}
        population = [self._cluster_seed() for _ in range(cluster_count)]
        population += [self._greedy_seed() for _ in range(greedy_count)]
        population += [[self.rng.randrange(self.n_auvs) for _ in range(self.n_nodes)]
                       for _ in range(random_count)]
        self.rng.shuffle(population)
        return population, counts


def initialize_population(evaluator, pop_size=100, seed=42, rng=None):
    """Return (population, counts); reusable without running GA evolution."""
    return PopulationInitializer(evaluator, pop_size, seed, rng).initialize_population()
