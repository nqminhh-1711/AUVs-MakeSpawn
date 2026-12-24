"""GA + N-step DQN for minimum closed-depot makespan.

Input matrix: depot index 0, sensors 1..N. Shared implementation: makespan_rl.py.
"""
from makespan_rl import GAMakespanAlgorithm, UWSNTaskAllocationEnv, model_cli
from routing_makespan import RoutingEvaluator, genetic_assignment
from lkh_routing import LKHRouteEvaluator


class GANDQNAlgorithm(GAMakespanAlgorithm):
    algorithm = "ndqn"


def run_ga(delay_matrix, n_auvs, pop_size=20, n_generations=30,
           crossover_rate=0.8, mutation_rate=0.1, lkh_runs=2, seed=42):
    evaluator = LKHRouteEvaluator(delay_matrix, n_auvs, runs=lkh_runs)
    pool, value = genetic_assignment(evaluator, pop_size, n_generations,
                                     crossover_rate, mutation_rate, seed)
    return pool[0], value


def _compute_path_single(delay_matrix, nodes, runs=2):
    return LKHRouteEvaluator(delay_matrix, 1, runs=runs).path(nodes)


def _compute_all_delays(delay_matrix, allocation, runs=2):
    from auv_lkh_path_delay import compute_all_auv_path_delays
    return compute_all_auv_path_delays(delay_matrix, allocation, runs=runs, verbose=False)


if __name__ == "__main__":
    model_cli(GANDQNAlgorithm)
