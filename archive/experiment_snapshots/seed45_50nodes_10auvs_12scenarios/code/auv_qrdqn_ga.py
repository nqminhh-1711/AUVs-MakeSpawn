"""GA + native N-step QRDQN with the same makespan objective as NDQN."""
from makespan_rl import GAMakespanAlgorithm, UWSNTaskAllocationEnv, model_cli
from routing_makespan import RoutingEvaluator, genetic_assignment
from lkh_routing import LKHRouteEvaluator


class GA_QRDQNAlgorithm(GAMakespanAlgorithm):
    algorithm = "qrdqn"


def run_ga(delay_matrix, n_auvs, pop_size=20, n_generations=30,
           crossover_rate=0.8, mutation_rate=0.1, lkh_runs=2, seed=42, top_k=5):
    evaluator = LKHRouteEvaluator(delay_matrix, n_auvs, runs=lkh_runs)
    return genetic_assignment(evaluator, pop_size, n_generations,
                               crossover_rate, mutation_rate, seed, top_k)


if __name__ == "__main__":
    model_cli(GA_QRDQNAlgorithm)
