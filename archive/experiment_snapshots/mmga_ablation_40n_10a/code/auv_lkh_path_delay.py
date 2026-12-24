"""Closed-depot delay utilities using the same native LKH as GA and DRL."""
from project_paths import RESULT_DIR, DATASET_DIR
import numpy as np
from lkh_routing import LKHRouteEvaluator


def compute_path_delay(delay_matrix, node_indices, runs=2):
    """Return seconds and a route [0, sensor, ..., 0]; sensor IDs are 1..N."""
    return LKHRouteEvaluator(delay_matrix, 1, runs=runs).path(node_indices)


def compute_all_auv_path_delays(delay_matrix, allocation, runs=2, verbose=True):
    evaluator = LKHRouteEvaluator(delay_matrix, max(allocation, default=0) + 1, runs=runs)
    assignment = [-1] * evaluator.n_nodes
    for owner, nodes in allocation.items():
        if not isinstance(owner, int) or owner < 0:
            raise ValueError("AUV IDs must be nonnegative integers.")
        for node in nodes:
            if not 1 <= node <= evaluator.n_nodes or assignment[node - 1] != -1:
                raise ValueError("Each sensor 1..N must be assigned exactly once; depot 0 is implicit.")
            assignment[node - 1] = owner
    value, _, results = evaluator.evaluate(assignment)
    if verbose:
        for owner, result in results.items():
            print(f"AUV {owner}: {result['visit_order']}; return={result['path_delay']:.6f} s")
        print(f"Makespan: {value:.6f} s")
    return value, results


def visualize_allocation(sensor_positions, allocation, results, collection_delay,
                          title="Closed-depot AUV makespan", save_path="auv_routes.png"):
    """Positions must follow matrix indexing, including depot at row 0."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    positions = np.asarray(sensor_positions)
    fig, ax = plt.subplots(figsize=(9, 7))
    for owner, result in results.items():
        route = result["visit_order"]
        xy = positions[route, :2]
        ax.plot(xy[:, 0], xy[:, 1], "o-", label=f"AUV {owner}: {result['path_delay']:.1f}s")
    ax.scatter(*positions[0, :2], marker="*", s=250, color="black", label="Depot")
    ax.set_title(f"{title}; makespan={collection_delay:.2f}s")
    ax.legend()
    fig.tight_layout()
    fig.savefig(save_path, dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    import argparse
    from dataset_makespan import ScenarioLoader
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset_dir", default=str(DATASET_DIR))
    parser.add_argument("--scenario_id", type=int, default=0)
    args = parser.parse_args()
    scenario = ScenarioLoader(args.dataset_dir).load(args.scenario_id)
    fleet = scenario.metadata["n_auvs"]
    allocation = {k: list(range(k + 1, len(scenario.delay_matrix), fleet)) for k in range(fleet)}
    compute_all_auv_path_delays(scenario.delay_matrix, allocation)
