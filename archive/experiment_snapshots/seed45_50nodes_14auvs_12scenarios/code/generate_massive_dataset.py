"""Massive datasets in the same fixed 1000 m cube as standard experiments."""
from dataset_makespan import Scenario, ScenarioLoader, load_scenario, save_scenario, dataset_cli
from dataset_makespan import generate_scenario as _scenario, generate_dataset as _dataset

SPACE_SIZE_M = 1000.0
PARAM_SPACE = {"n_nodes": list(range(10, 101, 10)), "n_auvs": list(range(4, 21, 2)),
               "grid_size": [100.0, 125.0, 200.0], "auv_speed": [1.0, 1.5, 2.0, 2.5, 3.0],
               "current_max": [0.2, 0.4, 0.6, 0.8, 1.0]}


def generate_scenario(*args, **kwargs):
    return _scenario(*args, space_size=SPACE_SIZE_M, **kwargs)


def generate_dataset(**kwargs):
    return _dataset(space_size=SPACE_SIZE_M, param_space=PARAM_SPACE, **kwargs)


if __name__ == "__main__":
    dataset_cli(generate_dataset)
