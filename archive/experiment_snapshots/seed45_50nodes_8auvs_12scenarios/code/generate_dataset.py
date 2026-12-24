"""Standard (1000 m cube) datasets for closed-depot makespan."""
from dataset_makespan import Scenario, ScenarioLoader, load_scenario, save_scenario, dataset_cli
from dataset_makespan import generate_scenario as _scenario, generate_dataset as _dataset

SPACE_SIZE_M = 1000.0
PARAM_SPACE = {"n_nodes": [4, 6, 8, 10, 12, 16, 20], "n_auvs": [2, 3, 4, 5],
               "grid_size": [100.0, 125.0, 200.0], "auv_speed": [1.0, 1.5, 2.0, 2.5, 3.0],
               "current_max": [0.2, 0.4, 0.6, 0.8, 1.0]}


def generate_scenario(*args, **kwargs):
    return _scenario(*args, space_size=SPACE_SIZE_M, **kwargs)


def generate_dataset(**kwargs):
    return _dataset(space_size=SPACE_SIZE_M, param_space=PARAM_SPACE, **kwargs)


if __name__ == "__main__":
    dataset_cli(generate_dataset)
