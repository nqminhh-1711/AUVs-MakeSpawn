"""Dataset generation and I/O with an explicit common depot; no energy model."""
from project_paths import RESULT_DIR, DATASET_DIR
from dataclasses import dataclass
from datetime import datetime
import hashlib
import json
from pathlib import Path

import numpy as np
from auv_astar_edge_delay import Grid, UnderwaterEnvironment, build_edge_delay_matrix
from routing_makespan import ensure_depot


@dataclass
class Scenario:
    scenario_id: int
    metadata: dict
    env: UnderwaterEnvironment
    sensor_grids: list
    delay_matrix: np.ndarray


def _checksum(array):
    return hashlib.sha256(np.asarray(array).tobytes()).hexdigest()[:16]


def generate_scenario(scenario_id, seed, n_nodes, n_auvs, grid_size, auv_speed,
                      current_max, comm_radius=100.0, verbose=False, space_size=1000.0):
    if n_nodes < 1 or n_auvs < 1 or grid_size <= 0 or space_size <= 0 or auv_speed <= 0 or current_max < 0:
        raise ValueError("Invalid scenario dimensions, fleet size or velocities.")
    rng = np.random.default_rng(seed)
    cells = int(np.ceil(space_size / grid_size))
    if n_nodes > cells ** 3 - 1:
        raise ValueError("Not enough distinct non-depot cells for the requested sensors.")
    current = rng.uniform(-current_max, current_max, (cells, cells, cells, 3)).astype(np.float32)
    current[..., 2] *= 0.2
    env = UnderwaterEnvironment(cells, cells, cells, grid_size, current_field=current,
                                space_size=space_size)
    positions, sensors = {(0, 0, 0)}, []
    while len(sensors) < n_nodes:
        coord = tuple(int(x) for x in rng.integers(0, cells, size=3))
        if coord not in positions:
            positions.add(coord)
            sensors.append(Grid(*coord))
    matrix, _ = build_edge_delay_matrix(env, [Grid(0, 0, 0)] + sensors, auv_speed, verbose=verbose)
    off_diagonal = matrix[~np.eye(len(matrix), dtype=bool)]
    metadata = {
        "schema_version": 2, "scenario_id": scenario_id, "seed": seed,
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "grid_dims": [cells] * 3, "grid_size_m": grid_size, "space_size_m": space_size,
        "grid_boundary": "clipped",
        "current_max_ms": current_max, "n_nodes": n_nodes, "n_auvs": n_auvs,
        "auv_speed_ms": auv_speed, "comm_radius_m": comm_radius,
        "sensor_grids": [[g.x, g.y, g.z] for g in sensors],
        "matrix_layout": "depot_then_sensors", "depot_grid": [0, 0, 0], "depot_index": 0,
        "objective": "makespan", "service_time_s": 0.0,
        "astar_heuristic": "euclidean_global_speed_lower_bound",
        "delay_stats": {"min_s": float(off_diagonal.min()), "max_s": float(matrix.max()),
                        "mean_s": float(off_diagonal.mean()),
                        "asymmetry": float(np.abs(matrix - matrix.T).max())},
        "checksum_sha256": _checksum(matrix)}
    return Scenario(scenario_id, metadata, env, sensors, matrix)


def save_scenario(scenario, output_dir):
    scenario = ensure_depot(scenario)
    folder = Path(output_dir) / f"scenario_{scenario.scenario_id:04d}"
    folder.mkdir(parents=True, exist_ok=True)
    metadata = dict(scenario.metadata, checksum_sha256=_checksum(scenario.delay_matrix))
    (folder / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    np.savez_compressed(folder / "arrays.npz", current_field=scenario.env.current,
                        sensor_grids=np.array([[g.x, g.y, g.z] for g in scenario.sensor_grids]),
                        delay_matrix=scenario.delay_matrix)
    return str(folder)


def load_scenario(scenario_dir):
    folder = Path(scenario_dir)
    metadata = json.loads((folder / "metadata.json").read_text(encoding="utf-8"))
    with np.load(folder / "arrays.npz") as arrays:
        matrix = arrays["delay_matrix"].copy()
        if metadata.get("checksum_sha256") and _checksum(matrix) != metadata["checksum_sha256"]:
            raise ValueError(f"Dataset checksum mismatch: {folder}")
        env = UnderwaterEnvironment(*metadata["grid_dims"], grid_size=metadata["grid_size_m"],
                                    current_field=arrays["current_field"],
                                    space_size=metadata["space_size_m"] if metadata.get("grid_boundary") == "clipped" else None)
        sensors = [Grid(*(int(x) for x in row)) for row in arrays["sensor_grids"]]
    if int(metadata.get("n_nodes", len(sensors))) != len(sensors):
        raise ValueError("Sensor count does not match dataset metadata.")
    scenario = ensure_depot(Scenario(metadata["scenario_id"], metadata, env, sensors, matrix))
    scenario.metadata.pop("energy_model", None)
    return scenario


class ScenarioLoader:
    def __init__(self, dataset_dir):
        self.dataset_dir = str(dataset_dir)
        self.index = json.loads((Path(dataset_dir) / "index.json").read_text(encoding="utf-8"))
        self._records = self.index["records"]

    def __len__(self):
        return len(self._records)

    def __repr__(self):
        return f"ScenarioLoader(dir={self.dataset_dir!r}, n_scenarios={len(self)})"

    def load(self, scenario_id):
        return load_scenario(Path(self.dataset_dir) / f"scenario_{scenario_id:04d}")

    def filter(self, **kwargs):
        return [r for r in self._records if all(r.get(k) == v for k, v in kwargs.items())]

    def load_all(self):
        return [self.load(record["scenario_id"]) for record in self._records]

    def summary(self):
        return self.index.get("summary", {})


def generate_dataset(n_scenarios=40, output_dir=str(DATASET_DIR), base_seed=0,
                      auv_speed=None, n_nodes=None, n_auvs=None, current_max=None,
                      comm_radius=None, verbose=True, *, space_size=1000.0,
                      param_space=None, grid_size=None):
    if n_scenarios < 1:
        raise ValueError("n_scenarios must be positive.")
    folder = Path(output_dir)
    folder.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(base_seed)
    records = []
    def choose(value, key):
        return value if value is not None else rng.choice(param_space[key]).item()
    for sid in range(n_scenarios):
        scenario = generate_scenario(
            sid, base_seed + sid, int(choose(n_nodes, "n_nodes")), int(choose(n_auvs, "n_auvs")),
            float(choose(grid_size, "grid_size")), float(choose(auv_speed, "auv_speed")),
            float(choose(current_max, "current_max")),
            comm_radius=100.0 if comm_radius is None else comm_radius,
            verbose=verbose, space_size=space_size)
        save_scenario(scenario, folder)
        records.append({key: scenario.metadata[key] for key in (
            "scenario_id", "seed", "n_nodes", "n_auvs", "grid_size_m", "auv_speed_ms", "current_max_ms", "comm_radius_m")})
    index = {"schema_version": 2, "objective": "makespan", "n_scenarios": len(records),
             "records": records, "summary": {
                 "n_nodes_values": sorted({r["n_nodes"] for r in records}),
                 "n_auvs_values": sorted({r["n_auvs"] for r in records})}}
    (folder / "index.json").write_text(json.dumps(index, indent=2), encoding="utf-8")
    if verbose:
        print(f"Saved {len(records)} depot-aware scenarios to {folder}")


def dataset_cli(generate):
    import argparse
    parser = argparse.ArgumentParser(description="Generate A* travel-time matrices with depot (0,0,0)")
    parser.add_argument("--n_scenarios", type=int, default=40)
    parser.add_argument("--output_dir", default=str(DATASET_DIR))
    parser.add_argument("--base_seed", type=int, default=0)
    parser.add_argument("--n_nodes", type=int)
    parser.add_argument("--n_auvs", type=int)
    parser.add_argument("--auv_speed", type=float)
    parser.add_argument("--current_max", type=float)
    parser.add_argument("--comm_radius", type=float)
    parser.add_argument("--grid_size", type=float)
    parser.add_argument("--quiet", action="store_true")
    args = vars(parser.parse_args())
    args["verbose"] = not args.pop("quiet")
    generate(**args)
