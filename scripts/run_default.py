"""Run the requested default experiment and average independent seeded runs.

Examples:
    python scripts/run_default.py
    python scripts/run_default.py --n-auvs 2 --grid-size 300 --device cpu
The 20 sensors exclude the common depot (matrix size is 21 x 21).
"""

# Allow direct execution in VS Code and from any working directory.
import sys
from pathlib import Path as _Path

_CODE_DIR = str(_Path(__file__).resolve().parents[1] / "code")
if _CODE_DIR not in sys.path:
    sys.path.insert(0, _CODE_DIR)

import argparse
from dataclasses import asdict, dataclass
import json
import math
from datetime import datetime
from pathlib import Path

import numpy as np

from generate_dataset import SPACE_SIZE_M, generate_dataset
from compare_algorithms import ALGORITHMS, optimizer_seeds, plot_comparison, run_comparison
from train_model import save_results_to_csv


# SUA CAC GIA TRI NAY, SAU DO BAM "Run Python File" TRONG VS CODE.
# N_SENSORS khong tinh depot. Moi scenario chay voi tung seed trong SEEDS.
N_AUVS = 4
N_SENSORS = 20
SEEDS = [42, 43, 44]
N_SCENARIOS = 1
DATASET_SEED = 42
TIMESTEPS = 10000
DEVICE = "auto"
PROJECT_DIR = Path(__file__).resolve().parent.parent


@dataclass(frozen=True)
class DefaultExperiment:
    n_nodes: int = 20
    n_auvs: int = 4
    grid_size: float = 100.0
    auv_speed: float = 1.0
    current_max: float = 0.8
    comm_radius: float = 100.0
    repeats: int = 30


DEFAULTS = DefaultExperiment()


def bounded_float(low, high):
    def parse(value):
        number = float(value)
        if not low <= number <= high:
            raise argparse.ArgumentTypeError(f"Choose a value in [{low}, {high}].")
        return number
    return parse


def positive_int(value):
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("Value must be positive.")
    return number


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--n-nodes", "--n_nodes", type=positive_int, default=DEFAULTS.n_nodes)
    parser.add_argument("--n-auvs", "--n_auvs", type=positive_int, default=DEFAULTS.n_auvs)
    # The explicit user request extends the image's 250 m upper limit to 300 m.
    parser.add_argument("--grid-size", "--grid_size", type=bounded_float(80, 300), default=DEFAULTS.grid_size)
    parser.add_argument("--auv-speed", type=bounded_float(1, 3), default=DEFAULTS.auv_speed)
    parser.add_argument("--current-max", type=bounded_float(0.2, 1), default=DEFAULTS.current_max)
    parser.add_argument("--comm-radius", type=bounded_float(100, 300), default=DEFAULTS.comm_radius)
    parser.add_argument("--repeats", type=positive_int, default=DEFAULTS.repeats,
                        help="Independent scenarios/training seeds (default: 30); reduce for a smoke test")
    parser.add_argument("--timesteps", type=positive_int, default=10000)
    parser.add_argument("--models", nargs="+", choices=["all", *ALGORITHMS], default=["all"],
                        help="all (GA, NDQN, QRDQN), or a space-separated subset")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--seeds", nargs="+", type=int, default=None,
                        help="Optimizer seeds per scenario, shared by every algorithm; default: --seed + scenario_id")
    parser.add_argument("--ga-pop", type=positive_int, default=100)
    parser.add_argument("--ga-generations", type=positive_int, default=150)
    parser.add_argument("--drl-ga-pop", type=positive_int, default=20)
    parser.add_argument("--drl-ga-generations", type=positive_int, default=30)
    parser.add_argument("--lkh-runs", "--route-passes", dest="route_passes", type=positive_int, default=2,
                        help="Native LKH runs per uncached nontrivial AUV route (all three algorithms)")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--output", type=Path, default=PROJECT_DIR.parent / "result/default_experiment")
    return parser


def summarize(results):
    summary = []
    for model in dict.fromkeys(row["model"] for row in results):
        selected = [row for row in results if row["model"] == model]
        good = [row for row in selected if row["status"] == "success"]
        row = {"model": model, "n_runs": len(selected), "n_success": len(good),
               "n_failed": len(selected) - len(good)}
        for metric in ("makespan_s", "policy_makespan_s", "ga_makespan_s", "elapsed_seconds"):
            values = [item[metric] for item in good if item.get(metric) is not None and np.isfinite(item[metric])]
            row[f"n_{metric}"] = len(values)
            row[f"mean_{metric}"] = float(np.mean(values)) if values else None
            # Population std of the observed runs; explicitly recorded in the config.
            row[f"std_{metric}"] = float(np.std(values)) if values else None
        summary.append(row)
    return summary


def run_default(args):
    if args.n_nodes < 1 or args.n_auvs < 1:
        raise ValueError("Sensor and AUV counts must be positive.")
    cells = math.ceil(SPACE_SIZE_M / args.grid_size)
    if args.n_nodes > cells ** 3 - 1:
        raise ValueError(f"At most {cells ** 3 - 1} sensors fit in this grid, excluding depot.")
    if not 0 <= args.seed < 2 ** 32 or args.seed + args.repeats - 1 >= 2 ** 32:
        raise ValueError("Dataset seeds must lie in [0, 2**32).")
    optimizer_seeds(args.seed, 0, args.seeds)
    if args.ga_pop < 5 or args.drl_ga_pop < 3:
        raise ValueError("Standalone GA population must be >= 5; DRL GA population must be >= 3.")
    if "all" in args.models and len(args.models) != 1:
        raise ValueError("Use --models all alone, or select a subset such as --models ga ndqn.")
    models = ALGORITHMS if args.models == ["all"] else tuple(dict.fromkeys(args.models))
    folder = args.output
    folder.mkdir(parents=True, exist_ok=True)
    config = {"objective": "makespan", "space_size_m": SPACE_SIZE_M,
              "depot_grid": [0, 0, 0], "sensor_count_excludes_depot": True,
              "defaults": asdict(DEFAULTS), "std_ddof": 0,
              "algorithms": list(models),
              "seed_rule": "explicit --seeds crossed with every scenario; otherwise --seed + scenario_id",
              "route_backend": "lkh", "lkh_runs": args.route_passes, "equal_route_settings": True,
              "comparison_note": "Search budgets differ; generations and timesteps are not equivalent.",
              "parameters": {key: str(value) if isinstance(value, Path) else value
                             for key, value in vars(args).items()}}
    (folder / "default_experiment_config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    print(f"Fixed space: {SPACE_SIZE_M:g} m per side; sensors={args.n_nodes}, "
          f"AUVs={args.n_auvs}, grid={args.grid_size:g} m; repeats={args.repeats}")
    # Explicitly pass every physical setting: generic generators may otherwise randomize.
    generate_dataset(n_scenarios=args.repeats, output_dir=str(folder / "dataset"),
                      base_seed=args.seed, n_nodes=args.n_nodes, n_auvs=args.n_auvs,
                      grid_size=args.grid_size, auv_speed=args.auv_speed,
                      current_max=args.current_max, comm_radius=args.comm_radius, verbose=False)
    results = run_comparison(folder / "dataset", folder / "training", args.timesteps,
                             models=models, seed=args.seed, seeds=args.seeds, device=args.device,
                             ga_pop_size=args.ga_pop, ga_generations=args.ga_generations,
                             drl_ga_pop_size=args.drl_ga_pop, drl_ga_generations=args.drl_ga_generations,
                             route_passes=args.route_passes, verbose=1)
    summary = summarize(results)
    save_results_to_csv(summary, folder / "summary.csv")
    (folder / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    plot_comparison(results, folder / "plots")
    for row in summary:
        print(row)
    return int(any(row["status"] != "success" for row in results))


def main(argv=None):
    parser = build_parser()
    # CLI options override these settings, including in Anaconda Prompt.
    parser.set_defaults(n_nodes=N_SENSORS, n_auvs=N_AUVS, seeds=SEEDS,
                        repeats=N_SCENARIOS, seed=DATASET_SEED,
                        timesteps=TIMESTEPS, device=DEVICE,
                        output=PROJECT_DIR.parent / "result" /
                        (f"{N_SENSORS}sensors_{N_AUVS}auvs_" +
                         datetime.now().strftime("%Y%m%d_%H%M%S_%f")))
    try:
        return run_default(parser.parse_args(argv))
    except ValueError as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    raise SystemExit(main())
