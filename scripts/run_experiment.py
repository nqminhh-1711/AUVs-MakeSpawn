"""Compare NDQN and QRDQN using closed-depot makespan in seconds."""

# Allow direct execution in VS Code and from any working directory.
import sys
from pathlib import Path as _Path

_CODE_DIR = str(_Path(__file__).resolve().parents[1] / "code")
if _CODE_DIR not in sys.path:
    sys.path.insert(0, _CODE_DIR)

from project_paths import RESULT_DIR, DATASET_DIR
import argparse
import json
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")  # Batch experiments export images without a desktop/Tk session.
import matplotlib.pyplot as plt

from auv_astar_edge_delay import Grid, UnderwaterEnvironment, build_edge_delay_matrix
from dataset_makespan import Scenario, ScenarioLoader
from generate_dataset import generate_scenario
from train_model import MODELS, run_training, save_results_to_csv

CFG = dict(n_nodes=20, n_auvs=4, auv_speed=1.0, current_max=0.8,
           grid_size=100.0, comm_radius=100.0, n_repeats=30, total_steps=10000,
           ga_pop=20, ga_gen=30, lkh_runs=2, seed_base=0, n_hpo_trials=10,
           output_dir=str(RESULT_DIR / 'makespan'), device="auto", hpo="none")
SWEEPS = {
    "fig3": ("n_nodes", [4, 8, 12, 16, 20]),
    "fig4": ("current", ["with", "without"]),
    "fig5": ("convergence", [0]),
    "fig6": ("n_auvs", [2, 3, 4, 5, 6]),
    "fig8": ("auv_speed", [1.0, 1.5, 2.0, 2.5, 3.0]),
    "fig9": ("comm_radius", [100.0, 200.0, 300.0])}


def _make_scenario(cfg, seed, loader=None, without_current=False):
    """Use real geometry/current fields; never rescale delay matrices by a guessed factor."""
    if loader is None:
        return generate_scenario(
            seed, seed, cfg["n_nodes"], cfg["n_auvs"], cfg["grid_size"],
            cfg["auv_speed"], 0.0 if without_current else cfg["current_max"],
            comm_radius=cfg["comm_radius"], verbose=False)
    records = loader.filter(n_nodes=cfg["n_nodes"])
    if not records:
        raise ValueError(f"Dataset has no {cfg['n_nodes']}-sensor scenario; supply a matching dataset or omit --dataset_dir.")
    original = loader.load(records[seed % len(records)]["scenario_id"])
    metadata = dict(original.metadata)
    metadata["n_auvs"] = cfg["n_auvs"]
    metadata["comm_radius_m"] = cfg["comm_radius"]
    speed = cfg["auv_speed"]
    field = np.zeros_like(original.env.current) if without_current else original.env.current
    env = UnderwaterEnvironment(original.env.nx, original.env.ny, original.env.nz,
                                original.env.grid_size, current_field=field,
                                space_size=original.env.space_size)
    # Reuse the saved matrix only when its physical travel assumptions match.
    if not without_current and speed == metadata["auv_speed_ms"]:
        matrix = original.delay_matrix
    else:
        matrix, _ = build_edge_delay_matrix(env, [Grid(0, 0, 0)] + original.sensor_grids,
                                             speed, verbose=False)
    metadata["auv_speed_ms"] = speed
    if without_current:
        metadata["current_max_ms"] = 0.0
    return Scenario(original.scenario_id, metadata, env, original.sensor_grids, matrix)


def run_figure(figure, cfg, output_dir, dataset_loader=None):
    axis, values = SWEEPS[figure]
    folder = Path(output_dir) / figure
    folder.mkdir(parents=True, exist_ok=True)
    rows, histories = [], {name: [] for name in MODELS}
    if figure == "fig9":
        print("Fig9: communication radius does not affect travel-only makespan; no artificial delay scaling is applied.")
    for value in values:
        for rep in range(cfg["n_repeats"]):
            # Common random numbers across models and sweep settings.
            seed = cfg["seed_base"] + rep
            local = dict(cfg)
            if axis in ("n_nodes", "n_auvs", "auv_speed", "comm_radius"):
                local[axis] = value
            if figure == "fig3":
                local["n_auvs"] = 2
            scenario = _make_scenario(local, seed, dataset_loader,
                                       without_current=figure == "fig4" and value == "without")
            for name, cls in MODELS.items():
                path = folder / str(value) / f"repeat_{rep}" / name
                agent = cls(scenario.delay_matrix, local["n_auvs"], output_dir=str(path),
                            use_hpo=cfg["hpo"] in ("all", name),
                            n_hpo_trials=cfg["n_hpo_trials"],
                            hpo_timesteps=cfg.get("hpo_timesteps", 2000),
                            ga_pop_size=cfg["ga_pop"], ga_generations=cfg["ga_gen"],
                            lkh_runs=cfg["lkh_runs"], seed=seed, device=cfg["device"],
                            eval_freq=max(1, min(cfg["total_steps"], local["n_nodes"] * 50)),
                            checkpoint_freq=max(1, cfg["total_steps"]), verbose=0)
                try:
                    agent.train(cfg["total_steps"])
                    agent.load_best_model()
                    _, makespan, _ = agent.get_best_strategy()
                    rows.append({"figure": figure, "parameter": axis, "value": value,
                                 "repeat": rep, "model": name, "seed": seed,
                                 "scenario_id": scenario.scenario_id,
                                 "grid_size_m": scenario.metadata["grid_size_m"],
                                 "auv_speed_ms": scenario.metadata["auv_speed_ms"],
                                 "current_max_ms": scenario.metadata["current_max_ms"],
                                 "makespan_s": makespan, "policy_makespan_s": agent.policy_makespan,
                                 "ga_makespan_s": agent.ga_delay, "solution_source": agent.incumbent.source})
                    histories[name].append(list(agent.metrics_cb.episode_delays))
                    print(f"{figure} {value} repeat={rep} {name}: makespan={makespan:.3f}s, policy={agent.policy_makespan:.3f}s")
                finally:
                    agent.close()
                save_results_to_csv(rows, folder / "results.csv")
    fig, ax = plt.subplots(figsize=(8, 5))
    if figure == "fig5":
        curve_rows = []
        for name, runs in histories.items():
            usable = [run for run in runs if run]
            if not usable:
                continue
            count = min(map(len, usable))
            data = np.asarray([run[:count] for run in usable])
            mean, std = data.mean(axis=0), data.std(axis=0)
            episodes = np.arange(1, count + 1)
            ax.plot(episodes, mean, label=f"{name}: training episodes")
            ax.fill_between(episodes, mean - std, mean + std, alpha=0.15)
            curve_rows.extend({"model": name, "episode": int(ep), "mean_makespan_s": float(m),
                               "std_makespan_s": float(s)} for ep, m, s in zip(episodes, mean, std))
        if curve_rows:
            save_results_to_csv(curve_rows, folder / "convergence.csv")
        ax.set_xlabel("Training episode")
    else:
        summary = []
        for name in MODELS:
            means, deviations = [], []
            for value in values:
                data = [row["makespan_s"] for row in rows if row["model"] == name and row["value"] == value]
                means.append(float(np.mean(data)))
                deviations.append(float(np.std(data)))
                summary.append({"model": name, axis: value, "mean_makespan_s": means[-1], "std_makespan_s": deviations[-1]})
            ax.errorbar(range(len(values)), means, yerr=deviations, marker="o", capsize=3,
                        label=f"{name}: best feasible (GA + search)")
        save_results_to_csv(summary, folder / "summary.csv")
        ax.set_xticks(range(len(values)), [str(v) for v in values])
        ax.set_xlabel(axis)
    ax.set_ylabel("Makespan: last AUV return to depot (s)")
    ax.set_title(f"{figure}: closed-depot makespan")
    ax.grid(alpha=0.3)
    if ax.lines:
        ax.legend()
    fig.tight_layout()
    fig.savefig(folder / f"{figure}.png", dpi=150)
    plt.close(fig)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiment", choices=["standard", "massive", "massive_all_algorithms"], default="standard")
    parser.add_argument("--fig", choices=[*SWEEPS, "all"], default="fig6")
    parser.add_argument("--dataset_dir", default=None)
    parser.add_argument("--fig4_dataset_dir", default=None, help="Legacy option: dataset folder used by fig4")
    parser.add_argument("--output_dir", default=CFG["output_dir"])
    for key in ("n_repeats", "total_steps", "n_hpo_trials", "n_nodes", "n_auvs"):
        parser.add_argument(f"--{key}", type=int, default=CFG[key])
    parser.add_argument("--hpo_timesteps", type=int, default=2000)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--hpo", choices=["none", "ndqn", "qrdqn", "all"], default="none")
    parser.add_argument("--verbose", type=int, default=1)
    args = parser.parse_args()
    if min(args.n_repeats, args.total_steps, args.n_nodes, args.n_auvs) < 1:
        parser.error("Repeat count, timesteps, sensors and fleet size must be positive.")
    cfg = {**CFG, **vars(args)}
    folder = Path(args.output_dir)
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "experiment_config.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")
    if args.experiment != "standard":
        if not args.dataset_dir:
            parser.error("Massive experiments require --dataset_dir.")
        hpo = tuple(MODELS) if args.hpo == "all" else (() if args.hpo == "none" else (args.hpo,))
        rows = run_training(args.dataset_dir, folder, args.total_steps,
                            hpo_models=hpo, n_hpo_trials=args.n_hpo_trials,
                            hpo_timesteps=args.hpo_timesteps, device=args.device, verbose=args.verbose)
        return int(any(row["status"] != "success" for row in rows))
    figures = list(SWEEPS) if args.fig == "all" else [args.fig]
    for figure in figures:
        path = args.fig4_dataset_dir if figure == "fig4" and args.fig4_dataset_dir else args.dataset_dir
        loader = ScenarioLoader(path) if path else None
        run_figure(figure, cfg, folder, loader)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
