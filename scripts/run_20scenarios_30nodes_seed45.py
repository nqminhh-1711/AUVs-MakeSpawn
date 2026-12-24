"""Run 1 seed (seed=45) across 20 scenarios (30 nodes, 4 AUVs) for GA, mmGA, GA-NDQN, GA-QRDQN.

Generates:
- Dataset of 20 scenarios in parallel (30 nodes, 4 AUVs, 1000m cube, grid 100m, current_max 0.8)
- Per-scenario results + summary.csv / summary.json
- Individual convergence charts for each method (mean +/- std over 20 scenarios)
- Combined 2x2 convergence chart and bar chart comparing mean makespan & runtime
"""

# Allow direct execution in VS Code and from any working directory.
import sys
from pathlib import Path as _Path

_CODE_DIR = str(_Path(__file__).resolve().parents[1] / "code")
if _CODE_DIR not in sys.path:
    sys.path.insert(0, _CODE_DIR)

from concurrent.futures import ProcessPoolExecutor, as_completed
import csv
import json
import os
from pathlib import Path
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from dataset_makespan import ScenarioLoader, generate_scenario, save_scenario
from generate_dataset import SPACE_SIZE_M


SEED = 45
N_SCENARIOS = 20
N_NODES = 30
N_AUVS = 4
GRID_SIZE = 100.0
AUV_SPEED = 1.0
CURRENT_MAX = 0.8
COMM_RADIUS = 100.0
LKH_RUNS = 2
GA_POP = 100
GA_GENS = 150
DRL_TIMESTEPS = 10000
DRL_GA_POP = 20
DRL_GA_GENS = 30
MAX_WORKERS = 4

PROJECT_DIR = Path(__file__).resolve().parent.parent
OUTPUT_DIR = PROJECT_DIR.parent / "result" / "seed45_30nodes_4auvs_20scenarios"
DATASET_DIR = OUTPUT_DIR / "dataset"
RUNS_DIR = OUTPUT_DIR / "runs"
PLOTS_DIR = OUTPUT_DIR / "plots"

METHODS = [
    ("ga", "GA", "#2ca02c"),
    ("mm_ga", "mmGA", "#1f77b4"),
    ("ndqn", "GA-NDQN", "#d62728"),
    ("qrdqn", "GA-QRDQN", "#9467bd"),
]


def _generate_one_scenario(sid: int) -> dict:
    scenario = generate_scenario(
        sid, SEED + sid, N_NODES, N_AUVS, GRID_SIZE, AUV_SPEED, CURRENT_MAX,
        comm_radius=COMM_RADIUS, verbose=False, space_size=SPACE_SIZE_M,
    )
    save_scenario(scenario, DATASET_DIR)
    return {key: scenario.metadata[key] for key in (
        "scenario_id", "seed", "n_nodes", "n_auvs", "grid_size_m",
        "auv_speed_ms", "current_max_ms", "comm_radius_m"
    )}


def _run_one_scenario(scenario_id: int) -> list:
    import torch
    torch.set_num_threads(1)

    from auv_ga import GAAlgorithm
    from auv_mm_ga import MemeticGA
    from auv_ga_ndqn import GANDQNAlgorithm
    from auv_qrdqn_ga import GA_QRDQNAlgorithm

    loader = ScenarioLoader(str(DATASET_DIR))
    scenario = loader.load(scenario_id)
    matrix = scenario.delay_matrix
    n_auvs = scenario.metadata["n_auvs"]
    scen_dir = RUNS_DIR / f"scenario_{scenario_id:04d}"
    scen_dir.mkdir(parents=True, exist_ok=True)
    rows = []

    # 1. GA
    t0 = time.perf_counter()
    ga = GAAlgorithm(matrix, n_auvs, pop_size=GA_POP, n_generations=GA_GENS,
                     lkh_runs=LKH_RUNS, seed=SEED, route_backend="lkh")
    ga_res = ga.run()
    ga_time = time.perf_counter() - t0
    ga_conv = [(pt["generation"], pt["makespan_s"]) for pt in ga_res.convergence]
    (scen_dir / "ga_conv.json").write_text(json.dumps(ga_conv), encoding="utf-8")
    rows.append({
        "scenario_id": scenario_id, "seed": SEED, "model": "ga",
        "makespan_s": float(ga_res.makespan_s), "elapsed_seconds": float(ga_time),
    })

    # 2. mmGA
    t0 = time.perf_counter()
    mm = MemeticGA(matrix, n_auvs, pop_size=GA_POP, n_generations=GA_GENS,
                   lkh_runs=LKH_RUNS, elite_lkh_runs=LKH_RUNS,
                   parent_selection="tournament", tournament_size=5, seed=SEED)
    mm_res = mm.run()
    mm_time = time.perf_counter() - t0
    mm_conv = [(pt["iteration"], pt["makespan_s"]) for pt in mm_res.history]
    (scen_dir / "mm_ga_conv.json").write_text(json.dumps(mm_conv), encoding="utf-8")
    rows.append({
        "scenario_id": scenario_id, "seed": SEED, "model": "mm_ga",
        "makespan_s": float(mm_res.makespan_s), "elapsed_seconds": float(mm_time),
    })

    # 3. GA-NDQN
    t0 = time.perf_counter()
    ndqn_dir = scen_dir / "ndqn"
    ndqn = GANDQNAlgorithm(matrix, n_auvs, output_dir=str(ndqn_dir),
                           ga_pop_size=DRL_GA_POP, ga_generations=DRL_GA_GENS,
                           lkh_runs=LKH_RUNS, seed=SEED, verbose=0,
                           device="cpu", tensorboard=False, route_backend="lkh")
    try:
        ndqn.train(total_timesteps=DRL_TIMESTEPS)
        ndqn.load_best_model()
        _, ndqn_makespan, _ = ndqn.get_best_strategy()
        ndqn_conv = [(pt["iteration"], pt["best_makespan_s"])
                     for pt in ndqn.metrics_cb.convergence
                     if pt["iteration"] == 0 or pt["phase"] == "episode_end"]
    finally:
        ndqn.close()
    ndqn_time = time.perf_counter() - t0
    (scen_dir / "ndqn_conv.json").write_text(json.dumps(ndqn_conv), encoding="utf-8")
    rows.append({
        "scenario_id": scenario_id, "seed": SEED, "model": "ndqn",
        "makespan_s": float(ndqn_makespan), "elapsed_seconds": float(ndqn_time),
    })

    # 4. GA-QRDQN
    t0 = time.perf_counter()
    qrdqn_dir = scen_dir / "qrdqn"
    qrdqn = GA_QRDQNAlgorithm(matrix, n_auvs, output_dir=str(qrdqn_dir),
                              ga_pop_size=DRL_GA_POP, ga_generations=DRL_GA_GENS,
                              lkh_runs=LKH_RUNS, seed=SEED, verbose=0,
                              device="cpu", tensorboard=False, route_backend="lkh")
    try:
        qrdqn.train(total_timesteps=DRL_TIMESTEPS)
        qrdqn.load_best_model()
        _, qrdqn_makespan, _ = qrdqn.get_best_strategy()
        qrdqn_conv = [(pt["iteration"], pt["best_makespan_s"])
                      for pt in qrdqn.metrics_cb.convergence
                      if pt["iteration"] == 0 or pt["phase"] == "episode_end"]
    finally:
        qrdqn.close()
    qrdqn_time = time.perf_counter() - t0
    (scen_dir / "qrdqn_conv.json").write_text(json.dumps(qrdqn_conv), encoding="utf-8")
    rows.append({
        "scenario_id": scenario_id, "seed": SEED, "model": "qrdqn",
        "makespan_s": float(qrdqn_makespan), "elapsed_seconds": float(qrdqn_time),
    })

    return rows


def plot_results(summary: list):
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)

    fig_all, axes = plt.subplots(2, 2, figsize=(12, 8.5), dpi=150)
    axes_flat = axes.ravel()

    for idx, (key, label, color) in enumerate(METHODS):
        curves = []
        x_ref = None
        for sid in range(N_SCENARIOS):
            conv = json.loads((RUNS_DIR / f"scenario_{sid:04d}" / f"{key}_conv.json").read_text(encoding="utf-8"))
            xs = np.array([p[0] for p in conv], dtype=float)
            ys = np.array([p[1] for p in conv], dtype=float)
            if x_ref is None:
                x_ref = xs
            if len(xs) != len(x_ref):
                ys = np.interp(x_ref, xs, ys)
            curves.append(ys)
        arr = np.vstack(curves)
        mean_y = arr.mean(axis=0)
        std_y = arr.std(axis=0)

        xlabel = "Generation / Iteration" if key in ("ga", "mm_ga") else "Timesteps"

        fig, ax = plt.subplots(figsize=(7.5, 4.5), dpi=150)
        ax.plot(x_ref, mean_y, color=color, linewidth=2.2, label=f"{label} (Mean over {N_SCENARIOS} scenarios)")
        ax.fill_between(x_ref, mean_y - std_y, mean_y + std_y, color=color, alpha=0.18, label="±1 Std")
        ax.set_title(f"Convergence Curve — {label} ({N_NODES} nodes, {N_AUVS} AUVs, seed={SEED}, {N_SCENARIOS} scenarios)",
                     fontsize=11, fontweight="bold")
        ax.set_xlabel(xlabel)
        ax.set_ylabel("Best Makespan (s)")
        ax.grid(True, linestyle="--", alpha=0.4)
        ax.legend()
        fig.tight_layout()
        fig.savefig(PLOTS_DIR / f"convergence_{key}.png")
        plt.close(fig)

        ax2 = axes_flat[idx]
        ax2.plot(x_ref, mean_y, color=color, linewidth=2.0, label="Mean")
        ax2.fill_between(x_ref, mean_y - std_y, mean_y + std_y, color=color, alpha=0.18, label="±1 Std")
        ax2.set_title(f"{label} (Final: {mean_y[-1]:.1f} ± {std_y[-1]:.1f} s)", fontsize=10.5, fontweight="bold")
        ax2.set_xlabel(xlabel)
        ax2.set_ylabel("Best Makespan (s)")
        ax2.grid(True, linestyle="--", alpha=0.4)
        ax2.legend(fontsize=8.5)

    fig_all.suptitle(f"Convergence Curves by Method ({N_NODES} nodes, {N_AUVS} AUVs, seed={SEED}, {N_SCENARIOS} scenarios)",
                     fontsize=12.5, fontweight="bold")
    fig_all.tight_layout(rect=[0, 0, 1, 0.96])
    fig_all.savefig(PLOTS_DIR / "convergence_all.png")
    plt.close(fig_all)

    labels = [label for _, label, _ in METHODS]
    colors = [color for _, _, color in METHODS]
    summary_map = {row["model"]: row for row in summary}
    makespan_means = [summary_map[k]["mean_makespan_s"] for k, _, _ in METHODS]
    makespan_stds = [summary_map[k]["std_makespan_s"] for k, _, _ in METHODS]
    time_means = [summary_map[k]["mean_elapsed_seconds"] for k, _, _ in METHODS]
    time_stds = [summary_map[k]["std_elapsed_seconds"] for k, _, _ in METHODS]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.8), dpi=150)
    x = np.arange(len(labels))

    bars1 = ax1.bar(x, makespan_means, yerr=makespan_stds, capsize=5, color=colors, alpha=0.88, edgecolor="#1e293b")
    ax1.set_title("Mean Makespan Comparison (±1 Std)", fontsize=11, fontweight="bold")
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels)
    ax1.set_ylabel("Makespan (s)")
    ax1.grid(axis="y", linestyle="--", alpha=0.4)
    for bar, mean_v, std_v in zip(bars1, makespan_means, makespan_stds):
        ax1.text(bar.get_x() + bar.get_width() / 2, mean_v + std_v + 25,
                 f"{mean_v:.1f}s", ha="center", va="bottom", fontsize=9, fontweight="bold")

    bars2 = ax2.bar(x, time_means, yerr=time_stds, capsize=5, color=colors, alpha=0.88, edgecolor="#1e293b")
    ax2.set_title("Mean Runtime per Scenario (±1 Std)", fontsize=11, fontweight="bold")
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels)
    ax2.set_ylabel("Runtime (s)")
    ax2.grid(axis="y", linestyle="--", alpha=0.4)
    for bar, mean_v, std_v in zip(bars2, time_means, time_stds):
        ax2.text(bar.get_x() + bar.get_width() / 2, mean_v + std_v + max(time_means) * 0.02,
                 f"{mean_v:.1f}s", ha="center", va="bottom", fontsize=9, fontweight="bold")

    fig.suptitle(f"Algorithm Comparison ({N_NODES} nodes, {N_AUVS} AUVs, seed={SEED}, {N_SCENARIOS} scenarios)",
                 fontsize=12.5, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(PLOTS_DIR / "comparison_bar.png")
    plt.close(fig)


def main():
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    DATASET_DIR.mkdir(parents=True, exist_ok=True)
    RUNS_DIR.mkdir(parents=True, exist_ok=True)

    started = time.perf_counter()
    if not (DATASET_DIR / "index.json").exists():
        print(f"Generating {N_SCENARIOS} scenarios ({N_NODES} nodes, {N_AUVS} AUVs, base_seed={SEED}) in parallel...", flush=True)
        records = []
        with ProcessPoolExecutor(max_workers=MAX_WORKERS) as pool:
            futures = {pool.submit(_generate_one_scenario, sid): sid for sid in range(N_SCENARIOS)}
            done_gen = 0
            for fut in as_completed(futures):
                records.append(fut.result())
                done_gen += 1
                print(f"  Generated [{done_gen:2d}/{N_SCENARIOS}]", flush=True)
        records.sort(key=lambda r: r["scenario_id"])
        index = {"schema_version": 2, "objective": "makespan", "n_scenarios": len(records),
                 "records": records, "summary": {"n_nodes_values": [N_NODES], "n_auvs_values": [N_AUVS]}}
        (DATASET_DIR / "index.json").write_text(json.dumps(index, indent=2), encoding="utf-8")

    print(f"Dataset ready ({time.perf_counter() - started:.1f}s). Running 4 methods in parallel...", flush=True)

    all_rows = []
    with ProcessPoolExecutor(max_workers=MAX_WORKERS) as pool:
        futures = {pool.submit(_run_one_scenario, sid): sid for sid in range(N_SCENARIOS)}
        done_count = 0
        for fut in as_completed(futures):
            sid = futures[fut]
            rows = fut.result()
            all_rows.extend(rows)
            done_count += 1
            summary_str = " | ".join(f"{r['model']}={r['makespan_s']:.1f}s({r['elapsed_seconds']:.1f}s)" for r in rows)
            print(f"[{done_count:2d}/{N_SCENARIOS}] scenario {sid:02d}: {summary_str}", flush=True)

    all_rows.sort(key=lambda r: (r["scenario_id"], r["model"]))
    with (OUTPUT_DIR / "results.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["scenario_id", "seed", "model", "makespan_s", "elapsed_seconds"])
        writer.writeheader()
        writer.writerows(all_rows)

    summary = []
    for key, label, _ in METHODS:
        sub = [r for r in all_rows if r["model"] == key]
        ms = [r["makespan_s"] for r in sub]
        ts = [r["elapsed_seconds"] for r in sub]
        summary.append({
            "model": key,
            "label": label,
            "n_scenarios": len(sub),
            "mean_makespan_s": float(np.mean(ms)),
            "std_makespan_s": float(np.std(ms)),
            "min_makespan_s": float(np.min(ms)),
            "max_makespan_s": float(np.max(ms)),
            "mean_elapsed_seconds": float(np.mean(ts)),
            "std_elapsed_seconds": float(np.std(ts)),
        })

    with (OUTPUT_DIR / "summary.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(summary[0].keys()))
        writer.writeheader()
        writer.writerows(summary)
    (OUTPUT_DIR / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    plot_results(summary)
    print(f"\nDone in {time.perf_counter() - started:.1f}s! Summary:")
    for row in summary:
        print(f"  {row['label']:10s}: makespan = {row['mean_makespan_s']:.2f} ± {row['std_makespan_s']:.2f} s | "
              f"runtime = {row['mean_elapsed_seconds']:.2f} ± {row['std_elapsed_seconds']:.2f} s")


if __name__ == "__main__":
    main()
