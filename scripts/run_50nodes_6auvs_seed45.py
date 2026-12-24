"""Run 1 seed (seed=45) across 12 scenarios (50 nodes, 6 AUVs) for GA, mmGA, GA-NDQN, GA-QRDQN.

Automatically uses CUDA GPU for GA-NDQN / GA-QRDQN when available (e.g., Kaggle),
and parallel CPU workers for A* dataset generation and GA/mmGA.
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
import torch

from dataset_makespan import ScenarioLoader, generate_scenario, save_scenario
from generate_dataset import SPACE_SIZE_M


SEED = 45
N_SCENARIOS = 12
N_NODES = 50
N_AUVS = 6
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
MAX_WORKERS = min(4, os.cpu_count() or 4)
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

PROJECT_DIR = Path(__file__).resolve().parent.parent
OUTPUT_DIR = Path(os.environ.get(
    "AUV_OUTPUT_DIR",
    str(PROJECT_DIR.parent / "result" / "seed45_50nodes_6auvs_12scenarios"),
))
DATASET_DIR = OUTPUT_DIR / "dataset"
RUNS_DIR = OUTPUT_DIR / "runs"
PLOTS_DIR = OUTPUT_DIR / "plots"

METHODS = [
    ("ga", "GA", "#2ca02c", "-"),
    ("mm_ga", "mmGA", "#1f77b4", "-"),
    ("ndqn", "GA-NDQN", "#d62728", "--"),
    ("qrdqn", "GA-QRDQN", "#9467bd", "-."),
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


def _run_ga_and_mmga(scenario_id: int) -> list:
    from auv_ga import GAAlgorithm
    from auv_mm_ga import MemeticGA

    loader = ScenarioLoader(str(DATASET_DIR))
    scenario = loader.load(scenario_id)
    matrix = scenario.delay_matrix
    n_auvs = scenario.metadata["n_auvs"]
    scen_dir = RUNS_DIR / f"scenario_{scenario_id:04d}"
    scen_dir.mkdir(parents=True, exist_ok=True)
    rows = []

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
    return rows


def _run_drl(scenario_id: int, device: str) -> list:
    if device == "cpu":
        torch.set_num_threads(1)

    from auv_ga_ndqn import GANDQNAlgorithm
    from auv_qrdqn_ga import GA_QRDQNAlgorithm

    loader = ScenarioLoader(str(DATASET_DIR))
    scenario = loader.load(scenario_id)
    matrix = scenario.delay_matrix
    n_auvs = scenario.metadata["n_auvs"]
    scen_dir = RUNS_DIR / f"scenario_{scenario_id:04d}"
    scen_dir.mkdir(parents=True, exist_ok=True)
    rows = []

    t0 = time.perf_counter()
    ndqn = GANDQNAlgorithm(matrix, n_auvs, output_dir=str(scen_dir / "ndqn"),
                           ga_pop_size=DRL_GA_POP, ga_generations=DRL_GA_GENS,
                           lkh_runs=LKH_RUNS, seed=SEED, verbose=0,
                           device=device, tensorboard=False, route_backend="lkh")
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

    t0 = time.perf_counter()
    qrdqn = GA_QRDQNAlgorithm(matrix, n_auvs, output_dir=str(scen_dir / "qrdqn"),
                              ga_pop_size=DRL_GA_POP, ga_generations=DRL_GA_GENS,
                              lkh_runs=LKH_RUNS, seed=SEED, verbose=0,
                              device=device, tensorboard=False, route_backend="lkh")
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

    # 1. Combined single-axes convergence chart (0-100% normalized progress)
    fig_c, ax_c = plt.subplots(figsize=(9.5, 4.6), dpi=160)
    x_grid = np.linspace(0.0, 100.0, 151)

    for key, label, color, ls in METHODS:
        curves = []
        for sid in range(N_SCENARIOS):
            conv = json.loads((RUNS_DIR / f"scenario_{sid:04d}" / f"{key}_conv.json").read_text(encoding="utf-8"))
            xs = np.array([p[0] for p in conv], dtype=float)
            ys = np.array([p[1] for p in conv], dtype=float)
            x_pct = 100.0 * (xs - xs[0]) / max(1e-9, xs[-1] - xs[0])
            curves.append(np.interp(x_grid, x_pct, ys))
        arr = np.vstack(curves)
        mean_y, std_y = arr.mean(axis=0), arr.std(axis=0)
        tag = f"{label} (0–150 gen)" if key in ("ga", "mm_ga") else f"{label} (0–10k steps)"
        ax_c.plot(x_grid, mean_y, color=color, linestyle=ls, linewidth=2.2,
                  label=f"{tag}  [Final: {mean_y[-1]:.1f} ± {std_y[-1]:.1f} s]")
        ax_c.fill_between(x_grid, mean_y - std_y, mean_y + std_y, color=color, alpha=0.10)

    ax_c.set_title(f"Combined Convergence Curves — {N_NODES} Nodes, {N_AUVS} AUVs ({N_SCENARIOS} Scenarios, Seed {SEED})",
                   fontsize=11.5, fontweight="bold")
    ax_c.set_xlabel("Normalized Search Progress (%)  [GA/mmGA: 0–150 gen | DRL: 0–10,000 steps]", fontsize=9.5)
    ax_c.set_ylabel("Mean Best Makespan (s)", fontsize=10)
    ax_c.set_xlim(0, 100)
    ax_c.grid(True, linestyle="--", alpha=0.4)
    ax_c.legend(loc="upper right", fontsize=8.8, framealpha=0.92)
    fig_c.tight_layout()
    fig_c.savefig(PLOTS_DIR / "convergence_combined.png")
    plt.close(fig_c)

    # 2. Bar chart comparing Mean Makespan (+/- Std) and Mean Runtime
    labels = [label for _, label, _, _ in METHODS]
    colors = [color for _, _, color, _ in METHODS]
    summary_map = {row["model"]: row for row in summary}
    makespan_means = [summary_map[k]["mean_makespan_s"] for k, _, _, _ in METHODS]
    makespan_stds = [summary_map[k]["std_makespan_s"] for k, _, _, _ in METHODS]
    time_means = [summary_map[k]["mean_elapsed_seconds"] for k, _, _, _ in METHODS]
    time_stds = [summary_map[k]["std_elapsed_seconds"] for k, _, _, _ in METHODS]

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
    ax2.set_title(f"Mean Runtime per Scenario (±1 Std, DRL on {DEVICE})", fontsize=11, fontweight="bold")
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
    print(f"Config: {N_NODES} nodes, {N_AUVS} AUVs, {N_SCENARIOS} scenarios, seed={SEED}, device={DEVICE}, workers={MAX_WORKERS}", flush=True)

    if not (DATASET_DIR / "index.json").exists():
        print(f"Generating {N_SCENARIOS} scenarios in parallel...", flush=True)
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

    print(f"Dataset ready ({time.perf_counter() - started:.1f}s). Running GA & mmGA in parallel...", flush=True)
    all_rows = []
    with ProcessPoolExecutor(max_workers=MAX_WORKERS) as pool:
        futures = {pool.submit(_run_ga_and_mmga, sid): sid for sid in range(N_SCENARIOS)}
        done_ga = 0
        for fut in as_completed(futures):
            sid = futures[fut]
            rows = fut.result()
            all_rows.extend(rows)
            done_ga += 1
            s = " | ".join(f"{r['model']}={r['makespan_s']:.1f}s({r['elapsed_seconds']:.1f}s)" for r in rows)
            print(f"  [GA/mmGA {done_ga:2d}/{N_SCENARIOS}] scenario {sid:02d}: {s}", flush=True)

    print(f"Running GA-NDQN & GA-QRDQN on {DEVICE}...", flush=True)
    if DEVICE == "cuda":
        for sid in range(N_SCENARIOS):
            rows = _run_drl(sid, "cuda")
            all_rows.extend(rows)
            s = " | ".join(f"{r['model']}={r['makespan_s']:.1f}s({r['elapsed_seconds']:.1f}s)" for r in rows)
            print(f"  [DRL {sid + 1:2d}/{N_SCENARIOS}] scenario {sid:02d}: {s}", flush=True)
    else:
        with ProcessPoolExecutor(max_workers=MAX_WORKERS) as pool:
            futures = {pool.submit(_run_drl, sid, "cpu"): sid for sid in range(N_SCENARIOS)}
            done_drl = 0
            for fut in as_completed(futures):
                sid = futures[fut]
                rows = fut.result()
                all_rows.extend(rows)
                done_drl += 1
                s = " | ".join(f"{r['model']}={r['makespan_s']:.1f}s({r['elapsed_seconds']:.1f}s)" for r in rows)
                print(f"  [DRL {done_drl:2d}/{N_SCENARIOS}] scenario {sid:02d}: {s}", flush=True)

    all_rows.sort(key=lambda r: (r["scenario_id"], r["model"]))
    with (OUTPUT_DIR / "results.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["scenario_id", "seed", "model", "makespan_s", "elapsed_seconds"])
        writer.writeheader()
        writer.writerows(all_rows)

    summary = []
    for key, label, _, _ in METHODS:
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
