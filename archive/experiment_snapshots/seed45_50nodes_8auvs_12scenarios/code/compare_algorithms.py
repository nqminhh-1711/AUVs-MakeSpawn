"""Paired GA/NDQN/QRDQN experiments and convergence figures.

All methods receive the same matrix, optimizer seed and shared routing settings.
GA and DRL have different search budgets, recorded explicitly in each result.
"""
from dataclasses import asdict
import csv
import hashlib
import json
from numbers import Integral
from pathlib import Path
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from auv_ga import GAAlgorithm
from dataset_makespan import ScenarioLoader
from train_model import MODELS, discover_datasets, save_results_to_csv, train_model

ALGORITHMS = ("ga", *MODELS)
LABELS = {"ga": "GA", "ndqn": "GA-NDQN", "qrdqn": "GA-QRDQN"}
COLORS = {"ga": "#2ca02c", "ndqn": "#d62728", "qrdqn": "#9467bd"}


def optimizer_seeds(base_seed, scenario_id, seeds=None):
    values = list(dict.fromkeys(seeds)) if seeds is not None else [base_seed + scenario_id]
    if not values or any(isinstance(value, bool) or not isinstance(value, Integral)
                         or not 0 <= value < 2 ** 32 for value in values):
        raise ValueError("Optimizer seeds must be nonempty integers in [0, 2**32).")
    return [int(value) for value in values]


def run_ga_comparison(matrix, fleet, output_dir, seed, population, generations, route_passes,
                      route_backend="lkh"):
    started = time.perf_counter()
    solver = GAAlgorithm(matrix, fleet, pop_size=population, n_generations=generations,
                         seed=seed, route_backend=route_backend, lkh_runs=route_passes)
    constructor_time = time.perf_counter() - started
    solution = solver.run()
    folder = Path(output_dir) / "ga"
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "ga_solution.json").write_text(json.dumps({
        "objective": "makespan", "units": "seconds", "depot_index": 0,
        "seed": seed, "population": population, "generations": generations,
        "route_passes": route_passes, **asdict(solution)}, indent=2), encoding="utf-8")
    history = [{"iteration": point["generation"], "unit": "generations",
                "progress": point["generation"] / generations if generations else 1.0,
                "elapsed_seconds": constructor_time + point["elapsed_seconds"],
                "phase": "initialization" if point["generation"] == 0 else "generation",
                "makespan_s": point["makespan_s"], "best_makespan_s": point["makespan_s"]}
               for point in solution.convergence]
    path = folder / "convergence.csv"
    save_results_to_csv(history, path)
    audit_path = folder / "routing_audit.json"
    if hasattr(solver.evaluator, "save_audit"):
        solver.evaluator.save_audit(audit_path)
    return {"model": "ga", "status": "success", "makespan_s": solution.makespan_s,
            "route_backend": solver.route_backend,
            "routing_audit_file": str(audit_path) if audit_path.exists() else None,
            # A standalone GA has no neural policy or smaller GA initialization baseline.
            "policy_makespan_s": None, "ga_makespan_s": None,
            "initial_makespan_s": solution.history[0]["makespan_s"],
            "solution_source": "standalone_ga", "convergence_file": str(path)}


def run_comparison(dataset, output, total_steps, models=ALGORITHMS, seed=42, seeds=None,
                   device="auto", ga_pop_size=100, ga_generations=150,
                   drl_ga_pop_size=20, drl_ga_generations=30, route_passes=2,
                   verbose=1, route_backend="lkh", **drl_settings):
    if not models or set(models) - set(ALGORITHMS) or total_steps < 1:
        raise ValueError("Choose ga, ndqn and/or qrdqn and positive training timesteps.")
    if ga_pop_size < 5 or ga_generations < 0 or drl_ga_pop_size < 3 or drl_ga_generations < 0 or route_passes < 1:
        raise ValueError("Invalid GA population/generation or shared routing settings.")
    optimizer_seeds(seed, 0, seeds)
    if route_backend not in ("lkh", "shared"):
        raise ValueError("Explicit route backend must be lkh or shared.")
    if route_backend == "lkh":
        from lkh_routing import load_elkai
        load_elkai()  # Fail before starting experiments, never silently fall back.
    folder = Path(output)
    folder.mkdir(parents=True, exist_ok=True)
    results, schedule = [], []
    budgets = {"ga": {"population": ga_pop_size, "generations": ga_generations, "timesteps": 0},
               "ndqn": {"population": drl_ga_pop_size, "generations": drl_ga_generations, "timesteps": total_steps},
               "qrdqn": {"population": drl_ga_pop_size, "generations": drl_ga_generations, "timesteps": total_steps}}
    config = {"objective": "makespan", "models": list(models), "seed": seed,
              "seeds": list(seeds) if seeds is not None else None, "device": device,
              "route_backend": route_backend, "exact_cutoff": 7 if route_backend == "shared" else None,
              "route_passes": route_passes,
              "lkh_runs": route_passes if route_backend == "lkh" else None,
              "budgets": budgets, "hpo": False,
              "runtime_scope": "initialization + optimization + final evaluation + artifact saving; excludes A* and plots",
              "drl_settings": drl_settings}
    (folder / "run_config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    for name, dataset_folder in discover_datasets(dataset).items():
        loader = ScenarioLoader(dataset_folder)
        for record in loader._records:
            sid = int(record["scenario_id"])
            scenario = loader.load(sid)
            matrix_hash = hashlib.sha256(scenario.delay_matrix.tobytes()).hexdigest()
            selected_seeds = optimizer_seeds(seed, sid, seeds)
            schedule.append({"config": name, "scenario_id": sid,
                             "scenario_seed": scenario.metadata.get("seed"),
                             "optimizer_seeds": selected_seeds, "delay_matrix_sha256": matrix_hash})
            (folder / "seed_schedule.json").write_text(json.dumps(schedule, indent=2), encoding="utf-8")
            for run_seed in selected_seeds:
                scenario_dir = folder / name / f"scenario_{sid:04d}" / f"seed_{run_seed}"
                for model in models:
                    context = {"config": name, "scenario_id": sid,
                               "scenario_seed": scenario.metadata.get("seed"), "seed": run_seed,
                               "n_nodes": len(scenario.sensor_grids), "n_auvs": scenario.metadata["n_auvs"],
                               "delay_matrix_sha256": matrix_hash, "route_backend": route_backend,
                               "route_passes": route_passes,
                               "lkh_runs": route_passes if route_backend == "lkh" else None,
                               "exact_cutoff": 7 if route_backend == "shared" else None,
                               "ga_population": budgets[model]["population"],
                               "ga_generations": budgets[model]["generations"],
                               "training_timesteps": budgets[model]["timesteps"]}
                    started = time.perf_counter()
                    try:
                        if model == "ga":
                            row = run_ga_comparison(scenario.delay_matrix, scenario.metadata["n_auvs"],
                                                    scenario_dir, run_seed, ga_pop_size,
                                                    ga_generations, route_passes, route_backend)
                        else:
                            row = train_model(model, scenario.delay_matrix, scenario.metadata["n_auvs"],
                                              scenario_dir, total_steps, seed=run_seed,
                                              device=device, verbose=verbose, use_hpo=False,
                                              ga_pop_size=drl_ga_pop_size, ga_generations=drl_ga_generations,
                                              lkh_runs=route_passes, route_backend=route_backend, **drl_settings)
                    except Exception as exc:
                        row = {"model": model, "status": "failed", "error": str(exc)}
                    row = {**context, **row, "elapsed_seconds": time.perf_counter() - started}
                    results.append(row)
                    save_results_to_csv(results, folder / "makespan_results.csv")
                    if verbose:
                        print(f"{name}/scenario_{sid:04d}/seed_{run_seed} {model}: {row}")
    if not results:
        raise ValueError("No scenarios found for comparison.")
    return results


def step_values(points, grid, key="best_makespan_s"):
    """Right-continuous sample-and-hold; never invent improvements by interpolation."""
    x = np.array([point["progress"] for point in points], dtype=float)
    y = np.array([point[key] for point in points], dtype=float)
    if not len(x) or (np.diff(x) < -1e-12).any():
        raise ValueError("Convergence progress must be nonempty and chronological.")
    indices = np.clip(np.searchsorted(x, grid, side="right") - 1, 0, len(x) - 1)
    return y[indices]


def plot_comparison(results, output):
    """Aggregate common complete scenario/seed pairs only; failures remain in raw CSV."""
    folder = Path(output)
    folder.mkdir(parents=True, exist_ok=True)
    models = list(dict.fromkeys(row["model"] for row in results))
    key = lambda row: (row["config"], row["scenario_id"], row["seed"])
    successful = {model: {key(row): row for row in results
                          if row["model"] == model and row["status"] == "success"} for model in models}
    paired_keys = set.intersection(*(set(rows) for rows in successful.values())) if models else set()
    metadata = {"models": models, "n_paired_runs": len(paired_keys),
                "n_scenarios": len({pair[:2] for pair in paired_keys}),
                "aggregation": "mean +/- population std across common successful scenario/optimizer-seed pairs",
                "progress_axis": "fraction of each method's own budget; not equal computation",
                "convergence_layout": "all algorithms on one shared progress axis",
                "native_axes": {"ga": "generations", "ndqn": "timesteps", "qrdqn": "timesteps"}}
    (folder / "plot_metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    if not paired_keys:
        print("No common successful scenario/seed pairs; comparison plots skipped.")
        return []
    keys = sorted(paired_keys)
    traces, grouped = [], {}
    for model in models:
        for pair in keys:
            result = successful[model][pair]
            with Path(result["convergence_file"]).open(encoding="utf-8", newline="") as stream:
                points = [{**point, **{field: float(point[field]) for field in (
                    "iteration", "progress", "elapsed_seconds", "makespan_s", "best_makespan_s")}}
                          for point in csv.DictReader(stream)]
            grouped[model, pair] = points
            for point in points:
                traces.append({"model": model, "config": pair[0], "scenario_id": pair[1],
                               "seed": pair[2], **point})
    save_results_to_csv(traces, folder / "convergence_raw.csv")
    grid = np.linspace(0, 1, 101)
    summary = []
    progress_fig, progress_ax = plt.subplots(figsize=(9, 5))
    for model in models:
        values = []
        for pair in keys:
            points = grouped[model, pair]
            values.append(step_values(points, grid))
        data = np.array(values)
        means, deviations = data.mean(axis=0), data.std(axis=0)
        budget = max(successful[model][pair]["ga_generations" if model == "ga" else "training_timesteps"] for pair in keys)
        native_x = grid * budget
        progress_ax.step(grid * 100, means, where="post", label=LABELS[model],
                         color=COLORS[model])
        progress_ax.fill_between(grid * 100, np.maximum(0, means - deviations),
                                 means + deviations, step="post", color=COLORS[model], alpha=0.15)
        summary.extend({"model": model, "progress": float(progress), "native_iteration": float(x),
                        "mean_best_makespan_s": float(mean), "std_best_makespan_s": float(std),
                        "n_paired_runs": len(keys)}
                       for progress, x, mean, std in zip(grid, native_x, means, deviations))
    progress_ax.set_xlabel("Progress through each algorithm's own budget (%)")
    progress_ax.set_ylabel("Best-so-far makespan (s)")
    progress_ax.set_title(f"Convergence; {len(keys)} paired runs (mean +/- std)\n"
                          "Own-budget progress; not equal computational effort")
    progress_ax.legend()
    progress_ax.grid(alpha=0.3)
    progress_fig.tight_layout()
    # Keep both output names compatible with existing experiment entry points.
    progress_fig.savefig(folder / "convergence.png", dpi=160)
    progress_fig.savefig(folder / "convergence_progress.png", dpi=160)
    plt.close(progress_fig)
    save_results_to_csv(summary, folder / "convergence_summary.csv")
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    for ax, metric, label in ((axes[0], "makespan_s", "Best feasible makespan (s)"),
                               (axes[1], "elapsed_seconds", "Optimization runtime (s), excluding A*")):
        means = [np.mean([successful[model][pair][metric] for pair in keys]) for model in models]
        deviations = [np.std([successful[model][pair][metric] for pair in keys]) for model in models]
        ax.bar([LABELS[model] for model in models], means, yerr=deviations,
               capsize=4, color=[COLORS[model] for model in models])
        ax.set_ylabel(label)
        ax.grid(axis="y", alpha=0.3)
    fig.suptitle(f"{len(keys)} common scenario/seed pairs; method budgets recorded separately")
    fig.tight_layout()
    fig.savefig(folder / "comparison.png", dpi=160)
    plt.close(fig)
    return summary
