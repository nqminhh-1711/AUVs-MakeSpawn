"""Train NDQN/QRDQN on depot-aware datasets and report makespan in seconds."""
from project_paths import RESULT_DIR, DATASET_DIR
import argparse
import csv
import json
from pathlib import Path
import time

from auv_ga_ndqn import GANDQNAlgorithm
from auv_qrdqn_ga import GA_QRDQNAlgorithm
from dataset_makespan import ScenarioLoader

MODELS = {"ndqn": GANDQNAlgorithm, "qrdqn": GA_QRDQNAlgorithm}


def discover_datasets(base_path):
    base = Path(base_path)
    if not base.is_dir():
        raise FileNotFoundError(f"Dataset directory does not exist: {base}")
    indices = [base / "index.json"] if (base / "index.json").exists() else sorted(base.rglob("index.json"))
    if not indices:
        raise FileNotFoundError(f"No dataset index.json under {base}")
    return {str(p.parent.relative_to(base)) if p.parent != base else base.name: p.parent for p in indices}


def train_model(algo_name, delay_matrix, n_auvs, output_dir, total_steps,
                seed=42, verbose=1, use_hpo=False, n_hpo_trials=10,
                hpo_timesteps=2000, device="auto", **settings):
    if algo_name not in MODELS:
        raise ValueError(f"Unknown model {algo_name!r}; choose ndqn or qrdqn.")
    agent = MODELS[algo_name](
        delay_matrix, n_auvs, output_dir=str(Path(output_dir) / algo_name),
        use_hpo=use_hpo, n_hpo_trials=n_hpo_trials, hpo_timesteps=hpo_timesteps,
        checkpoint_freq=max(1, min(total_steps, 10000)),
        eval_freq=max(1, min(total_steps, (len(delay_matrix) - 1) * 50)),
        n_eval_episodes=1, seed=seed, verbose=verbose, device=device, **settings)
    try:
        agent.train(total_steps)
        agent.load_best_model()
        _, value, _ = agent.get_best_strategy()
        history = [dict(point, unit="timesteps", progress=point["iteration"] / total_steps)
                   for point in agent.metrics_cb.convergence]
        history.append({"iteration": history[-1]["iteration"], "unit": "timesteps",
                        "progress": 1.0, "phase": "final_evaluation",
                        "elapsed_seconds": time.perf_counter() - agent.started_at,
                        "makespan_s": agent.policy_makespan, "best_makespan_s": value})
        convergence_path = Path(output_dir) / algo_name / "convergence.csv"
        save_results_to_csv(history, convergence_path)
        audit_path = Path(output_dir) / algo_name / "routing_audit.json"
        if hasattr(agent.evaluator, "save_audit"):
            agent.evaluator.save_audit(audit_path)
        return {"model": algo_name, "makespan_s": value,
                "policy_makespan_s": agent.policy_makespan,
                "ga_makespan_s": agent.ga_delay,
                "improvement_pct": 100 * (agent.ga_delay - value) / agent.ga_delay if agent.ga_delay else 0.0,
                "solution_source": agent.incumbent.source, "status": "success",
                "route_backend": agent.route_backend,
                "routing_audit_file": str(audit_path) if audit_path.exists() else None,
                "convergence_file": str(convergence_path)}
    finally:
        agent.close()


def save_results_to_csv(results, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = list(dict.fromkeys(key for row in results for key in row))
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fields)
        writer.writeheader()
        writer.writerows(results)


def run_training(dataset, output, total_steps, models=("ndqn", "qrdqn"), seed=42,
                  hpo_models=(), n_hpo_trials=10, hpo_timesteps=2000,
                  device="auto", verbose=1, **settings):
    if total_steps < 1 or not models or set(models) - MODELS.keys():
        raise ValueError("Positive timesteps and valid models are required.")
    if set(hpo_models) - set(models):
        raise ValueError("HPO models must be among selected training models.")
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    results = []
    config = {"objective": "makespan", "depot_grid": [0, 0, 0], "service_time_s": 0,
              "dataset": str(dataset), "models": list(models), "total_steps": total_steps,
              "seed": seed, "hpo_models": list(hpo_models), "device": device,
              "settings": settings}
    (output / "run_config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    for name, folder in discover_datasets(dataset).items():
        loader = ScenarioLoader(folder)
        # IDs may have gaps in legacy datasets; never assume range(len(loader)).
        for record in loader._records:
            sid = int(record["scenario_id"])
            scenario = loader.load(sid)
            run_seed = seed + sid
            scenario_dir = output / name / f"scenario_{sid:04d}"
            for model in models:
                started = time.perf_counter()
                context = {"config": name, "scenario_id": sid,
                           "n_nodes": len(scenario.sensor_grids), "n_auvs": scenario.metadata["n_auvs"],
                           "seed": run_seed, "legacy_sensor_edges_reused": scenario.metadata.get("legacy_sensor_edges_reused", False)}
                try:
                    row = train_model(model, scenario.delay_matrix, scenario.metadata["n_auvs"],
                                      scenario_dir, total_steps, seed=run_seed, verbose=verbose,
                                      use_hpo=model in hpo_models, n_hpo_trials=n_hpo_trials,
                                      hpo_timesteps=hpo_timesteps, device=device, **settings)
                except Exception as exc:
                    row = {"model": model, "status": "failed", "error": str(exc)}
                row = {**context, **row, "elapsed_seconds": time.perf_counter() - started}
                results.append(row)
                if verbose:
                    print(f"{name}/scenario_{sid:04d} {model}: {row}")
                save_results_to_csv(results, output / "makespan_results.csv")
    if not results:
        raise ValueError("The selected dataset has no scenarios.")
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--timesteps", type=int, required=True)
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--dataset-type", default=None,
                        help="Optional child folder, or 'all' for recursive discovery")
    parser.add_argument("--output", default=str(RESULT_DIR / 'makespan'))
    parser.add_argument("--models", default="all", help="all, ndqn, qrdqn or ndqn,qrdqn")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--verbose", type=int, choices=[0, 1, 2], default=1)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--hpo", default="none", help="none, all, ndqn or qrdqn")
    parser.add_argument("--n-hpo-trials", type=int, default=10)
    parser.add_argument("--hpo-timesteps", type=int, default=2000)
    parser.add_argument("--ga-pop", type=int, default=20)
    parser.add_argument("--ga-gen", type=int, default=30)
    args = parser.parse_args()
    models = tuple(MODELS) if args.models.lower() == "all" else tuple(dict.fromkeys(m.strip().lower() for m in args.models.split(",")))
    hpo = models if args.hpo == "all" else (() if args.hpo == "none" else tuple(args.hpo.split(",")))
    dataset = Path(args.dataset)
    if args.dataset_type and args.dataset_type != "all":
        dataset = dataset / args.dataset_type
    try:
        results = run_training(dataset, args.output, args.timesteps, models, args.seed,
                                hpo, args.n_hpo_trials, args.hpo_timesteps,
                                args.device, args.verbose,
                                ga_pop_size=args.ga_pop, ga_generations=args.ga_gen)
        return int(any(row["status"] != "success" for row in results))
    except (ValueError, FileNotFoundError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    raise SystemExit(main())
