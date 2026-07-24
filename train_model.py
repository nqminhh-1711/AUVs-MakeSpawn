"""
train_model.py — Train all 5 algorithms on massive dataset with all scenarios
================================================================================
Trains all models (A2C, PPO, DQN, NDQN, QRDQN) on all scenarios in:
    dataset_massive/different_auv/
    dataset_massive/different_sensors/
    dataset_massive/[other dataset types]/

Workflow:
    1. Discover available dataset types in dataset_massive/
    2. For each dataset type (or specific one if specified):
        3. Discover all configurations within that dataset type
        4. For each configuration:
            - Load all scenarios from that configuration
            - For each scenario:
              - Train all selected models
              - Evaluate on that scenario
              - Save results
        5. Aggregate results to CSV with configuration context
        6. Save results in result/{dataset_type}/ folder

Usage:
    # Train all models on all scenarios in different_auv
    python train_model.py --timesteps 10000 --dataset ../dataset_massive/different_auv

    # Train all models on all scenarios in different_sensors
    python train_model.py --timesteps 10000 --dataset ../dataset_massive/different_sensors

    # Quick test with reduced steps
    python train_model.py --timesteps 1000 --dataset ../dataset_massive/different_auv --verbose 1

    # Train specific models only
    python train_model.py --timesteps 10000 --dataset ../dataset_massive/different_auv --models qrdqn,ppo

    # Auto-discover and train on ALL dataset types
    python train_model.py --timesteps 10000 --dataset ../dataset_massive --dataset-type all

Output:
    result/{dataset_type}/massive_training_results_{timestamp}.csv
    result/{dataset_type}/massive_training_config_{timestamp}.json
"""

import os
import sys
import json
import csv
import argparse
import numpy as np
import traceback
import time
import warnings
from datetime import datetime
from typing import Dict, List, Tuple, Optional

warnings.filterwarnings("ignore")

# Import all models
from auv_a2c import A2CAlgorithm
from auv_ppo import PPOAlgorithm
from auv_dqn_ga import GA_DQNAlgorithm
from auv_ga_ndqn import GANDQNAlgorithm
from auv_qrdqn_ga import GA_QRDQNAlgorithm

# Import dataset loader
from generate_massive_dataset import ScenarioLoader, ENERGY_DEFAULTS


def discover_dataset_types(base_path: str) -> Dict[str, str]:
    """
    Discover all dataset types (folders) in dataset_massive/.

    Returns: {dataset_type: full_path}
    Example: {"different_auv": "path/to/different_auv", "different_sensors": "path/to/different_sensors"}
    """
    dataset_types = {}

    if not os.path.isdir(base_path):
        print(f"  [ERROR] Base path not found: {base_path}")
        return dataset_types

    try:
        for item in os.listdir(base_path):
            item_path = os.path.join(base_path, item)

            # Check if it's a directory and contains index.json files
            if os.path.isdir(item_path):
                # Check for subdirectories with index.json (e.g., n12, n14, different_auv, etc.)
                has_configs = False
                for subitem in os.listdir(item_path):
                    subitem_path = os.path.join(item_path, subitem)
                    if os.path.isdir(subitem_path) and os.path.exists(os.path.join(subitem_path, "index.json")):
                        has_configs = True
                        break

                if has_configs:
                    dataset_types[item] = item_path
    except Exception as e:
        print(f"  [ERROR] Failed to discover dataset types: {e}")

    return dataset_types


def discover_dataset_configs(base_path: str) -> Dict[str, Dict]:
    """
    Discover all dataset configurations in massive dataset dynamically.
    Reads metadata from index.json files in any subfolder.

    Supports:
    - different_auv: n12, n14, n16, n18, n20
    - different_sensors: n40, n60, n80, n100, etc.
    - Any other dataset type with similar structure

    Returns: {config_name: {metadata_dict}}
    """
    configs = {}

    if not os.path.isdir(base_path):
        print(f"  [ERROR] Config path not found: {base_path}")
        return configs

    try:
        # Dynamically discover all configuration folders (contains index.json)
        for item in os.listdir(base_path):
            config_path = os.path.join(base_path, item)
            index_file = os.path.join(config_path, "index.json")

            # Check if it's a directory with index.json
            if os.path.isdir(config_path) and os.path.exists(index_file):
                try:
                    with open(index_file, 'r') as f:
                        index_data = json.load(f)

                    # Extract metadata from first record
                    if index_data.get("records"):
                        first_record = index_data["records"][0]
                        configs[item] = {
                            "path": config_path,
                            "n_scenarios": index_data.get("n_scenarios", 10),
                            "n_nodes": first_record.get("n_nodes", 60),
                            "n_auvs": first_record.get("n_auvs", None),  # May not exist in all datasets
                            "n_sensors": first_record.get("n_sensors", None),  # For different_sensors
                            "grid_size_m": first_record.get("grid_size_m", 200.0),
                            "auv_speed_ms": first_record.get("auv_speed_ms", 2.5),
                            "current_max_ms": first_record.get("current_max_ms", 0.6),
                            "comm_radius_m": first_record.get("comm_radius_m", 100.0),
                        }
                except Exception as e:
                    print(f"  [WARN] Failed to read config {item}: {e}")
    except Exception as e:
        print(f"  [ERROR] Failed to discover configs: {e}")

    return configs


def load_scenario(config_path: str, scenario_id: int) -> Tuple[Optional[np.ndarray], Optional[dict]]:
    """Load a single scenario from dataset."""
    try:
        loader = ScenarioLoader(config_path)
        scenario = loader.load(scenario_id)
        return scenario.delay_matrix, scenario.metadata
    except Exception as e:
        print(f"    [ERROR] Failed to load scenario {scenario_id}: {e}")
        return None, None


def extract_energy_kwargs(metadata: dict) -> dict:
    """Extract energy parameters from dataset metadata."""
    em = metadata.get("energy_model", {})
    return {
        "lambda_energy": 0.5,
        "auv_speed": metadata.get("auv_speed_ms", 2.5),
        "alpha": em.get("alpha", ENERGY_DEFAULTS.get("alpha", 0.5)),
        "beta": em.get("beta", ENERGY_DEFAULTS.get("beta", 20.0)),
        "p_hover": em.get("p_hover_W", ENERGY_DEFAULTS.get("p_hover_W", 10.0)),
        "p_comm": em.get("p_comm_W", ENERGY_DEFAULTS.get("p_comm_W", 5.0)),
        "t_collect": em.get("t_collect_s", ENERGY_DEFAULTS.get("t_collect_s", 30.0)),
        "data_sizes": np.array(em.get("data_sizes_bits",
                         [10_000] * metadata.get("n_nodes", 60)), dtype=np.float64),
        "bandwidth": em.get("bandwidth_bps", ENERGY_DEFAULTS.get("bandwidth_bps", 1000.0)),
    }


def train_model(algo_name: str,
                delay_matrix: np.ndarray,
                n_auvs: int,
                output_dir: str,
                total_steps: int,
                energy_kwargs: dict,
                seed: int = 42,
                verbose: int = 0) -> Optional[Dict]:
    """Train a single model and return results."""

    try:
        if algo_name.lower() == "a2c":
            agent = A2CAlgorithm(
                delay_matrix=delay_matrix,
                n_auvs=n_auvs,
                output_dir=os.path.join(output_dir, "a2c"),
                checkpoint_freq=min(total_steps + 1, 10_000),
                eval_freq=min(delay_matrix.shape[0] * 50, 5_000),
                n_eval_episodes=3,
                lkh_runs=2,
                seed=seed,
                verbose=verbose,
                energy_kwargs=energy_kwargs,
                total_steps=total_steps,
                learning_rate=5e-4,
                gamma=0.99,
                gae_lambda=0.95,
                n_steps=128,
            )
            _, best_delay, best_energy, best_cost = agent.get_best_strategy(n_eval_episodes=10)

        elif algo_name.lower() == "ppo":
            agent = PPOAlgorithm(
                delay_matrix=delay_matrix,
                n_auvs=n_auvs,
                output_dir=os.path.join(output_dir, "ppo"),
                checkpoint_freq=min(total_steps + 1, 10_000),
                eval_freq=min(delay_matrix.shape[0] * 50, 5_000),
                n_eval_episodes=3,
                lkh_runs=2,
                seed=seed,
                verbose=verbose,
                energy_kwargs=energy_kwargs,
                total_steps=total_steps,
                learning_rate=2e-4,
                batch_size=32,
                n_steps=1024,
                n_epochs=10,
            )
            _, best_delay, best_energy, best_cost = agent.get_best_strategy(n_eval_episodes=10)

        elif algo_name.lower() == "dqn":
            agent = GA_DQNAlgorithm(
                delay_matrix=delay_matrix,
                n_auvs=n_auvs,
                output_dir=os.path.join(output_dir, "dqn_ga"),
                use_hpo=False,
                checkpoint_freq=min(total_steps + 1, 10_000),
                eval_freq=min(delay_matrix.shape[0] * 50, 5_000),
                n_eval_episodes=3,
                ga_pop_size=15,
                ga_generations=25,
                lkh_runs=2,
                seed=seed,
                verbose=verbose,
                energy_kwargs=energy_kwargs,
                total_steps=total_steps,
            )
            _, best_delay, best_energy, best_cost = agent.get_best_strategy(n_eval_episodes=10)

        elif algo_name.lower() == "ndqn":
            agent = GANDQNAlgorithm(
                delay_matrix=delay_matrix,
                n_auvs=n_auvs,
                output_dir=os.path.join(output_dir, "ga_ndqn"),
                use_hpo=False,
                checkpoint_freq=min(total_steps + 1, 10_000),
                eval_freq=min(delay_matrix.shape[0] * 50, 5_000),
                n_eval_episodes=3,
                ga_pop_size=15,
                ga_generations=25,
                lkh_runs=2,
                seed=seed,
                verbose=verbose,
                energy_kwargs=energy_kwargs,
            )
            agent.train(total_timesteps=total_steps)
            agent.load_best_model()
            _, best_delay, best_energy, best_cost = agent.get_best_strategy(n_eval_episodes=10)

        elif algo_name.lower() == "qrdqn":
            agent = GA_QRDQNAlgorithm(
                delay_matrix=delay_matrix,
                n_auvs=n_auvs,
                output_dir=os.path.join(output_dir, "qrdqn_ga"),
                use_hpo=True,
                n_hpo_trials=10,
                hpo_timesteps=delay_matrix.shape[0] * 80,
                checkpoint_freq=min(total_steps + 1, 10_000),
                eval_freq=min(delay_matrix.shape[0] * 50, 5_000),
                n_eval_episodes=3,
                ga_pop_size=20,
                ga_generations=40,
                lkh_runs=2,
                seed=seed,
                verbose=verbose,
                energy_kwargs=energy_kwargs,
            )
            agent.train(total_timesteps=total_steps)
            agent.load_best_model()
            _, best_delay, best_energy, best_cost = agent.get_best_strategy(n_eval_episodes=10)

        else:
            print(f"    [ERROR] Unknown algorithm: {algo_name}")
            return None

        return {
            "model": algo_name.upper(),
            "delay": float(best_delay),
            "energy": float(best_energy),
            "cost": float(best_cost),
            "status": "success",
        }

    except Exception as e:
        print(f"    [ERROR] {algo_name.upper()} training failed: {e}")
        if verbose >= 2:
            traceback.print_exc()
        return {
            "model": algo_name.upper(),
            "delay": float('inf'),
            "energy": float('inf'),
            "cost": float('inf'),
            "status": f"failed: {str(e)[:50]}",
        }


def train_on_all_scenarios(base_dataset_path: str,
                          output_dir: str,
                          total_steps: int,
                          models_to_train: set,
                          dataset_type: str = None,
                          seed: int = 42,
                          verbose: int = 1) -> List[Dict]:
    """
    Train models on all scenarios in all configurations.

    Args:
        base_dataset_path: Path to the specific dataset type folder (e.g., different_auv)
        output_dir: Base output directory
        total_steps: Training timesteps
        models_to_train: Set of model names to train
        dataset_type: Name of dataset type for organizing output (e.g., "different_auv")
        seed: Random seed
        verbose: Verbosity level

    Returns: List of result dictionaries
    """
    all_results = []

    # Create dataset-specific output directory
    if dataset_type:
        dataset_output_dir = os.path.join(output_dir, dataset_type)
    else:
        # Extract dataset type from path
        dataset_type = os.path.basename(os.path.normpath(base_dataset_path))
        dataset_output_dir = os.path.join(output_dir, dataset_type)

    os.makedirs(dataset_output_dir, exist_ok=True)

    # Discover all configurations
    configs = discover_dataset_configs(base_dataset_path)

    if not configs:
        print(f"  [ERROR] No valid configurations found in {base_dataset_path}")
        return []

    print(f"\n  Found {len(configs)} configurations: {', '.join(sorted(configs.keys()))}")

    # Iterate through each configuration
    for config_name in sorted(configs.keys()):
        config_info = configs[config_name]
        config_path = config_info["path"]

        print(f"\n{'─'*80}")
        print(f"  Configuration: {config_name}")
        print(f"  Parameters: n_nodes={config_info['n_nodes']}, n_auvs={config_info['n_auvs']}, "
              f"grid={config_info['grid_size_m']}m, speed={config_info['auv_speed_ms']}m/s")
        print(f"  Scenarios: {config_info['n_scenarios']}")
        print(f"{'─'*80}")

        # Iterate through all scenarios in this configuration
        for scenario_id in range(config_info['n_scenarios']):
            print(f"\n  Scenario {scenario_id}/{config_info['n_scenarios'] - 1}:")

            # Load scenario
            delay_matrix, metadata = load_scenario(config_path, scenario_id)
            if delay_matrix is None:
                print(f"    [SKIP] Could not load scenario")
                continue

            n_nodes = delay_matrix.shape[0]
            n_auvs = metadata.get("n_auvs", config_info.get('n_auvs'))
            n_sensors = metadata.get("n_sensors", config_info.get('n_sensors'))
            energy_kwargs = extract_energy_kwargs(metadata)

            # Display appropriate info based on dataset type
            if n_auvs:
                print(f"    Nodes: {n_nodes}, AUVs: {n_auvs}, Delay matrix: {delay_matrix.shape}")
            elif n_sensors:
                print(f"    Nodes: {n_nodes}, Sensors: {n_sensors}, Delay matrix: {delay_matrix.shape}")
            else:
                print(f"    Nodes: {n_nodes}, Delay matrix: {delay_matrix.shape}")

            # Create scenario output directory
            scenario_output_dir = os.path.join(
                dataset_output_dir, "massive_training", config_name, f"scenario_{scenario_id:04d}")
            os.makedirs(scenario_output_dir, exist_ok=True)

            # Train each model
            for model_name in sorted(models_to_train):
                print(f"    Training {model_name.upper()}...", end=" ", flush=True)

                start_time = time.time()
                result = train_model(
                    model_name,
                    delay_matrix,
                    n_auvs,
                    scenario_output_dir,
                    total_steps,
                    energy_kwargs,
                    seed=seed + scenario_id,
                    verbose=verbose
                )
                elapsed = time.time() - start_time

                if result:
                    print(f"✓ ({elapsed:.1f}s)")
                    result["config"] = config_name
                    result["scenario_id"] = scenario_id
                    result["n_nodes"] = n_nodes
                    if n_auvs:
                        result["n_auvs"] = n_auvs
                    if n_sensors:
                        result["n_sensors"] = n_sensors
                    result["grid_size_m"] = config_info['grid_size_m']
                    result["auv_speed_ms"] = config_info['auv_speed_ms']
                    result["current_max_ms"] = config_info['current_max_ms']
                    result["elapsed_seconds"] = elapsed
                    result["dataset_type"] = dataset_type
                    all_results.append(result)
                else:
                    print(f"✗ (failed)")

    return all_results, dataset_output_dir, dataset_type


def save_results_to_csv(results: List[Dict], output_path: str) -> None:
    """Save results to CSV file. Handles flexible columns for different dataset types."""
    if not results:
        print(f"  [WARN] No results to save")
        return

    os.makedirs(os.path.dirname(output_path), exist_ok=True)

    # Determine columns dynamically based on results
    # Start with base columns
    base_columns = ["config", "scenario_id", "n_nodes", "grid_size_m", "auv_speed_ms", "current_max_ms"]
    result_columns = ["model", "delay", "energy", "cost", "status", "elapsed_seconds", "dataset_type"]

    # Check if we have n_auvs or n_sensors or both
    has_n_auvs = any("n_auvs" in r for r in results)
    has_n_sensors = any("n_sensors" in r for r in results)

    # Build fieldnames dynamically
    fieldnames = base_columns.copy()
    if has_n_auvs:
        fieldnames.append("n_auvs")
    if has_n_sensors:
        fieldnames.append("n_sensors")
    fieldnames.extend(result_columns)

    with open(output_path, 'w', newline='') as csvfile:
        writer = csv.DictWriter(csvfile, fieldnames=fieldnames, restval="")
        writer.writeheader()

        # Sort by config, scenario, then model
        sorted_results = sorted(results, key=lambda x: (x.get("config", ""), x.get("scenario_id", 0), x.get("model", "")))

        for result in sorted_results:
            row = {field: result.get(field, "") for field in fieldnames}
            writer.writerow(row)

    print(f"  ✓ Results saved to: {output_path}")


def save_config_to_json(configs: Dict, output_path: str, args: argparse.Namespace) -> None:
    """Save experiment configuration to JSON."""
    os.makedirs(os.path.dirname(output_path), exist_ok=True)

    config_data = {
        "timestamp": datetime.now().isoformat(),
        "dataset_path": args.dataset,
        "timesteps": args.timesteps,
        "seed": args.seed,
        "models": sorted(list(args.models.split(","))),
        "verbose": args.verbose,
        "discovered_configs": {
            name: {
                "n_nodes": info["n_nodes"],
                "n_auvs": info["n_auvs"],
                "n_scenarios": info["n_scenarios"],
                "grid_size_m": info["grid_size_m"],
                "auv_speed_ms": info["auv_speed_ms"],
                "current_max_ms": info["current_max_ms"],
            }
            for name, info in configs.items()
        },
    }

    with open(output_path, 'w') as f:
        json.dump(config_data, f, indent=2)

    print(f"  ✓ Config saved to: {output_path}")


def print_summary(results: List[Dict]) -> None:
    """Print training summary."""
    if not results:
        print(f"  No results to summarize")
        return

    print(f"\n{'='*100}")
    print(f"  TRAINING SUMMARY")
    print(f"{'='*100}")

    # Group by configuration
    by_config = {}
    for result in results:
        config = result.get("config", "unknown")
        if config not in by_config:
            by_config[config] = []
        by_config[config].append(result)

    # Print per-config summary
    for config in sorted(by_config.keys()):
        config_results = by_config[config]
        print(f"\n  {config.upper()}:")
        print(f"  {'Model':<12} {'Scenarios':<12} {'Avg Delay':<15} {'Avg Energy':<15} {'Avg Cost':<15}")
        print(f"  {'-'*70}")

        # Group by model
        by_model = {}
        for result in config_results:
            model = result.get("model", "unknown")
            if model not in by_model:
                by_model[model] = []
            by_model[model].append(result)

        for model in sorted(by_model.keys()):
            model_results = by_model[model]
            delays = [r["delay"] for r in model_results if r["delay"] != float('inf')]
            energies = [r["energy"] for r in model_results if r["energy"] != float('inf')]
            costs = [r["cost"] for r in model_results if r["cost"] != float('inf')]

            avg_delay = np.mean(delays) if delays else float('inf')
            avg_energy = np.mean(energies) if energies else float('inf')
            avg_cost = np.mean(costs) if costs else float('inf')

            print(f"  {model:<12} {len(model_results):<12} {avg_delay:<15.2f} {avg_energy:<15.2f} {avg_cost:<15.4f}")

    print(f"{'='*100}\n")


def main():
    parser = argparse.ArgumentParser(
        description="Train all task allocation models on massive dataset types",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Train on different_auv dataset
  python train_model.py --timesteps 10000 --dataset ../dataset_massive/different_auv

  # Train on different_sensors dataset
  python train_model.py --timesteps 10000 --dataset ../dataset_massive/different_sensors

  # Train on ALL dataset types automatically
  python train_model.py --timesteps 10000 --dataset ../dataset_massive --dataset-type all

  # Quick test
  python train_model.py --timesteps 1000 --dataset ../dataset_massive/different_auv --verbose 1

  # Train specific models
  python train_model.py --timesteps 10000 --dataset ../dataset_massive/different_auv --models qrdqn,ppo
        """)

    parser.add_argument("--timesteps", type=int, required=True,
                        help="Total timesteps to train each model per scenario")
    parser.add_argument("--dataset", type=str, required=True,
                        help="Path to dataset (can be specific type like different_auv, or base like dataset_massive)")
    parser.add_argument("--dataset-type", type=str, default=None,
                        help="Dataset type to train on: 'all' to auto-discover all types, or specific name like 'different_auv'")
    parser.add_argument("--output", type=str, default="../result",
                        help="Output base directory for results (default: ../result)")
    parser.add_argument("--seed", type=int, default=42,
                        help="Random seed (default: 42)")
    parser.add_argument("--verbose", type=int, default=1,
                        help="Verbosity level: 0=quiet, 1=normal, 2=verbose (default: 1)")
    parser.add_argument("--models", type=str, default="all",
                        help="Models to train: a2c,ppo,dqn,ndqn,qrdqn (default: all)")

    args = parser.parse_args()

    # Validate dataset path
    if not os.path.isdir(args.dataset):
        print(f"  [ERROR] Dataset directory not found: {args.dataset}")
        return 1

    # Set up output directory
    output_dir = os.path.abspath(args.output)
    os.makedirs(output_dir, exist_ok=True)

    # Parse models to train
    all_models = {"a2c", "ppo", "dqn", "ndqn", "qrdqn"}
    if args.models.lower() == "all":
        models_to_train = all_models
    else:
        models_to_train = set(m.strip().lower() for m in args.models.split(","))
        invalid = models_to_train - all_models
        if invalid:
            print(f"  [ERROR] Unknown models: {invalid}")
            return 1

    # Determine which datasets to train on
    datasets_to_train = {}

    if args.dataset_type and args.dataset_type.lower() == "all":
        # Auto-discover all dataset types
        print(f"\n  Discovering dataset types in {args.dataset}...")
        discovered_types = discover_dataset_types(args.dataset)
        if not discovered_types:
            print(f"  [ERROR] No dataset types found in {args.dataset}")
            return 1
        datasets_to_train = discovered_types
        print(f"  Found {len(discovered_types)} dataset types: {', '.join(sorted(discovered_types.keys()))}")
    else:
        # Use specific dataset path
        dataset_type = args.dataset_type or os.path.basename(os.path.normpath(args.dataset))
        datasets_to_train[dataset_type] = args.dataset

    # Print header
    if args.verbose >= 1:
        print("\n" + "="*80)
        print("  MASSIVE DATASET TRAINING PIPELINE")
        print("="*80)
        print(f"\n  Configuration:")
        print(f"    Base Dataset Path: {args.dataset}")
        print(f"    Dataset Types to Train: {', '.join(sorted(datasets_to_train.keys()))}")
        print(f"    Timesteps per scenario: {args.timesteps:,}")
        print(f"    Models: {', '.join(sorted(models_to_train)).upper()}")
        print(f"    Output directory: {output_dir}")
        print(f"    Seed: {args.seed}")
        print(f"    Verbosity: {args.verbose}")

    try:
        all_combined_results = []

        # Train on each dataset type
        for dataset_type, dataset_path in sorted(datasets_to_train.items()):
            print(f"\n{'='*80}")
            print(f"  Training on Dataset Type: {dataset_type}")
            print(f"  Path: {dataset_path}")
            print(f"{'='*80}")

            try:
                # Train on all scenarios in all configurations
                train_results = train_on_all_scenarios(
                    dataset_path,
                    output_dir,
                    args.timesteps,
                    models_to_train,
                    dataset_type=dataset_type,
                    seed=args.seed,
                    verbose=args.verbose
                )

                # Unpack results (function returns tuple of 3 values)
                if train_results and len(train_results) == 3:
                    results, dataset_output_dir, _ = train_results
                else:
                    print(f"  [ERROR] Unexpected return format from training function")
                    continue
            except Exception as e:
                print(f"  [ERROR] Failed to train on {dataset_type}: {e}")
                if args.verbose >= 2:
                    traceback.print_exc()
                continue

            if results:
                # Print summary for this dataset type
                print_summary(results)

                # Save results for this dataset type
                timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                results_csv = os.path.join(dataset_output_dir, f"massive_training_results_{timestamp}.csv")
                config_json = os.path.join(dataset_output_dir, f"massive_training_config_{timestamp}.json")

                save_results_to_csv(results, results_csv)

                # Discover configs for JSON saving
                configs = discover_dataset_configs(dataset_path)
                save_config_to_json(configs, config_json, args)

                if args.verbose >= 1:
                    print(f"\n  ✓ {dataset_type.upper()} Training completed!")
                    print(f"  Results saved:")
                    print(f"    CSV: {results_csv}")
                    print(f"    Config: {config_json}")

                all_combined_results.extend(results)
            else:
                print(f"  [WARN] No results for {dataset_type}")

        if all_combined_results:
            print(f"\n{'='*80}")
            print(f"  ✓ All dataset types trained successfully!")
            print(f"  Total results: {len(all_combined_results)}")
            print(f"  Output directory: {output_dir}")
            print(f"{'='*80}")
            return 0
        else:
            print(f"\n  [ERROR] No results generated")
            return 1

    except Exception as e:
        print(f"\n  [ERROR] Training pipeline failed: {e}")
        if args.verbose >= 2:
            traceback.print_exc()
        return 1


if __name__ == "__main__":
    sys.exit(main())
