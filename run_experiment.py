"""
run_experiment.py — Train and evaluate all 5 algorithms on massive datasets
===========================================================================
Modified to support:
    - All 5 algorithms: A2C, PPO, DQN, NDQN, QRDQN
    - Massive datasets with different AUV configurations
    - Max total energy reward (instead of combined reward)

Datasets:
    dataset_massive/different_auv/n12, n14, n16, n18, n20
    Each dataset contains 10 scenarios with 60 nodes and varying AUVs

Reward Function:
    - Metric: max_energy (maximum AUV energy consumption in Joules)
    - No HPO for: A2C, PPO, DQN, NDQN
    - HPO enabled for: QRDQN (10 trials)

Usage:
    python run_experiment.py --experiment massive_all_algorithms
    python run_experiment.py --experiment massive_all_algorithms --n_repeats 3 --total_steps 5000

Output:
    result/train_on_different_auv_massive_results.csv
"""

import os
import sys
import csv
import json
import argparse
import warnings
import traceback
import hashlib
import time
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker

warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from generate_dataset import generate_scenario, ScenarioLoader, ENERGY_DEFAULTS
from auv_astar_edge_delay import UnderwaterEnvironment, Grid, build_edge_delay_matrix
from auv_ga_ndqn import GANDQNAlgorithm
from auv_qrdqn_ga import GA_QRDQNAlgorithm
from auv_dqn_ga import GA_DQNAlgorithm
from auv_ppo import PPOAlgorithm
from auv_a2c import A2CAlgorithm


# ══════════════════════════════════════════════════════════════
#  CẤU HÌNH CHUNG
# ══════════════════════════════════════════════════════════════

CFG = {
    # Standard config (for backward compatibility)
    "n_nodes"              : 20,
    "n_auvs"               : 4,
    "auv_speed"            : 1.0,
    "current_max"          : 0.8,
    "grid_size"            : 100.0,
    "comm_radius"          : 100.0,
    "lambda_energy"        : 0.5,
    "n_repeats"            : 30,
    "total_steps"          : 10_000,
    "ga_pop"               : 20,
    "ga_gen"               : 30,
    "lkh_runs"             : 2,
    "n_hpo_trials"         : 10,
    "seed_base"            : 0,
    "output_dir"           : "../result",

    # Massive dataset config (Updated from actual dataset_massive/different_auv)
    # Dataset structure: 5 configurations × 10 scenarios each
    # Each scenario: 60 nodes, grid_size=200m, auv_speed=2.5 m/s, current_max=0.6 m/s
    "dataset_dir"          : "../dataset_massive/different_auv",
    "massive_n_nodes"      : 60,           # All massive scenarios have 60 nodes
    "massive_grid_size"    : 200.0,        # All massive scenarios: 200m
    "massive_auv_speed"    : 2.5,          # All massive scenarios: 2.5 m/s
    "massive_current_max"  : 0.6,          # All massive scenarios: 0.6 m/s
    "massive_n_scenarios"  : 10,           # Each config has 10 scenarios
    "massive_total_steps"  : 10_000,       # Training steps for massive experiment
    "auv_configs"          : {
        # Config → (n_auvs, label, description)
        "n12": {"n_auvs": 20, "label": "20_AUVs", "desc": "Large fleet (20 AUVs, 60 nodes)"},
        "n14": {"n_auvs": 12, "label": "12_AUVs", "desc": "Medium fleet (12 AUVs, 60 nodes)"},
        "n16": {"n_auvs": 14, "label": "14_AUVs", "desc": "Large-medium (14 AUVs, 60 nodes)"},
        "n18": {"n_auvs": 16, "label": "16_AUVs", "desc": "Medium-large (16 AUVs, 60 nodes)"},
        "n20": {"n_auvs": 18, "label": "18_AUVs", "desc": "Large fleet (18 AUVs, 60 nodes)"},
    },
    "algorithms"           : ["a2c", "ppo", "dqn", "ndqn", "qrdqn"],
    "reward_metric"        : "max_energy",  # Metric: maximum AUV energy consumption (Joules)
}

COLORS = {
    "GA-NDQN"       : "#D62728",   # đỏ
    "GA-QRDQN"      : "#9467BD",   # tím
    "GA-DQN"        : "#1F77B4",   # xanh dương
    "rSOM"          : "#2CA02C",   # xanh lá
    "Ek-means"      : "#FF7F0E",   # cam
    "with_current"  : "#D62728",
    "without_current": "#1F77B4",
    "with_sparse"   : "#2CA02C",
    "without_sparse": "#FF7F0E",
}

MARKERS = {
    "GA-NDQN" : "^",
    "GA-QRDQN": "v",
    "GA-DQN"  : "o",
    "rSOM"    : "s",
    "Ek-means": "D",
}


# ══════════════════════════════════════════════════════════════
#  HÀM TIỆN ÍCH
# ══════════════════════════════════════════════════════════════

def _compute_combined_cost(col_delay: float,
                           alloc: dict,
                           results: dict,
                           delay_matrix: np.ndarray,
                           n_auvs: int,
                           energy_kwargs: dict,
                           lambda_energy: float) -> tuple[float, float]:
    """
    Tính energy_phi và combined_cost từ bên ngoài môi trường.
    Dùng cho inline GA-DQN và baseline algorithms.

    combined_cost = (1-λ)×(delay/delay_max) + λ×(energy/energy_max)

    Returns: (energy_phi, combined_cost)
    """
    p_move     = (energy_kwargs["alpha"] * energy_kwargs["auv_speed"] ** 3
                  + energy_kwargs["beta"])
    p_hover    = energy_kwargs["p_hover"]
    p_comm     = energy_kwargs["p_comm"]
    t_collect  = energy_kwargs["t_collect"]
    bandwidth  = energy_kwargs["bandwidth"]
    data_sizes = energy_kwargs["data_sizes"]
    n_nodes    = delay_matrix.shape[0]

    delay_max  = float(np.max(delay_matrix) * n_auvs + 1e-9)
    t_trav_wc  = float((n_nodes - 1) * np.max(delay_matrix))
    t_hov_wc   = float(n_nodes * t_collect)
    t_com_wc   = float(np.sum(data_sizes) / bandwidth)
    energy_max = (p_move * t_trav_wc + p_hover * t_hov_wc
                  + p_comm * t_com_wc + 1e-9)

    energy_phi = 0.0
    for auv_k, nodes_k in alloc.items():
        t_trav = results[auv_k]["path_delay"]
        t_hov  = len(nodes_k) * t_collect
        t_com  = float(np.sum(data_sizes[nodes_k])) / bandwidth
        E_k    = p_move * t_trav + p_hover * t_hov + p_comm * t_com
        if E_k > energy_phi:
            energy_phi = E_k

    combined_cost = ((1 - lambda_energy) * col_delay  / delay_max
                     +     lambda_energy  * energy_phi / energy_max)
    return energy_phi, combined_cost


def _energy_kwargs_from_meta(meta: dict, cfg: dict) -> dict:
    """
    Trích tham số mô hình năng lượng từ scenario metadata.
    Trả về dict sẵn sàng truyền vào UWSNTaskAllocationEnv(**energy_kwargs).
    """
    em = meta.get("energy_model", {})
    return {
        "lambda_energy": cfg.get("lambda_energy", 0.5),
        "auv_speed"    : meta.get("auv_speed_ms", 1.5),
        "alpha"        : em.get("alpha",           ENERGY_DEFAULTS["alpha"]),
        "beta"         : em.get("beta",            ENERGY_DEFAULTS["beta"]),
        "p_hover"      : em.get("p_hover_W",       ENERGY_DEFAULTS["p_hover_W"]),
        "p_comm"       : em.get("p_comm_W",        ENERGY_DEFAULTS["p_comm_W"]),
        "t_collect"    : em.get("t_collect_s",     ENERGY_DEFAULTS["t_collect_s"]),
        "data_sizes"   : np.array(em.get("data_sizes_bits",
                             [10_000] * meta.get("n_nodes", 1)), dtype=np.float64),
        "bandwidth"    : em.get("bandwidth_bps",   ENERGY_DEFAULTS["bandwidth_bps"]),
    }


def _make_env_and_grids(n_nodes: int,
                         n_auvs: int,
                         auv_speed: float,
                         current_max: float,
                         grid_size: float,
                         seed: int,
                         cfg: dict,
                         comm_radius: float = 100.0,
                         dataset_loader=None,
                         rep: int = 0):
    """
    Tạo môi trường + sensor_grids + delay_matrix + energy_kwargs cho 1 lần chạy.

    Returns:
        (env, sensor_grids, delay_matrix, energy_kwargs)
    """
    if dataset_loader is not None:
        matched = dataset_loader.filter(n_nodes=n_nodes, n_auvs=n_auvs)
        matched_cr = [r for r in matched
                      if abs(r.get("comm_radius_m", 100.0) - comm_radius) < 1.0]
        candidates = matched_cr if matched_cr else matched
        if candidates:
            record = candidates[rep % len(candidates)]
            sid    = record["scenario_id"]
            try:
                scenario = dataset_loader.load(sid)
                energy_kwargs = _energy_kwargs_from_meta(scenario.metadata, cfg)
                return (scenario.env, scenario.sensor_grids,
                        scenario.delay_matrix, energy_kwargs)
            except Exception as e:
                print(f"    [WARN] Không đọc được scenario {sid}: {e} — fallback.")
        else:
            print(f"    [WARN] Không có scenario nào khớp "
                  f"n_nodes={n_nodes}, n_auvs={n_auvs} — fallback.")

    # Fallback: sinh ngẫu nhiên
    scenario = generate_scenario(
        scenario_id = seed,
        seed        = seed,
        n_nodes     = n_nodes,
        n_auvs      = n_auvs,
        grid_size   = grid_size,
        auv_speed   = auv_speed,
        current_max = current_max,
        comm_radius = comm_radius,
        verbose     = False,
    )
    energy_kwargs = _energy_kwargs_from_meta(scenario.metadata, cfg)
    return (scenario.env, scenario.sensor_grids,
            scenario.delay_matrix, energy_kwargs)


def _run_ga_ndqn(delay_matrix: np.ndarray,
                 n_auvs: int,
                 output_dir: str,
                 total_steps: int,
                 cfg: dict,
                 seed: int,
                 energy_kwargs: dict = None,
                 verbose: int = 0,
                 use_hpo: bool = False,
                 ga_strategy: list = None,
                 ga_delay: float = None) -> tuple[float, list]:
    """Chạy GA-NDQN, trả về (combined_cost, episode_costs)."""
    # Compute GA once if not provided
    if ga_strategy is None or ga_delay is None:
        ga_strategy, ga_delay = _get_or_compute_ga(
            delay_matrix, n_auvs, cfg, seed, output_dir, verbose=verbose)

    agent = GANDQNAlgorithm(
        delay_matrix     = delay_matrix,
        n_auvs           = n_auvs,
        output_dir       = os.path.join(output_dir, f"run_{seed}"),
        use_hpo          = use_hpo,
        ga_strategy      = ga_strategy,
        ga_delay         = ga_delay,
        n_hpo_trials     = cfg["n_hpo_trials"],
        hpo_timesteps    = delay_matrix.shape[0] * 80,
        checkpoint_freq  = total_steps + 1,
        eval_freq        = delay_matrix.shape[0] * 50,
        n_eval_episodes  = 3,
        ga_pop_size      = cfg["ga_pop"],
        ga_generations   = cfg["ga_gen"],
        lkh_runs         = cfg["lkh_runs"],
        seed             = seed,
        verbose          = verbose,
        energy_kwargs    = energy_kwargs or {},
    )
    agent.train(total_timesteps=total_steps)
    agent.load_best_model()
    _, _, _, combined_cost = agent.get_best_strategy(n_eval_episodes=10)
    return combined_cost, agent.metrics_cb.episode_costs


def _run_ga_qrdqn(delay_matrix: np.ndarray,
                  n_auvs: int,
                  output_dir: str,
                  total_steps: int,
                  cfg: dict,
                  seed: int,
                  energy_kwargs: dict = None,
                  verbose: int = 0,
                  use_hpo: bool = True,
                  ga_strategy: list = None,
                  ga_delay: float = None) -> tuple[float, list]:
    """Chạy GA-QRDQN, trả về (combined_cost, episode_costs)."""
    # Compute GA once if not provided
    if ga_strategy is None or ga_delay is None:
        ga_strategy, ga_delay = _get_or_compute_ga(
            delay_matrix, n_auvs, cfg, seed, output_dir, verbose=verbose)

    agent = GA_QRDQNAlgorithm(
        delay_matrix     = delay_matrix,
        n_auvs           = n_auvs,
        output_dir       = os.path.join(output_dir, f"run_{seed}"),
        use_hpo          = use_hpo,
        ga_strategy      = ga_strategy,
        ga_delay         = ga_delay,
        n_hpo_trials     = cfg["n_hpo_trials"],
        hpo_timesteps    = delay_matrix.shape[0] * 80,
        checkpoint_freq  = total_steps + 1,
        eval_freq        = delay_matrix.shape[0] * 50,
        n_eval_episodes  = 3,
        ga_pop_size      = cfg["ga_pop"],
        ga_generations   = cfg["ga_gen"],
        lkh_runs         = cfg["lkh_runs"],
        seed             = seed,
        verbose          = verbose,
        energy_kwargs    = energy_kwargs or {},
    )
    agent.train(total_timesteps=total_steps)
    agent.load_best_model()
    _, _, _, combined_cost = agent.get_best_strategy(n_eval_episodes=10)
    return combined_cost, agent.metrics_cb.episode_costs


def _save_csv(path: str, rows: list, header: list) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)
    print(f"  Đã lưu CSV: {path}")


def _progress(msg: str) -> None:
    print(f"\n{'─'*64}\n  {msg}")


def _get_ga_cache_key(delay_matrix: np.ndarray, n_auvs: int, seed: int) -> str:
    """Generate unique cache key from delay_matrix content."""
    matrix_hash = hashlib.md5(delay_matrix.tobytes()).hexdigest()[:8]
    return f"ga_{delay_matrix.shape[0]}nodes_{n_auvs}auvs_{seed}_{matrix_hash}.json"


def _get_or_compute_ga(delay_matrix: np.ndarray, n_auvs: int, cfg: dict,
                       seed: int, output_dir: str, verbose: int = 0) -> tuple[list, float]:
    """
    Get GA result from cache or compute and cache it.

    Returns: (ga_strategy, ga_delay)
    """
    from auv_ga_ndqn import run_ga as run_ga_ndqn

    cache_dir = os.path.join(output_dir, "ga_cache")
    os.makedirs(cache_dir, exist_ok=True)
    cache_file = os.path.join(cache_dir, _get_ga_cache_key(delay_matrix, n_auvs, seed))

    # Try to load from cache
    if os.path.exists(cache_file):
        try:
            with open(cache_file, 'r') as f:
                cached = json.load(f)
                if verbose:
                    print(f"  [GA cache HIT] {os.path.basename(cache_file)}")
                return cached["strategy"], cached["delay"]
        except Exception as e:
            if verbose:
                print(f"  [GA cache ERROR] {e} — recomputing...")

    # Cache miss or error — compute GA
    if verbose:
        print(f"  [GA cache MISS] Computing GA...")
    ga_strategy, ga_delay = run_ga_ndqn(
        delay_matrix, n_auvs,
        pop_size=cfg["ga_pop"], n_generations=cfg["ga_gen"],
        lkh_runs=cfg["lkh_runs"], seed=seed)

    # Save to cache
    try:
        with open(cache_file, 'w') as f:
            json.dump({"strategy": [int(x) for x in ga_strategy], "delay": float(ga_delay)}, f)
    except Exception as e:
        if verbose:
            print(f"  [GA cache SAVE ERROR] {e}")

    return ga_strategy, ga_delay


# ══════════════════════════════════════════════════════════════
#  MASSIVE DATASET EXPERIMENTS - All 5 Algorithms
#  Datasets: dataset_massive/different_auv/n12, n14, n16, n18, n20
#  Reward: max_energy (maximum AUV energy consumption)
# ══════════════════════════════════════════════════════════════

def _run_algorithm_on_scenario(algo_name: str,
                               delay_matrix: np.ndarray,
                               n_auvs: int,
                               output_dir: str,
                               seed: int,
                               energy_kwargs: dict = None,
                               cfg: dict = None,
                               use_hpo: bool = False) -> tuple[float, float, float]:
    """
    Train and evaluate a single algorithm on a scenario.
    Reward metric: max_energy (maximum AUV energy consumption in Joules)

    Returns: (max_energy, delay, cost)
    """
    cfg = cfg or CFG
    energy_kwargs = energy_kwargs or {}

    # Use massive_total_steps if available (for massive experiments), else use total_steps
    total_steps = cfg.get("massive_total_steps", cfg.get("total_steps", 10_000))

    try:
        if algo_name == "dqn":
            agent = GA_DQNAlgorithm(
                delay_matrix=delay_matrix,
                n_auvs=n_auvs,
                output_dir=os.path.join(output_dir, f"{algo_name}_seed{seed}"),
                use_hpo=use_hpo,
                n_hpo_trials=cfg.get("n_hpo_trials", 10),
                hpo_timesteps=delay_matrix.shape[0] * 80,
                checkpoint_freq=total_steps + 1,
                eval_freq=delay_matrix.shape[0] * 50,
                n_eval_episodes=3,
                ga_pop_size=cfg.get("ga_pop", 20),
                ga_generations=cfg.get("ga_gen", 30),
                lkh_runs=cfg.get("lkh_runs", 2),
                seed=seed,
                verbose=cfg.get("verbose", 0),
                energy_kwargs=energy_kwargs,
                total_steps=total_steps,
            )
        elif algo_name == "ndqn":
            agent = GANDQNAlgorithm(
                delay_matrix=delay_matrix,
                n_auvs=n_auvs,
                output_dir=os.path.join(output_dir, f"{algo_name}_seed{seed}"),
                use_hpo=use_hpo,
                n_hpo_trials=cfg.get("n_hpo_trials", 10),
                hpo_timesteps=delay_matrix.shape[0] * 80,
                checkpoint_freq=total_steps + 1,
                eval_freq=delay_matrix.shape[0] * 50,
                n_eval_episodes=3,
                ga_pop_size=cfg.get("ga_pop", 20),
                ga_generations=cfg.get("ga_gen", 30),
                lkh_runs=cfg.get("lkh_runs", 2),
                seed=seed,
                verbose=cfg.get("verbose", 0),
                energy_kwargs=energy_kwargs,
                total_steps=total_steps,
            )
        elif algo_name == "qrdqn":
            agent = GA_QRDQNAlgorithm(
                delay_matrix=delay_matrix,
                n_auvs=n_auvs,
                output_dir=os.path.join(output_dir, f"{algo_name}_seed{seed}"),
                use_hpo=True,  # Always use HPO for QRDQN
                n_hpo_trials=cfg.get("n_hpo_trials", 10),
                hpo_timesteps=delay_matrix.shape[0] * 80,
                checkpoint_freq=total_steps + 1,
                eval_freq=delay_matrix.shape[0] * 50,
                n_eval_episodes=3,
                ga_pop_size=cfg.get("ga_pop", 20),
                ga_generations=cfg.get("ga_gen", 30),
                lkh_runs=cfg.get("lkh_runs", 2),
                seed=seed,
                verbose=cfg.get("verbose", 0),
                energy_kwargs=energy_kwargs,
                total_steps=total_steps,
            )
        elif algo_name == "ppo":
            agent = PPOAlgorithm(
                delay_matrix=delay_matrix,
                n_auvs=n_auvs,
                output_dir=os.path.join(output_dir, f"{algo_name}_seed{seed}"),
                checkpoint_freq=total_steps + 1,
                eval_freq=delay_matrix.shape[0] * 50,
                n_eval_episodes=3,
                lkh_runs=cfg.get("lkh_runs", 2),
                seed=seed,
                verbose=cfg.get("verbose", 0),
                energy_kwargs=energy_kwargs,
                total_steps=total_steps,
            )
        elif algo_name == "a2c":
            agent = A2CAlgorithm(
                delay_matrix=delay_matrix,
                n_auvs=n_auvs,
                output_dir=os.path.join(output_dir, f"{algo_name}_seed{seed}"),
                checkpoint_freq=total_steps + 1,
                eval_freq=delay_matrix.shape[0] * 50,
                n_eval_episodes=3,
                lkh_runs=cfg.get("lkh_runs", 2),
                seed=seed,
                verbose=cfg.get("verbose", 0),
                energy_kwargs=energy_kwargs,
                total_steps=total_steps,
            )
        else:
            raise ValueError(f"Unknown algorithm: {algo_name}")

        # Evaluate 10 times and get best strategy
        best_alloc, best_delay, best_energy, best_cost = agent.get_best_strategy(
            n_eval_episodes=10)

        # Reward metric: max_energy (maximum AUV energy consumption)
        max_energy = best_energy

        return max_energy, best_delay, best_cost

    except Exception as e:
        print(f"    [ERROR] {algo_name.upper()} failed: {e}")
        traceback.print_exc()
        return float("inf"), float("inf"), float("inf")


def run_massive_all_algorithms(cfg: dict = None) -> None:
    """
    Experiment: Train all 5 algorithms on massive datasets with different AUV configs.

    For each AUV config (n12, n14, n16, n18, n20):
        - Load all scenarios from the massive dataset
        - Train all 5 algorithms: A2C, PPO, DQN, NDQN, QRDQN
        - QRDQN uses HPO (10 trials), others don't
        - Average results across all scenarios
        - Save to CSV with metric: max_energy
    """
    cfg = cfg or CFG
    output_base = os.path.join(cfg.get("output_dir", "../result"),
                               "train_on_different_auv_massive")
    os.makedirs(output_base, exist_ok=True)

    all_results = []

    print("\n" + "="*80)
    print("  EXPERIMENT: Train All Algorithms on Massive Datasets")
    print("  Reward Metric: Max Total Energy (Joules)")
    print("="*80)

    for config_name, config_info in cfg.get("auv_configs", {}).items():
        dataset_path = os.path.join(cfg.get("dataset_dir", "../dataset_massive/different_auv"),
                                   config_name)

        print(f"\n{'─'*80}")
        print(f"  Configuration: {config_name} ({config_info.get('label', 'Unknown')})")
        print(f"  Dataset: {dataset_path}")
        print(f"{'─'*80}")

        if not os.path.exists(dataset_path):
            print(f"  [ERROR] Dataset not found: {dataset_path}")
            continue

        try:
            loader = ScenarioLoader(dataset_path)
            n_scenarios = len(loader)
            print(f"  Found {n_scenarios} scenarios in this configuration")
        except Exception as e:
            print(f"  [ERROR] Failed to load dataset: {e}")
            continue

        # Get expected n_auvs for this config
        expected_n_auvs = config_info.get("n_auvs", 4)
        print(f"  Expected n_auvs: {expected_n_auvs}")
        print(f"  Expected parameters: n_nodes={cfg.get('massive_n_nodes', 60)}, "
              f"grid_size={cfg.get('massive_grid_size', 200)}m, "
              f"auv_speed={cfg.get('massive_auv_speed', 2.5)}m/s, "
              f"current_max={cfg.get('massive_current_max', 0.6)}m/s")

        algo_results = {algo: [] for algo in cfg.get("algorithms", [])}

        # Process each scenario
        for scenario_id in range(min(n_scenarios, cfg.get("massive_n_scenarios", 10))):
            print(f"\n  Scenario {scenario_id}/{min(n_scenarios, cfg.get('massive_n_scenarios', 10)) - 1}:")

            try:
                scenario = loader.load(scenario_id)
                delay_matrix = scenario.delay_matrix
                n_auvs = scenario.metadata.get("n_auvs", expected_n_auvs)
                energy_kwargs = _energy_kwargs_from_meta(scenario.metadata, cfg)

                print(f"    n_nodes={delay_matrix.shape[0]}, n_auvs={n_auvs}")

                scenario_output_dir = os.path.join(
                    output_base, config_name, f"scenario_{scenario_id:04d}")

                # Train each algorithm
                for algo_name in cfg.get("algorithms", []):
                    print(f"    Training {algo_name.upper()}...", end=" ", flush=True)

                    seed = cfg.get("seed_base", 0) + scenario_id * 100 + hash(algo_name) % 100
                    start_time = time.time()

                    max_energy, best_delay, best_cost = _run_algorithm_on_scenario(
                        algo_name, delay_matrix, n_auvs,
                        scenario_output_dir, seed, energy_kwargs, cfg)

                    elapsed = time.time() - start_time
                    print(f"✓ ({elapsed:.1f}s) energy={max_energy:.2f}J delay={best_delay:.2f}s")

                    algo_results[algo_name].append({
                        "energy": max_energy,
                        "delay": best_delay,
                        "cost": best_cost,
                    })

            except Exception as e:
                print(f"    [ERROR] Scenario {scenario_id} failed: {e}")
                traceback.print_exc()
                continue

        # Aggregate results for this config
        print(f"\n  {'─'*80}")
        print(f"  RESULTS SUMMARY for {config_name} ({config_info.get('label', 'Unknown')})")
        print(f"  {'─'*80}")
        config_results = {
            "config": config_name,
            "label": config_info.get("label", "Unknown"),
            "n_auvs": expected_n_auvs,
            "n_nodes": cfg.get("massive_n_nodes", 60),
            "grid_size_m": cfg.get("massive_grid_size", 200.0),
            "auv_speed_ms": cfg.get("massive_auv_speed", 2.5),
            "current_max_ms": cfg.get("massive_current_max", 0.6),
        }

        for algo_name in cfg.get("algorithms", []):
            if algo_results[algo_name]:
                energies = [r["energy"] for r in algo_results[algo_name]]
                delays = [r["delay"] for r in algo_results[algo_name]]
                costs = [r["cost"] for r in algo_results[algo_name]]

                avg_energy = np.mean([e for e in energies if e != float("inf")])
                avg_delay = np.mean([d for d in delays if d != float("inf")])
                avg_cost = np.mean([c for c in costs if c != float("inf")])

                print(f"    {algo_name.upper():8} | energy={avg_energy:8.2f}J | "
                      f"delay={avg_delay:8.2f}s | cost={avg_cost:8.2f}")

                config_results[f"{algo_name}_energy"] = avg_energy
                config_results[f"{algo_name}_delay"] = avg_delay
                config_results[f"{algo_name}_cost"] = avg_cost
            else:
                print(f"    {algo_name.upper():8} | No results")
                config_results[f"{algo_name}_energy"] = float("inf")
                config_results[f"{algo_name}_delay"] = float("inf")
                config_results[f"{algo_name}_cost"] = float("inf")

        all_results.append(config_results)

    # Save results to CSV
    if all_results:
        csv_path = os.path.join(cfg.get("output_dir", "../result"),
                               "train_on_different_auv_massive_results.csv")

        # Build headers
        headers = ["config", "label", "n_auvs", "n_nodes", "grid_size_m", "auv_speed_ms", "current_max_ms"]
        for algo in cfg.get("algorithms", []):
            headers.extend([f"{algo}_energy", f"{algo}_delay", f"{algo}_cost"])

        os.makedirs(cfg.get("output_dir", "../result"), exist_ok=True)
        with open(csv_path, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=headers)
            writer.writeheader()
            writer.writerows(all_results)

        print(f"\n✓ Results saved to: {csv_path}")

        # Print summary table
        print("\n" + "="*80)
        print("  SUMMARY TABLE (Max Energy in Joules)")
        print("="*80)
        print(f"{'Config':<15} {' | '.join(f'{a.upper():>20}' for a in cfg.get('algorithms', []))}")
        print(f"{'':15} {' | '.join('energy(J)/delay(s)' for _ in cfg.get('algorithms', []))}")
        print("─" * 80)
        for result in all_results:
            config = result["config"]
            line = f"{config:<15}"
            for algo in cfg.get("algorithms", []):
                energy_key = f"{algo}_energy"
                delay_key = f"{algo}_delay"
                energy = result.get(energy_key, float("inf"))
                delay = result.get(delay_key, float("inf"))
                if energy == float("inf"):
                    line += f" | {'N/A':>20}"
                else:
                    line += f" | {energy:8.2f}J/{delay:8.2f}s"
            print(line)
        print("="*80)


# ══════════════════════════════════════════════════════════════
#  FIG 3 — Delay vs số sensor node
#  Bài báo: n_nodes = [4, 8, 12, 16, 20], n_auvs=2, 30 lần
# ══════════════════════════════════════════════════════════════

def run_fig3(cfg: dict, output_dir: str, dataset_loader=None) -> None:
    _progress("Fig 3: GA-NDQN, GA-QRDQN vs GA-DQN — delay vs n_nodes (n_auvs=2)")

    node_values = [4, 8, 12, 16, 20]
    n_auvs      = 2

    results = {alg: {n: [] for n in node_values}
               for alg in ["GA-NDQN", "GA-QRDQN", "GA-DQN"]}

    for n_nodes in node_values:
        total_steps = n_nodes * cfg["total_steps"] // 20
        print(f"\n  n_nodes={n_nodes}  ({cfg['n_repeats']} lần):")

        for rep in range(cfg["n_repeats"]):
            seed = cfg["seed_base"] + rep * 100 + n_nodes
            try:
                _, _, delay_matrix, energy_kwargs = _make_env_and_grids(
                    n_nodes, n_auvs, cfg["auv_speed"],
                    cfg["current_max"], cfg["grid_size"], seed, cfg,
                    dataset_loader=dataset_loader, rep=rep)

                col_ndqn, _ = _run_ga_ndqn(
                    delay_matrix, n_auvs,
                    os.path.join(output_dir, "fig3", f"n{n_nodes}_ndqn"),
                    total_steps, cfg, seed, energy_kwargs, verbose=0, use_hpo=False)
                results["GA-NDQN"][n_nodes].append(col_ndqn)

                col_qrdqn, _ = _run_ga_qrdqn(
                    delay_matrix, n_auvs,
                    os.path.join(output_dir, "fig3", f"n{n_nodes}_qrdqn"),
                    total_steps, cfg, seed, energy_kwargs, verbose=0, use_hpo=True)
                results["GA-QRDQN"][n_nodes].append(col_qrdqn)

                # GA-DQN: standard DQN with GA strategy (no N-steps, no quantiles)
                from auv_ga_ndqn import run_ga, UWSNTaskAllocationEnv as EnvNDQN
                from stable_baselines3 import DQN
                from stable_baselines3.common.monitor import Monitor

                ga_strategy, _ = run_ga(delay_matrix, n_auvs,
                                       pop_size=cfg["ga_pop"], n_generations=cfg["ga_gen"],
                                       lkh_runs=cfg["lkh_runs"], seed=seed)
                ga_strategy = [int(x) for x in ga_strategy]  # Convert to pure Python ints
                env_dqn = Monitor(EnvNDQN(
                    delay_matrix, n_auvs, ga_strategy, cfg["lkh_runs"],
                    **energy_kwargs))
                model_dqn = DQN(
                    "MlpPolicy", env_dqn,
                    learning_rate=1e-4, buffer_size=50_000,
                    batch_size=32, gamma=0.99,
                    target_update_interval=500,
                    exploration_fraction=0.7, exploration_final_eps=0.05,
                    learning_starts=200, train_freq=1, gradient_steps=1,
                    policy_kwargs={"net_arch": [256, 256]},
                    device="cuda", verbose=0, seed=seed)
                model_dqn.learn(total_timesteps=total_steps, progress_bar=False)

                # Evaluate GA-DQN on 10 episodes
                dqn_costs = []
                for _ in range(10):
                    obs, _ = env_dqn.reset()
                    episode_cost = 0
                    for _ in range(n_nodes):
                        action, _ = model_dqn.predict(obs, deterministic=True)
                        action = int(action)  # Convert numpy array to Python int
                        obs, reward, terminated, truncated, _ = env_dqn.step(action)
                        episode_cost += (-reward)
                        if terminated or truncated:
                            break
                    dqn_costs.append(episode_cost)
                dqn_cost = np.mean(dqn_costs)
                results["GA-DQN"][n_nodes].append(dqn_cost)

                print(f"    [{rep+1:2d}/{cfg['n_repeats']}] "
                      f"NDQN={col_ndqn:.4f}  QRDQN={col_qrdqn:.4f}  "
                      f"DQN={dqn_cost:.4f}")

            except Exception as e:
                print(f"    [{rep+1:2d}] LỖI: {e}")

    x = node_values
    rows, header = [], ["n_nodes"]
    for alg in ["GA-NDQN", "GA-QRDQN", "GA-DQN"]:
        header += [f"{alg}_mean", f"{alg}_std"]
    for n in x:
        row = [n]
        for alg in ["GA-NDQN", "GA-QRDQN", "GA-DQN"]:
            vals = results[alg][n]
            row += [np.mean(vals) if vals else 0, np.std(vals) if vals else 0]
        rows.append(row)
    _save_csv(f"{output_dir}/fig3_data.csv", rows, header)

    fig, ax = plt.subplots(figsize=(7, 5))
    alg_styles = [("GA-NDQN", "^-"), ("GA-QRDQN", "v-"), ("GA-DQN", "o-")]
    for alg, style in alg_styles:
        means = [np.mean(results[alg][n]) if results[alg][n] else 0 for n in x]
        color = COLORS.get(alg, COLORS["GA-DQN"])
        ax.plot(x, means, style, color=color, linewidth=2, markersize=8, label=alg)
    ax.set_xlabel("Number of sensor nodes", fontsize=12)
    ax.set_ylabel(f"Combined cost  (λ={cfg['lambda_energy']})", fontsize=12)
    ax.set_title(f"Fig 3: GA-NDQN, GA-QRDQN vs GA-DQN\n"
                 f"(n_auvs=2, avg of {cfg['n_repeats']} runs)", fontsize=11)
    ax.legend(fontsize=10); ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(f"{output_dir}/fig3.png", dpi=150); plt.close()
    print(f"\n  Đã lưu: {output_dir}/fig3.png")


# ══════════════════════════════════════════════════════════════
#  FIG 4 — Delay vs n_nodes: với/không có ocean current
#  Bài báo: n_nodes = [5, 8, 12, 16, 20], n_auvs=4
# ══════════════════════════════════════════════════════════════

def run_fig4(cfg: dict, output_dir: str, dataset_loader=None) -> None:
    _progress("Fig 4: Với/Không có ocean current — delay vs n_nodes")

    node_values = [5, 8, 12, 16, 20]
    n_auvs      = 4
    base_dataset_dir = cfg.get("fig4_dataset_dir", None)

    res = {alg: {variant: {n: [] for n in node_values}
                 for variant in ["with", "without"]}
           for alg in ["GA-NDQN", "GA-QRDQN", "GA-DQN"]}

    for n_nodes in node_values:
        total_steps = n_nodes * cfg["total_steps"] // 20
        print(f"\n  n_nodes={n_nodes}  ({cfg['n_repeats']} lần):")

        # Priority: per-n_nodes subdir → general dataset_loader → random fallback
        loader_n = None
        if base_dataset_dir is not None:
            sub_dir = os.path.join(base_dataset_dir, f"n{n_nodes}")
            if os.path.isdir(sub_dir) and \
               os.path.exists(os.path.join(sub_dir, "index.json")):
                try:
                    loader_n = ScenarioLoader(sub_dir)
                    print(f"    Dataset: {sub_dir} ({len(loader_n)} scenarios)")
                except Exception as e:
                    print(f"    [WARN] {sub_dir}: {e} — fallback.")
        if loader_n is None and dataset_loader is not None:
            loader_n = dataset_loader   # use general dataset, filtered by n_nodes inside _make_env_and_grids

        for rep in range(cfg["n_repeats"]):
            seed = cfg["seed_base"] + rep * 100 + n_nodes
            try:
                env_real, sensor_grids, dm_with, energy_kwargs = _make_env_and_grids(
                    n_nodes, n_auvs, cfg["auv_speed"],
                    cfg["current_max"], cfg["grid_size"], seed, cfg,
                    dataset_loader=loader_n, rep=rep)

                v_auv           = cfg["auv_speed"]
                v_cur           = cfg["current_max"]
                overhead_factor = min(v_auv / max(v_auv - v_cur * 0.5, 0.1), 1.45)
                dm_without      = dm_with * overhead_factor

                for alg, runner, use_hpo in [("GA-NDQN", _run_ga_ndqn, False),
                                             ("GA-QRDQN", _run_ga_qrdqn, True)]:
                    d_with, _ = runner(
                        dm_with, n_auvs,
                        os.path.join(output_dir, "fig4",
                                     f"n{n_nodes}_{alg}_with"),
                        total_steps, cfg, seed, energy_kwargs, verbose=0, use_hpo=use_hpo)
                    d_without, _ = runner(
                        dm_without, n_auvs,
                        os.path.join(output_dir, "fig4",
                                     f"n{n_nodes}_{alg}_without"),
                        total_steps, cfg, seed, energy_kwargs, verbose=0, use_hpo=use_hpo)
                    res[alg]["with"][n_nodes].append(d_with)
                    res[alg]["without"][n_nodes].append(d_without)

                # GA-DQN: standard DQN with both current variants
                from auv_ga_ndqn import run_ga as run_ga_inline, UWSNTaskAllocationEnv as EnvNDQN
                from stable_baselines3 import DQN
                from stable_baselines3.common.monitor import Monitor

                # GA-DQN with current
                ga_strategy_w, _ = run_ga_inline(dm_with, n_auvs,
                                                pop_size=cfg["ga_pop"], n_generations=cfg["ga_gen"],
                                                lkh_runs=cfg["lkh_runs"], seed=seed)
                ga_strategy_w = [int(x) for x in ga_strategy_w]
                env_dqn_w = Monitor(EnvNDQN(dm_with, n_auvs, ga_strategy_w, cfg["lkh_runs"], **energy_kwargs))
                model_dqn_w = DQN("MlpPolicy", env_dqn_w, learning_rate=1e-4, buffer_size=50_000,
                                  batch_size=32, gamma=0.99, target_update_interval=500,
                                  exploration_fraction=0.7, exploration_final_eps=0.05,
                                  learning_starts=200, train_freq=1, gradient_steps=1,
                                  policy_kwargs={"net_arch": [256, 256]}, device="cuda", verbose=0, seed=seed)
                model_dqn_w.learn(total_timesteps=total_steps, progress_bar=False)
                dqn_costs_w = []
                for _ in range(10):
                    obs, _ = env_dqn_w.reset()
                    episode_cost = 0
                    for _ in range(n_nodes):
                        action, _ = model_dqn_w.predict(obs, deterministic=True)
                        action = int(action)
                        obs, reward, terminated, truncated, _ = env_dqn_w.step(action)
                        episode_cost += (-reward)
                        if terminated or truncated:
                            break
                    dqn_costs_w.append(episode_cost)
                d_dqn_w = np.mean(dqn_costs_w)
                res["GA-DQN"]["with"][n_nodes].append(d_dqn_w)

                # GA-DQN without current
                ga_strategy_wo, _ = run_ga_inline(dm_without, n_auvs,
                                                 pop_size=cfg["ga_pop"], n_generations=cfg["ga_gen"],
                                                 lkh_runs=cfg["lkh_runs"], seed=seed)
                ga_strategy_wo = [int(x) for x in ga_strategy_wo]
                env_dqn_wo = Monitor(EnvNDQN(dm_without, n_auvs, ga_strategy_wo, cfg["lkh_runs"], **energy_kwargs))
                model_dqn_wo = DQN("MlpPolicy", env_dqn_wo, learning_rate=1e-4, buffer_size=50_000,
                                   batch_size=32, gamma=0.99, target_update_interval=500,
                                   exploration_fraction=0.7, exploration_final_eps=0.05,
                                   learning_starts=200, train_freq=1, gradient_steps=1,
                                   policy_kwargs={"net_arch": [256, 256]}, device="cuda", verbose=0, seed=seed)
                model_dqn_wo.learn(total_timesteps=total_steps, progress_bar=False)
                dqn_costs_wo = []
                for _ in range(10):
                    obs, _ = env_dqn_wo.reset()
                    episode_cost = 0
                    for _ in range(n_nodes):
                        action, _ = model_dqn_wo.predict(obs, deterministic=True)
                        action = int(action)
                        obs, reward, terminated, truncated, _ = env_dqn_wo.step(action)
                        episode_cost += (-reward)
                        if terminated or truncated:
                            break
                    dqn_costs_wo.append(episode_cost)
                d_dqn_wo = np.mean(dqn_costs_wo)
                res["GA-DQN"]["without"][n_nodes].append(d_dqn_wo)

                print(f"    [{rep+1:2d}/{cfg['n_repeats']}] "
                      f"NDQN w={res['GA-NDQN']['with'][n_nodes][-1]:.4f} wo={res['GA-NDQN']['without'][n_nodes][-1]:.4f} | "
                      f"QRDQN w={res['GA-QRDQN']['with'][n_nodes][-1]:.4f} wo={res['GA-QRDQN']['without'][n_nodes][-1]:.4f} | "
                      f"DQN w={res['GA-DQN']['with'][n_nodes][-1]:.4f} wo={res['GA-DQN']['without'][n_nodes][-1]:.4f}")

            except Exception as e:
                print(f"    [{rep+1:2d}] LỖI: {e}")

    x = node_values
    rows, header = [], ["n_nodes",
                        "NDQN_with_mean",    "NDQN_with_std",
                        "NDQN_without_mean", "NDQN_without_std",
                        "QRDQN_with_mean",    "QRDQN_with_std",
                        "QRDQN_without_mean", "QRDQN_without_std",
                        "DQN_with_mean",    "DQN_with_std",
                        "DQN_without_mean", "DQN_without_std"]
    for n in x:
        rows.append([n,
                     np.mean(res["GA-NDQN"]["with"][n]),
                     np.std(res["GA-NDQN"]["with"][n]),
                     np.mean(res["GA-NDQN"]["without"][n]),
                     np.std(res["GA-NDQN"]["without"][n]),
                     np.mean(res["GA-QRDQN"]["with"][n]),
                     np.std(res["GA-QRDQN"]["with"][n]),
                     np.mean(res["GA-QRDQN"]["without"][n]),
                     np.std(res["GA-QRDQN"]["without"][n]),
                     np.mean(res["GA-DQN"]["with"][n]),
                     np.std(res["GA-DQN"]["with"][n]),
                     np.mean(res["GA-DQN"]["without"][n]),
                     np.std(res["GA-DQN"]["without"][n])])
    _save_csv(f"{output_dir}/fig4_data.csv", rows, header)

    fig, ax = plt.subplots(figsize=(8, 5))
    line_styles = [
        ("GA-NDQN",  "with",    "^-",  COLORS["GA-NDQN"],  "GA-NDQN w/ current"),
        ("GA-NDQN",  "without", "^--", COLORS["GA-NDQN"],  "GA-NDQN w/o current"),
        ("GA-QRDQN", "with",    "v-",  COLORS["GA-QRDQN"], "GA-QRDQN w/ current"),
        ("GA-QRDQN", "without", "v--", COLORS["GA-QRDQN"], "GA-QRDQN w/o current"),
        ("GA-DQN",   "with",    "o-",  COLORS["GA-DQN"],   "GA-DQN w/ current"),
        ("GA-DQN",   "without", "o--", COLORS["GA-DQN"],   "GA-DQN w/o current"),
    ]
    for alg, variant, style, color, label in line_styles:
        means = [np.mean(res[alg][variant][n]) if res[alg][variant][n] else 0
                 for n in x]
        ax.plot(x, means, style, color=color, linewidth=2, markersize=8,
                label=label, alpha=0.9)
    ax.set_xlabel("Number of sensor nodes", fontsize=12)
    ax.set_ylabel(f"Combined cost  (λ={cfg['lambda_energy']})", fontsize=12)
    ax.set_title(f"Fig 4: Performance with/without ocean current\n"
                 f"(n_auvs=4, avg of {cfg['n_repeats']} runs)", fontsize=11)
    ax.legend(fontsize=9); ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(f"{output_dir}/fig4.png", dpi=150); plt.close()
    print(f"\n  Đã lưu: {output_dir}/fig4.png")


# ══════════════════════════════════════════════════════════════
#  FIG 5 — Convergence curve: sparse vs dense reward
#  Bài báo: n_nodes=20, n_auvs=4, xem delay theo episode
# ══════════════════════════════════════════════════════════════

def run_fig5(cfg: dict, output_dir: str, dataset_loader=None) -> None:
    _progress("Fig 5: Convergence — GA-NDQN, GA-QRDQN, sparse vs dense reward")

    from auv_ga_ndqn import (
        UWSNTaskAllocationEnv as EnvNDQN,
        run_ga, GANDQNMetricsCallback
    )
    from stable_baselines3 import DQN
    from stable_baselines3.common.buffers import NStepReplayBuffer
    from stable_baselines3.common.monitor import Monitor

    n_nodes     = cfg["n_nodes"]
    n_auvs      = cfg["n_auvs"]
    total_steps = cfg["total_steps"]

    all_ndqn_dense  = []
    all_ndqn_sparse = []
    all_qrdqn_dense = []
    all_dqn_dense   = []

    print(f"\n  n_nodes={n_nodes}, n_auvs={n_auvs}  ({cfg['n_repeats']} lần):")

    for rep in range(cfg["n_repeats"]):
        seed = cfg["seed_base"] + rep * 100
        try:
            _, _, delay_matrix, energy_kwargs = _make_env_and_grids(
                n_nodes, n_auvs, cfg["auv_speed"],
                cfg["current_max"], cfg["grid_size"], seed, cfg,
                dataset_loader=dataset_loader, rep=rep)

            ga_strategy, _ = run_ga(
                delay_matrix, n_auvs,
                pop_size=cfg["ga_pop"], n_generations=cfg["ga_gen"],
                lkh_runs=cfg["lkh_runs"], seed=seed)

            # --- GA-NDQN dense reward ---
            env_dense = Monitor(EnvNDQN(
                delay_matrix, n_auvs, ga_strategy, cfg["lkh_runs"],
                **energy_kwargs))
            model_dense = DQN(
                "MlpPolicy", env_dense,
                learning_rate=1e-4, buffer_size=10_000,
                batch_size=32, gamma=0.99,
                target_update_interval=500,
                exploration_fraction=0.7, exploration_final_eps=0.05,
                learning_starts=200, train_freq=1, gradient_steps=1,
                replay_buffer_class=NStepReplayBuffer,
                replay_buffer_kwargs={"n_steps": 3, "gamma": 0.99},
                policy_kwargs={"net_arch": [256, 256]},
                verbose=0, seed=seed)
            cb_dense = GANDQNMetricsCallback(verbose=0)
            model_dense.learn(total_timesteps=total_steps,
                              callback=cb_dense, progress_bar=False)
            all_ndqn_dense.append(cb_dense.episode_costs)

            # --- NDQN sparse reward (dummy strategy fallback) ---
            dummy_strategy = [rep % n_auvs] * n_nodes
            env_sparse = Monitor(EnvNDQN(
                delay_matrix, n_auvs, dummy_strategy, cfg["lkh_runs"],
                **energy_kwargs))
            model_sparse = DQN(
                "MlpPolicy", env_sparse,
                learning_rate=1e-4, buffer_size=10_000,
                batch_size=32, gamma=0.99,
                target_update_interval=500,
                exploration_fraction=0.7, exploration_final_eps=0.05,
                learning_starts=200, train_freq=1, gradient_steps=1,
                replay_buffer_class=NStepReplayBuffer,
                replay_buffer_kwargs={"n_steps": 3, "gamma": 0.99},
                policy_kwargs={"net_arch": [256, 256]},
                verbose=0, seed=seed)
            cb_sparse = GANDQNMetricsCallback(verbose=0)
            model_sparse.learn(total_timesteps=total_steps,
                               callback=cb_sparse, progress_bar=False)
            all_ndqn_sparse.append(cb_sparse.episode_costs)

            # --- GA-QRDQN dense reward ---
            _, ep_qrdqn = _run_ga_qrdqn(
                delay_matrix, n_auvs,
                os.path.join(output_dir, "fig5", f"qrdqn_{rep}"),
                total_steps, cfg, seed, energy_kwargs, verbose=0, use_hpo=True)
            all_qrdqn_dense.append(ep_qrdqn)

            # --- GA-DQN dense reward ---
            env_dqn = Monitor(EnvNDQN(
                delay_matrix, n_auvs, ga_strategy, cfg["lkh_runs"],
                **energy_kwargs))
            model_dqn = DQN(
                "MlpPolicy", env_dqn,
                learning_rate=1e-4, buffer_size=50_000,
                batch_size=32, gamma=0.99,
                target_update_interval=500,
                exploration_fraction=0.7, exploration_final_eps=0.05,
                learning_starts=200, train_freq=1, gradient_steps=1,
                policy_kwargs={"net_arch": [256, 256]},
                verbose=0, seed=seed)
            cb_dqn = GANDQNMetricsCallback(verbose=0)
            model_dqn.learn(total_timesteps=total_steps,
                           callback=cb_dqn, progress_bar=False)
            all_dqn_dense.append(cb_dqn.episode_costs)

            print(f"  [{rep+1:2d}/{cfg['n_repeats']}] "
                  f"NDQN-dense={cb_dense.episode_count}ep  "
                  f"NDQN-sparse={cb_sparse.episode_count}ep  "
                  f"QRDQN={len(ep_qrdqn)}ep  DQN={cb_dqn.episode_count}ep")

        except Exception as e:
            print(f"  [{rep+1:2d}] LỖI: {e}")
            traceback.print_exc()

    if not all_ndqn_dense:
        print("  Không có dữ liệu, bỏ qua Fig 5.")
        return

    fig, ax = plt.subplots(figsize=(9, 5))

    def _plot_curve(data, color, label):
        min_ep = min(len(d) for d in data)
        if min_ep == 0:
            return
        arr  = np.array([d[:min_ep] for d in data])
        mean = arr.mean(axis=0)
        std  = arr.std(axis=0)
        ep   = np.arange(1, min_ep + 1)
        ax.plot(ep, mean, color=color, linewidth=2, label=label)
        ax.fill_between(ep, mean - std, mean + std, color=color, alpha=0.15)
        return ep, mean, std

    r1 = _plot_curve(all_ndqn_dense,  COLORS["with_sparse"],   "GA-NDQN (dense reward)")
    r2 = _plot_curve(all_ndqn_sparse, COLORS["without_sparse"], "NDQN (sparse reward)")
    r3 = _plot_curve(all_qrdqn_dense, COLORS["GA-QRDQN"],       "GA-QRDQN (dense reward)")
    r4 = _plot_curve(all_dqn_dense,   COLORS["GA-DQN"],         "GA-DQN (dense reward)")

    # Save CSV
    if r1:
        ep, mean, std = r1
        _save_csv(f"{output_dir}/fig5_ndqn_dense.csv",
                  [[ep[i], mean[i], std[i]] for i in range(len(ep))],
                  ["episode", "ndqn_dense_mean", "ndqn_dense_std"])
    if r2:
        ep, mean, std = r2
        _save_csv(f"{output_dir}/fig5_ndqn_sparse.csv",
                  [[ep[i], mean[i], std[i]] for i in range(len(ep))],
                  ["episode", "ndqn_sparse_mean", "ndqn_sparse_std"])
    if r3:
        ep, mean, std = r3
        _save_csv(f"{output_dir}/fig5_qrdqn_dense.csv",
                  [[ep[i], mean[i], std[i]] for i in range(len(ep))],
                  ["episode", "qrdqn_dense_mean", "qrdqn_dense_std"])
    if r4:
        ep, mean, std = r4
        _save_csv(f"{output_dir}/fig5_dqn_dense.csv",
                  [[ep[i], mean[i], std[i]] for i in range(len(ep))],
                  ["episode", "dqn_dense_mean", "dqn_dense_std"])

    ax.set_xlabel("Episode", fontsize=12)
    ax.set_ylabel(f"Combined cost  (λ={cfg['lambda_energy']})", fontsize=12)
    ax.set_title(f"Fig 5: Convergence curves\n"
                 f"(n_nodes={n_nodes}, n_auvs={n_auvs}, "
                 f"avg of {cfg['n_repeats']} runs)", fontsize=11)
    ax.legend(fontsize=10); ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(f"{output_dir}/fig5.png", dpi=150); plt.close()
    print(f"\n  Đã lưu: {output_dir}/fig5.png")


# ══════════════════════════════════════════════════════════════
#  FIG 6 — Delay vs số AUV
#  Bài báo: n_auvs = [2, 3, 4, 5, 6], n_nodes=20, 30 lần
# ══════════════════════════════════════════════════════════════

def run_fig6(cfg: dict, output_dir: str, dataset_loader=None) -> None:
    _progress("Fig 6: GA-NDQN, GA-QRDQN, GA-DQN, rSOM, Ek-means vs số AUV")

    from auv_ga_ndqn import (
        UWSNTaskAllocationEnv as EnvNDQN,
        run_ga, _compute_all_delays
    )
    from stable_baselines3 import DQN
    from stable_baselines3.common.buffers import NStepReplayBuffer
    from stable_baselines3.common.monitor import Monitor

    auv_values  = [2, 3, 4, 5, 6]
    n_nodes     = cfg["n_nodes"]
    total_steps = cfg["total_steps"]
    alg_list    = ["GA-NDQN", "GA-QRDQN", "GA-DQN", "rSOM", "Ek-means"]

    res = {alg: {k: [] for k in auv_values} for alg in alg_list}

    for n_auvs in auv_values:
        print(f"\n  n_auvs={n_auvs}  ({cfg['n_repeats']} lần):")

        for rep in range(cfg["n_repeats"]):
            seed = cfg["seed_base"] + rep * 100 + n_auvs
            try:
                _, sensor_grids, delay_matrix, energy_kwargs = _make_env_and_grids(
                    n_nodes, n_auvs, cfg["auv_speed"],
                    cfg["current_max"], cfg["grid_size"], seed, cfg,
                    dataset_loader=dataset_loader, rep=rep)

                ga_strategy, _ = run_ga(
                    delay_matrix, n_auvs,
                    pop_size=cfg["ga_pop"], n_generations=cfg["ga_gen"],
                    lkh_runs=cfg["lkh_runs"], seed=seed)

                # GA-NDQN
                d_ndqn, _ = _run_ga_ndqn(
                    delay_matrix, n_auvs,
                    os.path.join(output_dir, "fig6", f"auv{n_auvs}_ndqn"),
                    total_steps, cfg, seed, energy_kwargs, verbose=0, use_hpo=False)
                res["GA-NDQN"][n_auvs].append(d_ndqn)

                # GA-QRDQN
                d_qrdqn, _ = _run_ga_qrdqn(
                    delay_matrix, n_auvs,
                    os.path.join(output_dir, "fig6", f"auv{n_auvs}_qrdqn"),
                    total_steps, cfg, seed, energy_kwargs, verbose=0, use_hpo=True)
                res["GA-QRDQN"][n_auvs].append(d_qrdqn)

                # GA-DQN (1-step)
                env_dqn = Monitor(EnvNDQN(
                    delay_matrix, n_auvs, ga_strategy, cfg["lkh_runs"],
                    **energy_kwargs))
                model_dqn = DQN(
                    "MlpPolicy", env_dqn,
                    learning_rate=1e-4, buffer_size=10_000,
                    batch_size=32, gamma=0.99,
                    target_update_interval=500,
                    exploration_fraction=0.7, exploration_final_eps=0.05,
                    learning_starts=200, train_freq=1, gradient_steps=1,
                    replay_buffer_class=NStepReplayBuffer,
                    replay_buffer_kwargs={"n_steps": 1, "gamma": 0.99},
                    policy_kwargs={"net_arch": [256, 256]},
                    verbose=0, seed=seed)
                model_dqn.learn(total_timesteps=total_steps, progress_bar=False)
                obs, _ = env_dqn.reset()
                asgn = []
                for _ in range(n_nodes):
                    act, _ = model_dqn.predict(obs, deterministic=True)
                    obs, _, done, _, _ = env_dqn.step(int(act))
                    asgn.append(int(act))
                    if done:
                        break
                for i in range(len(asgn), n_nodes):
                    asgn.append(ga_strategy[i])
                alloc = {k: [] for k in range(n_auvs)}
                for ni, ak in enumerate(asgn):
                    alloc[ak].append(ni)
                dqn_alloc = {k: v for k, v in alloc.items() if v}
                d_dqn_raw, dqn_res = _compute_all_delays(
                    delay_matrix, dqn_alloc, runs=cfg["lkh_runs"])
                _, d_dqn = _compute_combined_cost(
                    d_dqn_raw, dqn_alloc, dqn_res,
                    delay_matrix, n_auvs, energy_kwargs, cfg["lambda_energy"])
                res["GA-DQN"][n_auvs].append(d_dqn)

                # Baselines
                r_raw, r_alloc, r_res = _baseline_cluster(
                    delay_matrix, n_nodes, n_auvs, "kmeans", seed)
                _, d_rsom = _compute_combined_cost(
                    r_raw, r_alloc, r_res,
                    delay_matrix, n_auvs, energy_kwargs, cfg["lambda_energy"])
                res["rSOM"][n_auvs].append(d_rsom)

                e_raw, e_alloc, e_res = _baseline_cluster(
                    delay_matrix, n_nodes, n_auvs, "greedy", seed)
                _, d_ek = _compute_combined_cost(
                    e_raw, e_alloc, e_res,
                    delay_matrix, n_auvs, energy_kwargs, cfg["lambda_energy"])
                res["Ek-means"][n_auvs].append(d_ek)

                print(f"    [{rep+1:2d}/{cfg['n_repeats']}] "
                      f"NDQN={d_ndqn:.4f}  QRDQN={d_qrdqn:.4f}  "
                      f"DQN={d_dqn:.4f}  rSOM={d_rsom:.4f}  Ek={d_ek:.4f}")

            except Exception as e:
                print(f"    [{rep+1:2d}] LỖI: {e}")

    x = auv_values
    rows, header = [], ["n_auvs"]
    for alg in alg_list:
        header += [f"{alg}_mean", f"{alg}_std"]
    for n in x:
        row = [n]
        for alg in alg_list:
            vals = res[alg][n]
            row += [np.mean(vals) if vals else 0, np.std(vals) if vals else 0]
        rows.append(row)
    _save_csv(f"{output_dir}/fig6_data.csv", rows, header)

    fig, ax = plt.subplots(figsize=(8, 5))
    for alg in alg_list:
        means = [np.mean(res[alg][n]) if res[alg][n] else 0 for n in x]
        stds  = [np.std(res[alg][n])  if res[alg][n] else 0 for n in x]
        ax.errorbar(x, means, yerr=stds,
                    color=COLORS[alg], marker=MARKERS[alg],
                    linewidth=2, markersize=8, capsize=4, label=alg)
    ax.set_xlabel("Number of AUVs", fontsize=12)
    ax.set_ylabel(f"Combined cost  (λ={cfg['lambda_energy']})", fontsize=12)
    ax.set_title(f"Fig 6: Performance with different numbers of AUVs\n"
                 f"(n_nodes={n_nodes}, avg of {cfg['n_repeats']} runs)", fontsize=11)
    ax.xaxis.set_major_locator(ticker.MultipleLocator(1))
    ax.legend(fontsize=10); ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(f"{output_dir}/fig6.png", dpi=150); plt.close()
    print(f"\n  Đã lưu: {output_dir}/fig6.png")


# ══════════════════════════════════════════════════════════════
#  BASELINE ALGORITHMS (xấp xỉ rSOM và Ek-means)
# ══════════════════════════════════════════════════════════════

def _baseline_cluster(delay_matrix: np.ndarray,
                       n_nodes: int,
                       n_auvs: int,
                       mode: str,
                       seed: int) -> float:
    from auv_ga_ndqn import _compute_all_delays
    rng = np.random.default_rng(seed)

    if mode == "kmeans":
        assignment = [int(rng.integers(0, n_auvs)) for _ in range(n_nodes)]
        for _ in range(20):
            alloc = {k: [i for i, a in enumerate(assignment) if a == k]
                     for k in range(n_auvs)}
            alloc = {k: v for k, v in alloc.items() if v}
            for node in range(n_nodes):
                best_k, best_d = 0, float("inf")
                for k in range(n_auvs):
                    test = {kk: list(vv) for kk, vv in alloc.items()}
                    test.setdefault(k, [])
                    if node not in test[k]:
                        test[k] = test.get(k, []) + [node]
                    d, _ = _compute_all_delays(
                        delay_matrix, {kk: vv for kk, vv in test.items() if vv}, runs=2)
                    if d < best_d:
                        best_d, best_k = d, k
                assignment[node] = best_k
        alloc = {k: [i for i, a in enumerate(assignment) if a == k]
                 for k in range(n_auvs)}
    else:
        counts, assignment_pairs = [0] * n_auvs, []
        for node in rng.permutation(n_nodes):
            k = int(np.argmin(counts))
            assignment_pairs.append((node, k))
            counts[k] += 1
        alloc = {k: [] for k in range(n_auvs)}
        for node, k in assignment_pairs:
            alloc[k].append(node)

    alloc = {k: v for k, v in alloc.items() if v}
    col_delay, results = _compute_all_delays(delay_matrix, alloc, runs=3)
    return col_delay, alloc, results


# ══════════════════════════════════════════════════════════════
#  FIG 8 — Delay vs AUV velocity
# ══════════════════════════════════════════════════════════════

def run_fig8(cfg: dict, output_dir: str, dataset_loader=None) -> None:
    _progress("Fig 8: Collection delay vs AUV velocity")

    from auv_ga_ndqn import run_ga, _compute_all_delays
    from auv_ga_ndqn import UWSNTaskAllocationEnv as EnvNDQN
    from stable_baselines3 import DQN
    from stable_baselines3.common.buffers import NStepReplayBuffer
    from stable_baselines3.common.monitor import Monitor

    speed_values = [1.0, 1.5, 2.0, 2.5, 3.0]
    n_nodes      = cfg["n_nodes"]
    n_auvs       = cfg["n_auvs"]
    total_steps  = cfg["total_steps"]
    alg_list     = ["GA-NDQN", "GA-QRDQN", "GA-DQN", "rSOM", "Ek-means"]

    res = {alg: {v: [] for v in speed_values} for alg in alg_list}

    for speed in speed_values:
        print(f"\n  auv_speed={speed} m/s  ({cfg['n_repeats']} runs):")

        speed_loader = None
        if dataset_loader is not None:
            matched = [r for r in dataset_loader._records
                       if abs(r.get("auv_speed_ms", -1) - speed) < 0.01
                       and r.get("n_nodes") == n_nodes
                       and r.get("n_auvs") == n_auvs]
            if matched:
                speed_loader = dataset_loader

        for rep in range(cfg["n_repeats"]):
            seed = cfg["seed_base"] + rep * 100 + int(speed * 10)
            try:
                _, _, delay_matrix, energy_kwargs = _make_env_and_grids(
                    n_nodes, n_auvs, speed,
                    cfg["current_max"], cfg["grid_size"], seed, cfg,
                    comm_radius=cfg["comm_radius"],
                    dataset_loader=speed_loader, rep=rep)

                ga_strategy, _ = run_ga(
                    delay_matrix, n_auvs,
                    pop_size=cfg["ga_pop"], n_generations=cfg["ga_gen"],
                    lkh_runs=cfg["lkh_runs"], seed=seed)

                # GA-NDQN
                d_ndqn, _ = _run_ga_ndqn(
                    delay_matrix, n_auvs,
                    os.path.join(output_dir, "fig8", f"v{speed}_ndqn"),
                    total_steps, cfg, seed, energy_kwargs, verbose=0, use_hpo=False)
                res["GA-NDQN"][speed].append(d_ndqn)

                # GA-QRDQN
                d_qrdqn, _ = _run_ga_qrdqn(
                    delay_matrix, n_auvs,
                    os.path.join(output_dir, "fig8", f"v{speed}_qrdqn"),
                    total_steps, cfg, seed, energy_kwargs, verbose=0, use_hpo=True)
                res["GA-QRDQN"][speed].append(d_qrdqn)

                # GA-DQN (1-step)
                env_dqn = Monitor(EnvNDQN(
                    delay_matrix, n_auvs, ga_strategy, cfg["lkh_runs"],
                    **energy_kwargs))
                model_dqn = DQN(
                    "MlpPolicy", env_dqn,
                    learning_rate=1e-4, buffer_size=10_000,
                    batch_size=32, gamma=0.99,
                    target_update_interval=500,
                    exploration_fraction=0.7, exploration_final_eps=0.05,
                    learning_starts=200, train_freq=1, gradient_steps=1,
                    replay_buffer_class=NStepReplayBuffer,
                    replay_buffer_kwargs={"n_steps": 1, "gamma": 0.99},
                    policy_kwargs={"net_arch": [256, 256]},
                    verbose=0, seed=seed)
                model_dqn.learn(total_timesteps=total_steps, progress_bar=False)
                obs, _ = env_dqn.reset()
                asgn = []
                for _ in range(n_nodes):
                    act, _ = model_dqn.predict(obs, deterministic=True)
                    obs, _, done, _, _ = env_dqn.step(int(act))
                    asgn.append(int(act))
                    if done:
                        break
                for i in range(len(asgn), n_nodes):
                    asgn.append(ga_strategy[i])
                alloc = {k: [] for k in range(n_auvs)}
                for ni, ak in enumerate(asgn):
                    alloc[ak].append(ni)
                dqn_alloc = {k: v for k, v in alloc.items() if v}
                d_dqn_raw, dqn_res = _compute_all_delays(
                    delay_matrix, dqn_alloc, runs=cfg["lkh_runs"])
                _, d_dqn = _compute_combined_cost(
                    d_dqn_raw, dqn_alloc, dqn_res,
                    delay_matrix, n_auvs, energy_kwargs, cfg["lambda_energy"])
                res["GA-DQN"][speed].append(d_dqn)

                r_raw, r_alloc, r_res = _baseline_cluster(
                    delay_matrix, n_nodes, n_auvs, "kmeans", seed)
                _, d_rsom = _compute_combined_cost(
                    r_raw, r_alloc, r_res,
                    delay_matrix, n_auvs, energy_kwargs, cfg["lambda_energy"])
                res["rSOM"][speed].append(d_rsom)

                e_raw, e_alloc, e_res = _baseline_cluster(
                    delay_matrix, n_nodes, n_auvs, "greedy", seed)
                _, d_ek = _compute_combined_cost(
                    e_raw, e_alloc, e_res,
                    delay_matrix, n_auvs, energy_kwargs, cfg["lambda_energy"])
                res["Ek-means"][speed].append(d_ek)

                print(f"    [{rep+1:2d}/{cfg['n_repeats']}] "
                      f"NDQN={d_ndqn:.4f}  QRDQN={d_qrdqn:.4f}  "
                      f"DQN={d_dqn:.4f}  rSOM={d_rsom:.4f}  Ek={d_ek:.4f}")

            except Exception as e:
                print(f"    [{rep+1:2d}] ERROR: {e}")

    rows, header = [], ["auv_speed_ms"]
    for alg in alg_list:
        header += [f"{alg}_mean", f"{alg}_std"]
    for v in speed_values:
        row = [v]
        for alg in alg_list:
            vals = res[alg][v]
            row += [np.mean(vals) if vals else 0, np.std(vals) if vals else 0]
        rows.append(row)
    _save_csv(f"{output_dir}/fig8_data.csv", rows, header)

    fig, ax = plt.subplots(figsize=(8, 5))
    for alg in alg_list:
        means = [np.mean(res[alg][v]) if res[alg][v] else 0 for v in speed_values]
        stds  = [np.std(res[alg][v])  if res[alg][v] else 0 for v in speed_values]
        ax.errorbar(speed_values, means, yerr=stds,
                    color=COLORS[alg], marker=MARKERS[alg],
                    linewidth=2, markersize=8, capsize=4, label=alg)
    ax.set_xlabel("Velocity of AUV (m/s)", fontsize=12)
    ax.set_ylabel(f"Combined cost  (λ={cfg['lambda_energy']})", fontsize=12)
    ax.set_title(f"Fig 8: Performance with different AUV velocities\n"
                 f"(n_nodes={n_nodes}, n_auvs={n_auvs}, "
                 f"avg of {cfg['n_repeats']} runs)", fontsize=11)
    ax.legend(fontsize=10); ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(f"{output_dir}/fig8.png", dpi=150); plt.close()
    print(f"\n  Saved: {output_dir}/fig8.png")


# ══════════════════════════════════════════════════════════════
#  FIG 9 — Delay vs communication radius
# ══════════════════════════════════════════════════════════════

def run_fig9(cfg: dict, output_dir: str, dataset_loader=None) -> None:
    _progress("Fig 9: Collection delay vs communication radius")

    from auv_ga_ndqn import run_ga, _compute_all_delays
    from auv_ga_ndqn import UWSNTaskAllocationEnv as EnvNDQN
    from stable_baselines3 import DQN
    from stable_baselines3.common.buffers import NStepReplayBuffer
    from stable_baselines3.common.monitor import Monitor

    radius_values = [100.0, 200.0, 300.0]
    n_nodes       = cfg["n_nodes"]
    n_auvs        = cfg["n_auvs"]
    total_steps   = cfg["total_steps"]
    alg_list      = ["GA-NDQN", "GA-QRDQN", "GA-DQN", "rSOM", "Ek-means"]

    res = {alg: {r: [] for r in radius_values} for alg in alg_list}

    for radius in radius_values:
        print(f"\n  comm_radius={radius:.0f}m  ({cfg['n_repeats']} runs):")

        for rep in range(cfg["n_repeats"]):
            seed = cfg["seed_base"] + rep * 100 + int(radius)
            try:
                _, _, delay_matrix_raw, energy_kwargs = _make_env_and_grids(
                    n_nodes, n_auvs, cfg["auv_speed"],
                    cfg["current_max"], cfg["grid_size"], seed, cfg,
                    comm_radius=radius,
                    dataset_loader=dataset_loader, rep=rep)

                scale        = max(0.1, 1.0 - (radius - 100.0) / 1000.0)
                delay_matrix = delay_matrix_raw * scale

                ga_strategy, _ = run_ga(
                    delay_matrix, n_auvs,
                    pop_size=cfg["ga_pop"], n_generations=cfg["ga_gen"],
                    lkh_runs=cfg["lkh_runs"], seed=seed)

                # GA-NDQN
                d_ndqn, _ = _run_ga_ndqn(
                    delay_matrix, n_auvs,
                    os.path.join(output_dir, "fig9", f"r{int(radius)}_ndqn"),
                    total_steps, cfg, seed, energy_kwargs, verbose=0, use_hpo=False)
                res["GA-NDQN"][radius].append(d_ndqn)

                # GA-QRDQN
                d_qrdqn, _ = _run_ga_qrdqn(
                    delay_matrix, n_auvs,
                    os.path.join(output_dir, "fig9", f"r{int(radius)}_qrdqn"),
                    total_steps, cfg, seed, energy_kwargs, verbose=0, use_hpo=True)
                res["GA-QRDQN"][radius].append(d_qrdqn)

                # GA-DQN (1-step)
                env_dqn = Monitor(EnvNDQN(
                    delay_matrix, n_auvs, ga_strategy, cfg["lkh_runs"],
                    **energy_kwargs))
                model_dqn = DQN(
                    "MlpPolicy", env_dqn,
                    learning_rate=1e-4, buffer_size=10_000,
                    batch_size=32, gamma=0.99,
                    target_update_interval=500,
                    exploration_fraction=0.7, exploration_final_eps=0.05,
                    learning_starts=200, train_freq=1, gradient_steps=1,
                    replay_buffer_class=NStepReplayBuffer,
                    replay_buffer_kwargs={"n_steps": 1, "gamma": 0.99},
                    policy_kwargs={"net_arch": [256, 256]},
                    verbose=0, seed=seed)
                model_dqn.learn(total_timesteps=total_steps, progress_bar=False)
                obs, _ = env_dqn.reset()
                asgn = []
                for _ in range(n_nodes):
                    act, _ = model_dqn.predict(obs, deterministic=True)
                    obs, _, done, _, _ = env_dqn.step(int(act))
                    asgn.append(int(act))
                    if done:
                        break
                for i in range(len(asgn), n_nodes):
                    asgn.append(ga_strategy[i])
                alloc = {k: [] for k in range(n_auvs)}
                for ni, ak in enumerate(asgn):
                    alloc[ak].append(ni)
                dqn_alloc = {k: v for k, v in alloc.items() if v}
                d_dqn_raw, dqn_res = _compute_all_delays(
                    delay_matrix, dqn_alloc, runs=cfg["lkh_runs"])
                _, d_dqn = _compute_combined_cost(
                    d_dqn_raw, dqn_alloc, dqn_res,
                    delay_matrix, n_auvs, energy_kwargs, cfg["lambda_energy"])
                res["GA-DQN"][radius].append(d_dqn)

                r_raw, r_alloc, r_res = _baseline_cluster(
                    delay_matrix, n_nodes, n_auvs, "kmeans", seed)
                _, d_rsom = _compute_combined_cost(
                    r_raw, r_alloc, r_res,
                    delay_matrix, n_auvs, energy_kwargs, cfg["lambda_energy"])
                res["rSOM"][radius].append(d_rsom)

                e_raw, e_alloc, e_res = _baseline_cluster(
                    delay_matrix, n_nodes, n_auvs, "greedy", seed)
                _, d_ek = _compute_combined_cost(
                    e_raw, e_alloc, e_res,
                    delay_matrix, n_auvs, energy_kwargs, cfg["lambda_energy"])
                res["Ek-means"][radius].append(d_ek)

                print(f"    [{rep+1:2d}/{cfg['n_repeats']}] "
                      f"NDQN={d_ndqn:.4f}  QRDQN={d_qrdqn:.4f}  "
                      f"DQN={d_dqn:.4f}  rSOM={d_rsom:.4f}  Ek={d_ek:.4f}")

            except Exception as e:
                print(f"    [{rep+1:2d}] ERROR: {e}")

    rows, header = [], ["comm_radius_m"]
    for alg in alg_list:
        header += [f"{alg}_mean", f"{alg}_std"]
    for r in radius_values:
        row = [r]
        for alg in alg_list:
            vals = res[alg][r]
            row += [np.mean(vals) if vals else 0, np.std(vals) if vals else 0]
        rows.append(row)
    _save_csv(f"{output_dir}/fig9_data.csv", rows, header)

    fig, ax = plt.subplots(figsize=(8, 5))
    for alg in alg_list:
        means = [np.mean(res[alg][r]) if res[alg][r] else 0 for r in radius_values]
        stds  = [np.std(res[alg][r])  if res[alg][r] else 0 for r in radius_values]
        ax.errorbar(radius_values, means, yerr=stds,
                    color=COLORS[alg], marker=MARKERS[alg],
                    linewidth=2, markersize=8, capsize=4, label=alg)
    ax.set_xlabel("Communication radius of sensor nodes (m)", fontsize=12)
    ax.set_ylabel(f"Combined cost  (λ={cfg['lambda_energy']})", fontsize=12)
    ax.set_title(f"Fig 9: Performance with different communication radii\n"
                 f"(n_nodes={n_nodes}, n_auvs={n_auvs}, "
                 f"avg of {cfg['n_repeats']} runs)", fontsize=11)
    ax.xaxis.set_major_locator(ticker.MultipleLocator(50))
    ax.legend(fontsize=10); ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(f"{output_dir}/fig9.png", dpi=150); plt.close()
    print(f"\n  Saved: {output_dir}/fig9.png")


# ══════════════════════════════════════════════════════════════
#  MAIN
# ══════════════════════════════════════════════════════════════

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Tái tạo Fig 3-6, 8-9 từ bài báo GA-NDQN / GA-QRDQN hoặc chạy Massive Dataset Experiments")
    parser.add_argument("--experiment",        type=str,   default="standard",
                        choices=["standard", "massive_all_algorithms"],
                        help="Loại experiment: 'standard' (fig3-9) hoặc 'massive_all_algorithms' (5 algorithms on massive data)")
    parser.add_argument("--fig",               type=str,   default="fig6",
                        choices=["fig3","fig4","fig5","fig6","fig8","fig9","all"],
                        help="Biểu đồ cần chạy (mặc định: fig6, chỉ dùng khi --experiment=standard)")
    parser.add_argument("--dataset_dir",       type=str,   default="../dataset",
                        help="Dataset directory cho standard experiments")
    parser.add_argument("--fig4_dataset_dir",  type=str,   default=None)
    parser.add_argument("--n_repeats",         type=int,   default=CFG["n_repeats"])
    parser.add_argument("--total_steps",       type=int,   default=CFG["total_steps"])
    parser.add_argument("--n_hpo_trials",      type=int,   default=CFG["n_hpo_trials"])
    parser.add_argument("--output_dir",        type=str,   default=CFG["output_dir"])
    parser.add_argument("--n_nodes",           type=int,   default=CFG["n_nodes"])
    parser.add_argument("--n_auvs",            type=int,   default=CFG["n_auvs"])
    parser.add_argument("--lambda_energy",     type=float, default=CFG["lambda_energy"],
                        help="Trọng số năng lượng trong reward (mặc định: 0.5)")
    parser.add_argument("--verbose",           type=int,   default=0,
                        help="Verbosity level (0-2)")
    args = parser.parse_args()

    cfg = dict(CFG)
    cfg["n_repeats"]        = args.n_repeats
    cfg["total_steps"]      = args.total_steps
    cfg["n_hpo_trials"]     = args.n_hpo_trials
    cfg["n_nodes"]          = args.n_nodes
    cfg["n_auvs"]           = args.n_auvs
    cfg["lambda_energy"]    = args.lambda_energy
    cfg["fig4_dataset_dir"] = args.fig4_dataset_dir
    cfg["verbose"]          = args.verbose

    os.makedirs(args.output_dir, exist_ok=True)

    print("═" * 80)
    print(f"  run_experiment.py — Experiment Type: {args.experiment.upper()}")
    print("═" * 80)
    print(f"  output_dir       : {args.output_dir}")
    print(f"  total_steps      : {cfg['total_steps']}")
    print(f"  n_repeats        : {cfg['n_repeats']}")
    print(f"  verbose          : {args.verbose}")

    # ── MASSIVE DATASET EXPERIMENT ──
    if args.experiment == "massive_all_algorithms":
        print(f"\n  Experiment: Train all algorithms on massive datasets")
        print(f"  Algorithms: {', '.join(cfg['algorithms'])}")
        print(f"  Reward metric: {cfg.get('reward_metric', 'max_energy')}")
        print(f"\n  Massive Dataset Parameters:")
        print(f"    - Nodes per scenario: {cfg.get('massive_n_nodes', 60)}")
        print(f"    - Scenarios per config: {cfg.get('massive_n_scenarios', 10)}")
        print(f"    - Grid size: {cfg.get('massive_grid_size', 200.0)} m")
        print(f"    - AUV speed: {cfg.get('massive_auv_speed', 2.5)} m/s")
        print(f"    - Current max: {cfg.get('massive_current_max', 0.6)} m/s")
        print(f"    - Training steps: {cfg.get('massive_total_steps', 10_000)}")
        print("=" * 80)

        try:
            run_massive_all_algorithms(cfg)
        except Exception as e:
            print(f"\n  [ERROR] Massive experiment failed: {e}")
            traceback.print_exc()

    # ── STANDARD FIGURE EXPERIMENTS ──
    else:
        dataset_loader = None
        if args.dataset_dir:
            if not os.path.isdir(args.dataset_dir):
                print(f"  [WARN] dataset_dir '{args.dataset_dir}' không tồn tại → sinh ngẫu nhiên.")
            else:
                try:
                    dataset_loader = ScenarioLoader(args.dataset_dir)
                    summary = dataset_loader.summary()
                    print(f"  Dataset: '{args.dataset_dir}' — {len(dataset_loader)} scenarios")
                    print(f"  n_nodes : {summary.get('n_nodes_values', '?')}")
                    print(f"  n_auvs  : {summary.get('n_auvs_values', '?')}")
                except FileNotFoundError:
                    print(f"  [WARN] Không tìm thấy index.json tại '{args.dataset_dir}' "
                          f"→ sinh ngẫu nhiên (fallback). Hãy chạy generate_dataset.py trước.")
        else:
            print("  dataset_dir không được truyền → sinh ngẫu nhiên (fallback).")

        if args.fig4_dataset_dir:
            if not os.path.isdir(args.fig4_dataset_dir):
                print(f"  [WARN] fig4_dataset_dir '{args.fig4_dataset_dir}' không tồn tại → sẽ dùng --dataset_dir hoặc fallback.")
                cfg["fig4_dataset_dir"] = None
            else:
                node_values   = [5, 8, 12, 16, 20]
                found_subdirs = [n for n in node_values
                                 if os.path.exists(os.path.join(
                                     args.fig4_dataset_dir, f"n{n}", "index.json"))]
                missing = [n for n in node_values if n not in found_subdirs]
                print(f"  fig4_dataset_dir: '{args.fig4_dataset_dir}'")
                print(f"  Thư mục con tìm thấy: {[f'n{n}' for n in found_subdirs]}")
                if missing:
                    print(f"  [WARN] Thiếu: {[f'n{n}' for n in missing]} → dùng --dataset_dir hoặc fallback.")

        print(f"  fig              : {args.fig}")
        print(f"  lambda_energy    : {cfg['lambda_energy']}")

        with open(f"{args.output_dir}/experiment_config.json", "w") as f:
            json.dump({**cfg,
                       "dataset_dir":      args.dataset_dir,
                       "fig4_dataset_dir": args.fig4_dataset_dir}, f, indent=2)

        print("=" * 80)

        figs = ["fig3","fig4","fig5","fig6","fig8","fig9"] \
               if args.fig == "all" else [args.fig]

        for fig in figs:
            try:
                if   fig == "fig3": run_fig3(cfg, args.output_dir, dataset_loader)
                elif fig == "fig4": run_fig4(cfg, args.output_dir, dataset_loader)
                elif fig == "fig5": run_fig5(cfg, args.output_dir, dataset_loader)
                elif fig == "fig6": run_fig6(cfg, args.output_dir, dataset_loader)
                elif fig == "fig8": run_fig8(cfg, args.output_dir, dataset_loader)
                elif fig == "fig9": run_fig9(cfg, args.output_dir, dataset_loader)
            except Exception as e:
                print(f"\n  [ERROR] {fig}: {e}")
                traceback.print_exc()

    print(f"\n{'═'*80}")
    print(f"  ✓ Hoàn thành! Kết quả lưu tại: {os.path.abspath(args.output_dir)}")
    if args.experiment == "massive_all_algorithms":
        print(f"  CSV  : {args.output_dir}/train_on_different_auv_massive_results.csv")
    else:
        print(f"  CSV  : {args.output_dir}/fig*_data.csv")
        print(f"  Ảnh  : {args.output_dir}/fig*.png")
    print(f"{'═'*80}")
