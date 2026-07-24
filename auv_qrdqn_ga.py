import os
import sys
import json
import random
import warnings
import numpy as np
warnings.filterwarnings("ignore")

# import environment
import gymnasium as gym
from gymnasium import spaces

#import model automatic finetuning - optuna
import optuna
from optuna.samplers import TPESampler
from optuna.pruners import MedianPruner
optuna.logging.set_verbosity(optuna.logging.WARNING)

#import library model
from sb3_contrib import QRDQN
from stable_baselines3.common.buffers import NStepReplayBuffer


#import evaluation method
from stable_baselines3.common.callbacks import (
    BaseCallback, EvalCallback, CheckpointCallback, CallbackList
)
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.logger import configure

#Gymnasium class for UWSNs definition
#------------------------------------------------------------------------------------------
class UWSNTaskAllocationEnv(gym.Env):
    
    metadata = {"render_modes": []}

    def __init__(self,
                 delay_matrix: np.ndarray,
                 n_auvs: int,
                 ga_strategy,           # list[int] hoặc list[list[int]] (pool)
                 lkh_runs: int = 5,
                 lambda_energy: float = 0.5,
                 auv_speed: float = 1.5,
                 alpha: float = 0.5,
                 beta: float = 20.0,
                 p_hover: float = 10.0,
                 p_comm: float = 5.0,
                 t_collect: float = 30.0,
                 data_sizes: np.ndarray = None,
                 bandwidth: float = 1e3,
                 lkh_compute_interval: int = 5):
        super().__init__()
        self.delay_matrix  = delay_matrix.astype(np.float64)
        self.n_nodes       = delay_matrix.shape[0]
        self.n_auvs        = n_auvs
        self.lkh_runs      = lkh_runs
        self.lkh_compute_interval = lkh_compute_interval

        if ga_strategy and isinstance(ga_strategy[0], (list, tuple)):
            self.ga_pool = [list(s) for s in ga_strategy]   # already a pool
        else:
            self.ga_pool = [list(ga_strategy)]               # single → wrap
        self.ga_strategy       = self.ga_pool[0]            # best strategy (compat)
        self._current_strategy = self.ga_pool[0]            # active per episode
        self._delay_max    = float(np.max(delay_matrix) * n_auvs + 1e-9)

        # LKH Caching & Hybrid approach
        self._lkh_cache = {}  # Cache: allocation_key → (delay, results, energy)
        self._cache_hits = 0
        self._cache_misses = 0
        self._last_lkh_delay = 0.0
        self._last_lkh_energy = 0.0
        self._last_lkh_results = {}

        self.lambda_energy = lambda_energy
        self._p_move       = alpha * (auv_speed ** 3) + beta
        self._p_hover      = p_hover
        self._p_comm       = p_comm
        self._t_collect    = t_collect
        self._bandwidth    = bandwidth
        self._data_sizes   = (np.ones(self.n_nodes, dtype=np.float64) * 10_000.0
                              if data_sizes is None
                              else np.asarray(data_sizes, dtype=np.float64))

        # energy_max: worst case — one AUV visits all nodes with max delay per hop
        t_travel_wc      = float((self.n_nodes - 1) * np.max(delay_matrix))
        t_hover_wc       = float(self.n_nodes * t_collect)
        t_comm_wc        = float(np.sum(self._data_sizes) / bandwidth)
        self._energy_max = (self._p_move * t_travel_wc
                           + p_hover * t_hover_wc
                           + p_comm  * t_comm_wc + 1e-9)

        obs_dim = self.n_nodes * self.n_auvs + self.n_auvs + self.n_nodes
        self.observation_space = spaces.Box(
            low=0.0, high=1.0, shape=(obs_dim,), dtype=np.float32)
        self.action_space = spaces.Discrete(self.n_auvs)

        self._assignment = None
        self._auv_load   = None
        self._step_idx   = 0

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self._assignment = [-1] * self.n_nodes
        self._auv_load   = [0]  * self.n_auvs
        self._step_idx   = 0
        self._last_lkh_delay = 0.0
        self._last_lkh_energy = 0.0
        self._last_lkh_results = {}
        # Use deterministic best strategy (ga_pool[0]) for stable training
        self._current_strategy = self.ga_pool[0]
        return self._get_obs(), {}

    def step(self, action: int):
        self._assignment[self._step_idx] = int(action)
        self._auv_load[int(action)]     += 1
        self._step_idx += 1
        terminated = (self._step_idx == self.n_nodes)

        full = self._assignment.copy()
        for i in range(self._step_idx, self.n_nodes):
            full[i] = self._current_strategy[i]

        allocation = self._to_allocation(full)

        # ── HYBRID APPROACH: Compute LKH every K steps ──
        should_compute_lkh = (self._step_idx % self.lkh_compute_interval == 0) or terminated

        if should_compute_lkh:
            # Generate cache key from allocation
            cache_key = self._make_cache_key(allocation)

            # Check cache first
            if cache_key in self._lkh_cache:
                col_delay, results, energy_phi = self._lkh_cache[cache_key]
                self._cache_hits += 1
            else:
                # Compute LKH and cache result
                col_delay, results = _compute_all_delays(
                    self.delay_matrix, allocation, runs=self.lkh_runs)

                energy_phi = 0.0
                for auv_k, nodes_k in allocation.items():
                    t_travel = results[auv_k]["path_delay"]
                    t_hover  = len(nodes_k) * self._t_collect
                    t_comm   = float(np.sum(self._data_sizes[nodes_k])) / self._bandwidth
                    E_k = self._p_move * t_travel + self._p_hover * t_hover + self._p_comm * t_comm
                    if E_k > energy_phi:
                        energy_phi = E_k

                self._lkh_cache[cache_key] = (col_delay, results, energy_phi)
                self._cache_misses += 1

            # Store for carry-forward
            self._last_lkh_delay = col_delay
            self._last_lkh_energy = energy_phi
            self._last_lkh_results = results
        else:
            # Use last computed values (carry forward from previous LKH step)
            col_delay = self._last_lkh_delay
            energy_phi = self._last_lkh_energy
            results = self._last_lkh_results

        # Non-normalized energy reward (total energy in Joules)
        reward = -energy_phi

        obs  = self._get_obs(full)
        cache_hit_rate = (self._cache_hits / max(1, self._cache_hits + self._cache_misses))
        info = {"collection_delay": col_delay, "energy_phi": energy_phi,
                "step": self._step_idx, "cache_hit_rate": cache_hit_rate,
                "lkh_computed": should_compute_lkh}
        return obs, reward, terminated, False, info

    def _get_obs(self, assignment=None) -> np.ndarray:
        if assignment is None:
            assignment = self._assignment
        state = np.zeros((self.n_nodes, self.n_auvs), dtype=np.float32)
        for i, k in enumerate(assignment):
            if k >= 0:
                state[i, k] = 1.0
        load   = np.array(self._auv_load, dtype=np.float32) / max(self.n_nodes, 1)
        oh     = np.zeros(self.n_nodes, dtype=np.float32)
        if self._step_idx < self.n_nodes:
            oh[self._step_idx] = 1.0
        return np.concatenate([state.flatten(), load, oh])

    def _to_allocation(self, assignment: list) -> dict:
        alloc = {k: [] for k in range(self.n_auvs)}
        for node_i, auv_k in enumerate(assignment):
            alloc[auv_k].append(node_i)
        return {k: v for k, v in alloc.items() if v}

    def _make_cache_key(self, allocation: dict) -> tuple:
        """Generate hashable cache key from allocation dict."""
        items = []
        for auv_id in sorted(allocation.keys()):
            items.append((auv_id, tuple(sorted(allocation[auv_id]))))
        return tuple(items)

    def get_cache_stats(self) -> dict:
        """Return cache performance statistics."""
        total = self._cache_hits + self._cache_misses
        hit_rate = self._cache_hits / max(1, total) if total > 0 else 0.0
        return {
            "cache_size": len(self._lkh_cache),
            "cache_hits": self._cache_hits,
            "cache_misses": self._cache_misses,
            "hit_rate": hit_rate,
            "memory_mb": len(self._lkh_cache) * 0.001  # rough estimate
        }
#------------------------------------------------------------------------------------------
#LKH Wrapper: compute trade-off delay
#------------------------------------------------------------------------------------------
def _compute_path_single(delay_matrix: np.ndarray,
                          nodes: list,
                          runs: int = 5) -> tuple[float, list]:
    """Tính path delay tối ưu cho 1 AUV dùng elkai (LKH)."""
    import elkai
    n = len(nodes)
    if n == 0:
        return 0.0, []
    if n == 1:
        return 0.0, list(nodes)
    if n == 2:
        i, j = nodes
        d_ij, d_ji = delay_matrix[i, j], delay_matrix[j, i]
        return (d_ij, [i, j]) if d_ij <= d_ji else (d_ji, [j, i])

    idx     = np.array(nodes, dtype=int)
    sub_int = np.round(delay_matrix[np.ix_(idx, idx)] * 10).astype(int)
    np.fill_diagonal(sub_int, 0)

    tour = elkai.DistanceMatrix(sub_int.tolist()).solve_tsp(runs=runs)
    if len(tour) > 1 and tour[0] == tour[-1]:
        tour = tour[:-1]

    visit = [nodes[i] for i in tour]
    delay = sum(delay_matrix[visit[k], visit[k + 1]]
                for k in range(len(visit) - 1))
    return delay, visit


def _compute_all_delays(delay_matrix: np.ndarray,
                         allocation: dict,
                         runs: int = 5) -> tuple[float, dict]:
    """collection_delay = max_k(path_delay^k)  — công thức (9)."""
    results  = {}
    col_max  = 0.0
    for auv_id, nodes in allocation.items():
        pd, order = _compute_path_single(delay_matrix, nodes, runs)
        results[auv_id] = {"path_delay": pd, "visit_order": order}
        col_max = max(col_max, pd)
    return col_max, results

def run_ga(delay_matrix: np.ndarray,
           n_auvs: int,
           pop_size: int = 30,
           n_generations: int = 50,
           crossover_rate: float = 0.8,
           mutation_rate: float = 0.1,
           lkh_runs: int = 5,
           seed: int = 0,
           top_k: int = 5) -> tuple[list, float]:
    
    rng     = random.Random(seed)
    n_nodes = delay_matrix.shape[0]

    # Hall-of-fame: tuple(chromo) → fitness, deduplication tự động qua dict key
    hof: dict = {}

    def _hof_update(c: list, f: float) -> None:
        key = tuple(c)
        if key not in hof or hof[key] < f:
            hof[key] = f

    def rand_chromo():
        return [rng.randint(0, n_auvs - 1) for _ in range(n_nodes)]

    def fitness(c):
        alloc = {}
        for i, k in enumerate(c):
            alloc.setdefault(k, []).append(i)
        d, _ = _compute_all_delays(delay_matrix,
                                   {k: v for k, v in alloc.items() if v},
                                   runs=lkh_runs)
        return -d

    def select(pop, fits):
        idxs = rng.sample(range(len(pop)), 3)
        return pop[max(idxs, key=lambda i: fits[i])][:]

    def cross(p1, p2):
        if rng.random() > crossover_rate:
            return p1[:], p2[:]
        pt = rng.randint(1, n_nodes - 1)
        return p1[:pt] + p2[pt:], p2[:pt] + p1[pt:]

    def mutate(c):
        return [rng.randint(0, n_auvs - 1) if rng.random() < mutation_rate
                else g for g in c]

    pop   = [rand_chromo() for _ in range(pop_size)]
    fits  = [fitness(c) for c in pop]
    bi    = max(range(pop_size), key=lambda i: fits[i])
    best  = pop[bi][:];  best_f = fits[bi]

    for c, f in zip(pop, fits):
        _hof_update(c, f)

    for _ in range(n_generations):
        new = [best[:]]
        while len(new) < pop_size:
            c1, c2 = cross(select(pop, fits), select(pop, fits))
            new.extend([mutate(c1), mutate(c2)])
        pop  = new[:pop_size]
        fits = [fitness(c) for c in pop]
        bi   = max(range(pop_size), key=lambda i: fits[i])
        if fits[bi] > best_f:
            best_f = fits[bi];  best = pop[bi][:]
        for c, f in zip(pop, fits):
            _hof_update(c, f)

    sorted_hof = sorted(hof.items(), key=lambda x: x[1], reverse=True)
    top_k_pool = [list(c) for c, _ in sorted_hof[:max(1, top_k)]]
    return top_k_pool, -sorted_hof[0][1]
#------------------------------------------------------------------------------------------

class GA_QRDQNMetricsCallback(BaseCallback):
    

    def __init__(self, verbose: int = 0):
        super().__init__(verbose)
        self.episode_delays  = []
        self.episode_costs   = []   # combined cost
        self.episode_rewards = []
        self.cache_hit_rates = []
        self._ep_reward      = 0.0
        self.episode_count   = 0

    def _on_step(self) -> bool:
        reward = self.locals.get("rewards", [0.0])[0]
        self._ep_reward += float(reward)
        done = self.locals.get("dones", [False])[0]

        if done:
            info   = self.locals.get("infos", [{}])[0]
            delay  = info.get("collection_delay", 0.0)
            energy = info.get("energy_phi", 0.0)

            try:
                # Non-normalized energy cost (Joules)
                cost = energy
            except Exception:
                cost = energy

            self.episode_delays.append(delay)
            self.episode_costs.append(cost)
            self.episode_rewards.append(self._ep_reward)
            self.episode_count += 1
            self._ep_reward = 0.0

            # Record cache hit rate if available
            cache_hit_rate = info.get("cache_hit_rate", 0.0)
            self.cache_hit_rates.append(cache_hit_rate)

            self.logger.record("custom/collection_delay",   delay)
            self.logger.record("custom/energy_phi",         energy)
            self.logger.record("custom/energy_cost",        cost)
            self.logger.record("custom/cache_hit_rate",     cache_hit_rate)
            self.logger.record("custom/episode_reward",     self.episode_rewards[-1])
            self.logger.record("custom/epsilon",            self.model.exploration_rate)
            self.logger.record("custom/episode",            self.episode_count)
            self.logger.dump(self.num_timesteps)

            if self.verbose >= 1 and self.episode_count % 100 == 0:
                avg = np.mean(self.episode_costs[-50:])
                print(f"  Ep {self.episode_count:>5} | "
                      f"delay={delay:7.1f}s | cost={cost:.4f} | avg50={avg:.4f} | "
                      f"ε={self.model.exploration_rate:.3f}")
        return True

class OptunaReportCallback(BaseCallback):
    

    def __init__(self, trial: optuna.Trial,
                 report_freq: int = 500,
                 verbose: int = 0):
        super().__init__(verbose)
        self.trial       = trial
        self.report_freq = report_freq
        self._costs      = []   # combined cost — dùng để report Optuna
        self._delays     = []   # raw delay — giữ cho backward compat
        self._ep_count   = 0

    def _on_step(self) -> bool:
        done = self.locals.get("dones", [False])[0]
        if done:
            info   = self.locals.get("infos", [{}])[0]
            delay  = info.get("collection_delay", float("inf"))
            energy = info.get("energy_phi", 0.0)
            try:
                # Non-normalized energy cost (Joules)
                cost = energy
            except Exception:
                cost = energy
            self._delays.append(delay)
            self._costs.append(cost)
            self._ep_count += 1

        if self.num_timesteps % self.report_freq == 0 and self._costs:
            val = float(np.mean(self._costs[-30:]))
            self.trial.report(val, self.num_timesteps)
            if self.trial.should_prune():
                raise optuna.exceptions.TrialPruned()
        return True
    
#Optuna HPO definition
def _build_model(trial: optuna.Trial,
                 env: gym.Env,
                 log_dir: str,
                 seed: int) -> tuple[QRDQN, dict]:
    
    lr      = trial.suggest_float("learning_rate", 1e-5, 1e-3, log=True)
    bs      = trial.suggest_categorical("batch_size", [16, 32, 64, 128])
    n_steps = trial.suggest_int("n_steps", 2, 5)
    gamma   = trial.suggest_float("gamma", 0.95, 0.9999)
    tui     = trial.suggest_int("target_update_interval", 100, 1000, step=100)
    arch    = trial.suggest_categorical(
        "net_arch", ["64-64", "128-128", "256-256", "256-128-64"])
    exp_f   = trial.suggest_float("exploration_fraction", 0.4, 0.9)
    exp_e   = trial.suggest_float("exploration_final_eps", 0.01, 0.1)
    n_quantiles = trial.suggest_categorical("n_quantiles", [25, 50, 100, 200])

    net_map = {
        "64-64":      [64,  64],
        "128-128":    [128, 128],
        "256-256":    [256, 256],
        "256-128-64": [256, 128, 64],
    }

    hparams = {
        "learning_rate":          lr,
        "batch_size":             bs,
        "n_steps":                n_steps,
        "gamma":                  gamma,
        "target_update_interval": tui,
        "net_arch":               arch,
        "exploration_fraction":   exp_f,
        "exploration_final_eps":  exp_e,
        "n_quantiles": n_quantiles
    }

    model = QRDQN(
        policy                 = "MlpPolicy",
        env                    = env,
        learning_rate          = lr,
        buffer_size            = 50_000,
        batch_size             = bs,
        gamma                  = gamma,
        target_update_interval = tui,
        exploration_fraction   = exp_f,
        exploration_initial_eps= 1.0,
        exploration_final_eps  = exp_e,
        learning_starts        = 200,
        train_freq             = 1,
        gradient_steps         = 1,
        replay_buffer_class    = NStepReplayBuffer,
        replay_buffer_kwargs   = {"n_steps": n_steps, "gamma": gamma},
        policy_kwargs          = {"net_arch": net_map[arch], "n_quantiles": n_quantiles},
        tensorboard_log        = log_dir,
        device                 = "cuda",
        verbose                = 0,
        seed                   = seed,
    )
    return model, hparams

def run_hpo(delay_matrix: np.ndarray,
            n_auvs: int,
            ga_strategy: list,
            lkh_runs: int = 5,
            n_trials: int = 10,
            hpo_timesteps: int = 2_000,
            output_dir: str = "../result/qrdqn_logs",
            seed: int = 42,
            verbose: int = 1,
            energy_kwargs: dict = None) -> dict:
   
    optuna_dir = os.path.join(output_dir, "optuna")
    os.makedirs(optuna_dir, exist_ok=True)
    db_path    = os.path.join(optuna_dir, "study.db")

    _energy = energy_kwargs or {}

    def objective(trial: optuna.Trial) -> float:
        env_trial = Monitor(UWSNTaskAllocationEnv(
            delay_matrix, n_auvs, ga_strategy, lkh_runs, **_energy))

        tb_dir = os.path.join(output_dir, "tensorboard", f"trial_{trial.number}")
        model, _ = _build_model(trial, env_trial, tb_dir, seed)

        report_cb = OptunaReportCallback(trial, report_freq=500, verbose=0)
        try:
            model.learn(total_timesteps=hpo_timesteps,
                        callback=report_cb, progress_bar=False)
        except optuna.exceptions.TrialPruned:
            raise

        costs = report_cb._costs
        return float(np.mean(costs[-30:])) if costs else float("inf")

    storage = f"sqlite:///{db_path}"
    study   = optuna.create_study(
        study_name    = "ga_qrdqn_hpo",
        storage       = storage,
        direction     = "minimize",
        sampler       = TPESampler(seed=seed),
        pruner        = MedianPruner(n_startup_trials=3, n_warmup_steps=500),
        load_if_exists= True,
    )

    if verbose:
        print(f"  Optuna HPO: {n_trials} trials × {hpo_timesteps} bước/trial")
        print(f"  Study DB: {db_path}")

    study.optimize(objective, n_trials=n_trials, show_progress_bar=False)

    best_params = study.best_params
    best_value  = study.best_value

    # Lưu best params ra JSON
    params_path = os.path.join(optuna_dir, "best_params.json")
    with open(params_path, "w") as f:
        json.dump({"best_params": best_params, "best_delay": best_value}, f, indent=2)

    if verbose:
        print(f"\n  HPO hoàn thành!")
        print(f"  Best delay  : {best_value:.1f}s")
        print(f"  Best params : {best_params}")
        print(f"  Đã lưu     : {params_path}")

    return best_params


class GA_QRDQNAlgorithm:
    
    def __init__(self,
                 delay_matrix: np.ndarray,
                 n_auvs: int,
                 output_dir: str = "../result/qrdqn_logs",
                 use_hpo: bool = True,
                 n_hpo_trials: int = 10,
                 hpo_timesteps: int = 2_000,
                 checkpoint_freq: int = 5_000,
                 eval_freq: int = 500,
                 n_eval_episodes: int = 10,
                 ga_pop_size: int = 20,
                 ga_generations: int = 30,
                 ga_top_k: int = 5,
                 lkh_runs: int = 5,
                 seed: int = 42,
                 verbose: int = 1,
                 energy_kwargs: dict = None,
                 ga_strategy: list = None,
                 ga_delay: float = None,
                 **qrdqn_kwargs):

        self.delay_matrix    = delay_matrix
        self.n_auvs          = n_auvs
        self.n_nodes         = delay_matrix.shape[0]
        self.output_dir      = output_dir
        self.lkh_runs        = lkh_runs
        self.seed            = seed
        self.verbose         = verbose
        self.best_strategy   = None
        self.best_delay      = float("inf")
        self.best_params     = {}

        # Tạo cấu trúc thư mục
        self._tb_dir          = os.path.join(output_dir, "tensorboard")
        self._best_model_dir  = os.path.join(output_dir, "best_model")
        self._ckpt_dir        = os.path.join(output_dir, "checkpoints")
        for d in [self._tb_dir, self._best_model_dir, self._ckpt_dir]:
            os.makedirs(d, exist_ok=True)

       
        if verbose:
            print("═" * 64)
            print("  GA-QRDQN | Multi-AUV Task Allocation in UWSNs")
            print("═" * 64)
            print(f"\nBước 1 — GA: sinh φ₀ "
                  f"({ga_pop_size} cá thể × {ga_generations} thế hệ)...")

        # Use pre-computed GA if provided (cache hit), otherwise compute
        if ga_strategy is not None and ga_delay is not None:
            self.ga_strategy = [int(x) for x in ga_strategy]
            self.ga_pool = [self.ga_strategy]  # Single strategy as pool
            if verbose:
                print(f"  [GA cache HIT] Using pre-computed strategy")
        else:
            self.ga_pool, ga_delay = run_ga(
                delay_matrix, n_auvs,
                pop_size=ga_pop_size, n_generations=ga_generations,
                lkh_runs=lkh_runs, seed=seed, top_k=ga_top_k)
            # Convert pool to pure Python ints (avoid numpy int issues)
            self.ga_pool = [[int(x) for x in chromo] for chromo in self.ga_pool]
            self.ga_strategy = self.ga_pool[0]   # best single strategy (backward compat)

        if verbose:
            alloc = {k: [i for i, a in enumerate(self.ga_strategy) if a == k]
                     for k in range(n_auvs)}
            print(f"  φ₀ delay  : {ga_delay:.1f}s")
            print(f"  Pool size : {len(self.ga_pool)} chiến lược")
            print(f"  Phân bổ GA: {alloc}")

        self._energy_kwargs = energy_kwargs or {}


        if use_hpo:
            if verbose:
                print(f"\nBước 2 — Optuna HPO: {n_hpo_trials} trials...")
            # Fix 1: Pass single best GA strategy (like NDQN does), not the pool
            self.best_params = run_hpo(
                delay_matrix, n_auvs, self.ga_strategy,
                lkh_runs=lkh_runs,
                n_trials=n_hpo_trials,
                hpo_timesteps=hpo_timesteps,
                output_dir=output_dir,
                seed=seed,
                verbose=verbose,
                energy_kwargs=self._energy_kwargs,
            )
        else:
           
            self.best_params = {
                "learning_rate":          qrdqn_kwargs.get("learning_rate", 1e-4),
                "batch_size":             qrdqn_kwargs.get("batch_size", 32),
                "n_steps":                qrdqn_kwargs.get("n_steps", 3),
                "gamma":                  qrdqn_kwargs.get("gamma", 0.99),
                "target_update_interval": qrdqn_kwargs.get("target_update_interval", 500),
                "net_arch":               qrdqn_kwargs.get("net_arch", "256-256"),
                "exploration_fraction":   qrdqn_kwargs.get("exploration_fraction", 0.7),
                "exploration_final_eps":  qrdqn_kwargs.get("exploration_final_eps", 0.05),
                "n_quantiles": qrdqn_kwargs.get("n_quantiles", 200  ),

            }
            if verbose:
                print(f"\nBước 2 — HPO bỏ qua, dùng params: {self.best_params}")

        
        self.env = Monitor(UWSNTaskAllocationEnv(
            delay_matrix, n_auvs, self.ga_strategy, lkh_runs,
            **self._energy_kwargs))
        self.eval_env = Monitor(UWSNTaskAllocationEnv(
            delay_matrix, n_auvs, self.ga_strategy, lkh_runs,
            **self._energy_kwargs))

        net_map = {
            "64-64":      [64,  64],
            "128-128":    [128, 128],
            "256-256":    [256, 256],
            "256-128-64": [256, 128, 64],
        }
        arch_key    = self.best_params.get("net_arch", "256-256")
        net_arch    = net_map.get(arch_key, [256, 256])
        n_steps     = int(self.best_params.get("n_steps", 3))
        gamma       = float(self.best_params.get("gamma", 0.99))
        n_quantiles = int(self.best_params.get("n_quantiles", 200))

        # Fix 2: Verify n_steps will actually be applied
        assert n_steps >= 1, f"n_steps must be ≥ 1, got {n_steps}"

        # Fix 5: Scale buffer size with n_quantiles (more output dims = larger buffer)
        buffer_size = int(50_000 * (n_quantiles / 200))  # scale from baseline 200 quantiles

        # Fix 5: Reduce learning rate for large n_quantiles to stabilize training
        lr = float(self.best_params.get("learning_rate", 1e-4))
        lr = lr * (200 / max(n_quantiles, 50))  # smaller LR for larger n_quantiles

        self.model = QRDQN(
            policy                 = "MlpPolicy",
            env                    = self.env,
            learning_rate          = lr,   # scaled by n_quantiles
            buffer_size            = buffer_size,  # scaled by n_quantiles
            batch_size             = int(self.best_params.get("batch_size", 32)),
            gamma                  = gamma,
            target_update_interval = int(self.best_params.get("target_update_interval", 500)),
            exploration_fraction   = float(self.best_params.get("exploration_fraction", 0.7)),
            exploration_initial_eps= 1.0,
            exploration_final_eps  = float(self.best_params.get("exploration_final_eps", 0.05)),
            learning_starts        = 200,
            train_freq             = 1,
            gradient_steps         = 1,
            replay_buffer_class    = NStepReplayBuffer,
            replay_buffer_kwargs   = {"n_steps": n_steps, "gamma": gamma},
            policy_kwargs          = {"net_arch": net_arch, "n_quantiles": n_quantiles},
            tensorboard_log        = self._tb_dir,
            device                 = "cuda",
            verbose                = 0,
            seed                   = seed,
        )

       
        tb_run_dir = os.path.join(self._tb_dir, "full_training")
        self.model.set_logger(configure(tb_run_dir, ["stdout", "tensorboard"]))

        # ── Callbacks ────────────────────────────────────────────
        self.metrics_cb = GA_QRDQNMetricsCallback(verbose=verbose)

        # EvalCallback
        self.eval_cb = EvalCallback(
            eval_env              = self.eval_env,
            best_model_save_path  = self._best_model_dir,
            log_path              = self._best_model_dir,
            eval_freq             = eval_freq,
            n_eval_episodes       = n_eval_episodes,
            deterministic         = True,
            verbose               = 0,
        )

        # CheckpointCallback
        self.ckpt_cb = CheckpointCallback(
            save_freq   = checkpoint_freq,
            save_path   = self._ckpt_dir,
            name_prefix = "qrdqn",
            verbose     = 0,
        )

        self._trained = False
        if verbose:
            print(f"\nBước 3 — QRDQN khởi tạo xong")
            print(f"  net_arch    : {net_arch}")
            print(f"  n_quantiles : {n_quantiles}")
            print(f"  n_steps     : {n_steps}")
            print(f"  TensorBoard: {tb_run_dir}")
            print(f"  Best model : {self._best_model_dir}/best_model.zip")
            print(f"  Checkpoints: {self._ckpt_dir}/qrdqn_*_steps.zip")

 
    def train(self, total_timesteps: int = 5_000) -> None:
        """
        Chạy full training với:
            - GA_QRDQNMetricsCallback  → TensorBoard custom metrics
            - EvalCallback           → lưu best_model.zip tự động
            - CheckpointCallback     → lưu checkpoint định kỳ

        Args:
            total_timesteps : tổng số bước tương tác với môi trường
        """
        if self.verbose:
            print(f"\n{'─'*64}")
            print(f"Bước 4 — Full training: {total_timesteps} timesteps "
                  f"(~{total_timesteps // self.n_nodes} episodes)")
            print()

        cb = CallbackList([self.metrics_cb, self.eval_cb, self.ckpt_cb])

        self.model.learn(
            total_timesteps = total_timesteps,
            callback        = cb,
            tb_log_name     = "QRDQN",
            reset_num_timesteps = True,
            progress_bar    = False,
        )
        self._trained = True

        # Cập nhật best_delay từ EvalCallback
        if hasattr(self.eval_cb, "best_mean_reward"):
            # EvalCallback lưu best_mean_reward (chuẩn hóa)
            # Chuyển về delay thực: delay = -reward * delay_max
            env_unwrapped = self.env.unwrapped
            self.best_delay = (-self.eval_cb.best_mean_reward
                               * env_unwrapped._delay_max)

        if self.verbose:
            print(f"\n  Training hoàn thành!")
            print(f"  Best model đã lưu: {self._best_model_dir}/best_model.zip")
            print(f"  Mở TensorBoard  : tensorboard --logdir {self.output_dir}/tensorboard")

    # ── load_best_model ───────────────────────────────────────────
    def load_best_model(self) -> None:
        """
        Nạp best_model.zip đã được EvalCallback lưu.
        Sau khi load, get_best_strategy() sẽ dùng model này.
        """
        path = os.path.join(self._best_model_dir, "best_model.zip")
        if not os.path.exists(path):
            print(f"  Không tìm thấy {path}, dùng model hiện tại.")
            return
        self.model = QRDQN.load(path, env=self.env)
        if self.verbose:
            print(f"  Đã nạp best model từ: {path}")

    # ── get_best_strategy ─────────────────────────────────────────
    def get_best_strategy(self, n_eval_episodes: int = 20) -> tuple[dict, float, float, float]:
        """
        Chạy policy đã học (ε=0) nhiều lần, trả về chiến lược tốt nhất φ*.
        Chọn chiến lược theo energy_cost = energy_phi (non-normalized, in Joules).

        Returns:
            best_allocation   : dict {auv_id: [node_idx]}
            best_delay        : float — collection delay (giây)
            best_energy_phi   : float — max AUV energy (Joules)
            best_energy_cost  : float — non-normalized energy cost (Joules)
        """
        env_uw     = self.env.unwrapped
        best_cost  = float("inf")
        best_delay = best_energy = 0.0
        best_alloc = best_results = best_asgn = None

        for _ in range(n_eval_episodes):
            obs, _ = self.eval_env.reset()  # use eval_env (deterministic fallback)
            asgn   = []
            for _ in range(self.n_nodes):
                action, _ = self.model.predict(obs, deterministic=True)
                action = int(action)  # Convert numpy array to Python int
                obs, _, done, _, _ = self.eval_env.step(action)
                asgn.append(action)
                if done:
                    break

            # Deterministic fallback uses the single best GA strategy
            for i in range(len(asgn), self.n_nodes):
                asgn.append(self.ga_strategy[i])

            alloc = {k: [] for k in range(self.n_auvs)}
            for ni, ak in enumerate(asgn):
                alloc[ak].append(ni)
            alloc = {k: v for k, v in alloc.items() if v}

            col_delay, results = _compute_all_delays(
                self.delay_matrix, alloc, runs=self.lkh_runs)

            energy_phi = 0.0
            for auv_k, nodes_k in alloc.items():
                t_trav = results[auv_k]["path_delay"]
                t_hov  = len(nodes_k) * env_uw._t_collect
                t_com  = float(np.sum(env_uw._data_sizes[nodes_k])) / env_uw._bandwidth
                E_k    = (env_uw._p_move * t_trav
                          + env_uw._p_hover * t_hov
                          + env_uw._p_comm  * t_com)
                if E_k > energy_phi:
                    energy_phi = E_k

            # Non-normalized energy cost (Joules)
            energy_cost = energy_phi

            if energy_cost < best_cost:
                best_cost    = energy_cost
                best_delay   = col_delay
                best_energy  = energy_phi
                best_alloc   = alloc
                best_results = results
                best_asgn    = asgn[:]

        self.best_strategy = {"allocation": best_alloc,
                              "results":    best_results,
                              "assignment": best_asgn}
        self.best_delay         = best_delay
        self.best_energy_phi    = best_energy
        self.best_energy_cost   = best_cost
        return best_alloc, best_delay, best_energy, best_cost
        
if __name__ == "__main__":
    sys.path.insert(0, os.path.dirname(__file__))
    from generate_dataset import ScenarioLoader

    # ── Đọc tham số dòng lệnh ──
    import argparse
    parser = argparse.ArgumentParser(
        description="GA-QRDQN — đọc dữ liệu từ dataset")
    parser.add_argument("--dataset_dir",   type=str, default="../dataset",
                        help="Thư mục dataset (mặc định: ../dataset)")
    parser.add_argument("--scenario_id",   type=int, default=0,
                        help="ID scenario cần chạy (mặc định: 0)")
    parser.add_argument("--output_dir",    type=str, default="../result/qrdqn",
                        help="Thư mục lưu kết quả (mặc định: ../result/qrdqn)")
    parser.add_argument("--total_steps",   type=int, default=None,
                        help="Tổng số timesteps (mặc định: n_nodes * 500)")
    parser.add_argument("--n_hpo_trials",  type=int, default=5,
                        help="Số trial Optuna HPO (mặc định: 5)")
    args = parser.parse_args()

    # ── Đọc scenario từ dataset ──
    print(f"Đọc dataset: {args.dataset_dir}")
    loader = ScenarioLoader(args.dataset_dir)
    print(f"  {loader}")

    scenario = loader.load(args.scenario_id)

    delay_matrix = scenario.delay_matrix
    N_NODES      = scenario.metadata["n_nodes"]
    N_AUVS       = scenario.metadata["n_auvs"]
    OUTPUT_DIR   = args.output_dir
    TOTAL_STEPS  = args.total_steps or N_NODES * 500

    print(f"\n  Scenario {args.scenario_id}: "
          f"n_nodes={N_NODES}, n_auvs={N_AUVS}, "
          f"grid_size={scenario.metadata['grid_size_m']}m, "
          f"auv_speed={scenario.metadata['auv_speed_ms']}m/s")
    print(f"  delay_matrix shape: {delay_matrix.shape}\n")

    # ── Algorithm 3: GA-QRDQN ──────────────────────────────────
    agent = GA_QRDQNAlgorithm(
        delay_matrix     = delay_matrix,
        n_auvs           = N_AUVS,
        output_dir       = OUTPUT_DIR,
        use_hpo          = True,        # Bật Optuna HPO
        n_hpo_trials     = args.n_hpo_trials,
        hpo_timesteps    = N_NODES * 100,
        checkpoint_freq  = N_NODES * 100,
        eval_freq        = N_NODES * 50,
        n_eval_episodes  = 5,
        ga_pop_size      = 20,
        ga_generations   = 30,
        lkh_runs         = 5,
        seed             = 42,
        verbose          = 1,
    )

    # ── Full training ──────────────────────────────────────────
    agent.train(total_timesteps=TOTAL_STEPS)

    # ── Nạp best model đã lưu ─────────────────────────────────
    agent.load_best_model()

    # ── Đánh giá φ* ───────────────────────────────────────────
    print(f"\n{'─'*64}")
    print("Chiến lược tối ưu φ*:")
    allocation, col_delay, energy_phi, combined_cost = agent.get_best_strategy(n_eval_episodes=20)

    for auv_id, nodes in allocation.items():
        r = agent.best_strategy["results"][auv_id]
        print(f"  AUV {auv_id}: "
              f"[{' → '.join(f'N{n}' for n in r['visit_order'])}]  "
              f"delay={r['path_delay']:.1f}s")
    print(f"\n  Collection delay φ* = {col_delay:.1f}s")

    print(f"\n{'═'*64}")
    print("Hoàn thành!")
    print(f"  TensorBoard : tensorboard --logdir {OUTPUT_DIR}/tensorboard")
    print(f"  Best model  : {OUTPUT_DIR}/best_model/best_model.zip")
    print(f"  HPO params  : {OUTPUT_DIR}/optuna/best_params.json")
    print(f"  Checkpoints : {OUTPUT_DIR}/checkpoints/")