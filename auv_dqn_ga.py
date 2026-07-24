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

#import library model
from stable_baselines3 import DQN
from stable_baselines3.common.buffers import NStepReplayBuffer

#import evaluation method
from stable_baselines3.common.callbacks import (
    BaseCallback, EvalCallback, CheckpointCallback, CallbackList
)
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.logger import configure


class UWSNTaskAllocationEnv(gym.Env):
    
    metadata = {"render_modes": []}

    def __init__(self,
                 delay_matrix: np.ndarray,
                 n_auvs: int,
                 ga_strategy,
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
            self.ga_pool = [list(s) for s in ga_strategy]
        else:
            self.ga_pool = [list(ga_strategy)]
        self.ga_strategy       = self.ga_pool[0]
        self._current_strategy = self.ga_pool[0]
        self._delay_max    = float(np.max(delay_matrix) * n_auvs + 1e-9)

        # LKH Caching & Hybrid approach
        self._lkh_cache = {}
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

        
        should_compute_lkh = (self._step_idx % self.lkh_compute_interval == 0) or terminated

        if should_compute_lkh:
           
            cache_key = self._make_cache_key(allocation)

            # Check cache first
            if cache_key in self._lkh_cache:
                col_delay, results, energy_phi = self._lkh_cache[cache_key]
                self._cache_hits += 1
            else:
                # Compute LKH and cache result
                from auv_lkh_path_delay import compute_all_auv_path_delays
                col_delay, results = compute_all_auv_path_delays(
                    self.delay_matrix, allocation, runs=self.lkh_runs,
                    data_sizes=self._data_sizes, auv_speed=0.0)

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
            "memory_mb": len(self._lkh_cache) * 0.001
        }




class DQNMetricsCallback(BaseCallback):
    

    def __init__(self, verbose: int = 0):
        super().__init__(verbose)
        self.episode_delays  = []
        self.episode_costs   = []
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


# ──────────────────────────────────────────────────────────
#  GA Algorithm
# ──────────────────────────────────────────────────────────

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

    hof: dict = {}

    def _hof_update(c: list, f: float) -> None:
        key = tuple(c)
        if key not in hof or hof[key] < f:
            hof[key] = f

    def rand_chromo():
        return [rng.randint(0, n_auvs - 1) for _ in range(n_nodes)]

    def fitness(c):
        from auv_lkh_path_delay import compute_all_auv_path_delays
        alloc = {}
        for i, k in enumerate(c):
            alloc.setdefault(k, []).append(i)
        d, _ = compute_all_auv_path_delays(delay_matrix,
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


# ──────────────────────────────────────────────────────────
#  GA-DQN Algorithm Class
# ──────────────────────────────────────────────────────────

class GA_DQNAlgorithm:
   
    def __init__(self,
                 delay_matrix: np.ndarray,
                 n_auvs: int,
                 output_dir: str = "../result/dqn_logs",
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
                 **dqn_kwargs):

        self.delay_matrix    = delay_matrix
        self.n_auvs          = n_auvs
        self.n_nodes         = delay_matrix.shape[0]
        self.output_dir      = output_dir
        self.lkh_runs        = lkh_runs
        self.seed            = seed
        self.verbose         = verbose
        self.best_strategy   = None
        self.best_delay      = float("inf")

        # Tạo cấu trúc thư mục
        self._tb_dir          = os.path.join(output_dir, "tensorboard")
        self._best_model_dir  = os.path.join(output_dir, "best_model")
        self._ckpt_dir        = os.path.join(output_dir, "checkpoints")
        for d in [self._tb_dir, self._best_model_dir, self._ckpt_dir]:
            os.makedirs(d, exist_ok=True)

        # ── Bước 1: GA → φ₀ ─────────────────────────────────────
        if verbose:
            print("═" * 64)
            print(f"  GA-DQN Algorithm")
            print("═" * 64)

        if ga_strategy is None or ga_delay is None:
            print(f"\n  Bước 1: Genetic Algorithm (pop={ga_pop_size}, gen={ga_generations})...")
            ga_strategy, ga_delay = run_ga(
                delay_matrix, n_auvs,
                pop_size=ga_pop_size, n_generations=ga_generations,
                lkh_runs=lkh_runs, seed=seed, top_k=ga_top_k)
            print(f"  Best GA delay: {ga_delay:.1f}s")

        self.ga_strategy = ga_strategy

        # ── Bước 2: DQN Training ─────────────────────────────────
        print(f"\n  Bước 2: DQN Training...")

        energy_kwargs = energy_kwargs or {}

        env = Monitor(UWSNTaskAllocationEnv(
            delay_matrix, n_auvs, ga_strategy, lkh_runs, **energy_kwargs))

        model = DQN(
            "MlpPolicy",
            env,
            learning_rate=dqn_kwargs.get("learning_rate", 1e-4),
            buffer_size=dqn_kwargs.get("buffer_size", 50_000),
            batch_size=dqn_kwargs.get("batch_size", 32),
            gamma=dqn_kwargs.get("gamma", 0.99),
            train_freq=dqn_kwargs.get("train_freq", (4, "step")),
            target_update_interval=dqn_kwargs.get("target_update_interval", 1_000),
            exploration_fraction=dqn_kwargs.get("exploration_fraction", 0.1),
            exploration_initial_eps=dqn_kwargs.get("exploration_initial_eps", 1.0),
            exploration_final_eps=dqn_kwargs.get("exploration_final_eps", 0.05),
            verbose=verbose,
            tensorboard_log=self._tb_dir,
            seed=seed,
        )

        eval_callback = EvalCallback(
            env, best_model_save_path=self._best_model_dir,
            log_path=self._tb_dir, eval_freq=eval_freq,
            n_eval_episodes=n_eval_episodes, deterministic=False)

        ckpt_callback = CheckpointCallback(
            save_freq=checkpoint_freq, save_path=self._ckpt_dir,
            name_prefix="dqn")

        metrics_callback = DQNMetricsCallback(verbose=verbose)
        callback = CallbackList([eval_callback, ckpt_callback, metrics_callback])

        total_steps = dqn_kwargs.get("total_steps", self.n_nodes * 1000)

        model.learn(total_timesteps=total_steps, callback=callback, progress_bar=verbose)

        self.model              = model
        self.eval_callback      = eval_callback
        self.metrics_callback   = metrics_callback
        self.best_delay         = float("inf")

        if verbose:
            print(f"\n  DQN training hoàn thành!")
            print(f"  Best model: {os.path.join(self._best_model_dir, 'best_model.zip')}")

    def get_best_strategy(self, n_eval_episodes: int = 20) -> tuple[dict, float, float, float]:
       
        # Access the actual environment (DQN does not wrap in VecEnv, but check anyway)
        if hasattr(self.model.env, 'envs'):
            env_uw = self.model.env.envs[0].unwrapped
        else:
            env_uw = self.model.env.unwrapped
        best_cost  = float("inf")
        best_delay = best_energy = 0.0
        best_alloc = None

        for _ in range(n_eval_episodes):
            obs, _ = env_uw.reset()
            asgn   = []
            for _ in range(self.n_nodes):
                action, _ = self.model.predict(obs, deterministic=True)
                action = int(action)
                obs, _, done, _, _ = env_uw.step(action)
                asgn.append(action)
                if done:
                    break

            for i in range(len(asgn), self.n_nodes):
                asgn.append(self.ga_strategy[i])

            alloc = {k: [] for k in range(self.n_auvs)}
            for ni, ak in enumerate(asgn):
                alloc[ak].append(ni)
            alloc = {k: v for k, v in alloc.items() if v}

            from auv_lkh_path_delay import compute_all_auv_path_delays
            col_delay, results = compute_all_auv_path_delays(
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

        self.best_strategy = {"allocation": best_alloc}
        self.best_delay         = best_delay
        self.best_energy_phi    = best_energy
        self.best_energy_cost   = best_cost
        return best_alloc, best_delay, best_energy, best_cost
