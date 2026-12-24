"""Shared GA + N-step DQN / QRDQN training for closed-depot makespan."""
from project_paths import RESULT_DIR, DATASET_DIR
import argparse
import inspect
import json
from pathlib import Path
import time

import gymnasium as gym
from gymnasium import spaces
import numpy as np
import optuna
from dqn_mse import MSEDQN
from sb3_contrib import QRDQN
from stable_baselines3.common.callbacks import BaseCallback, CallbackList, CheckpointCallback, EvalCallback
from stable_baselines3.common.monitor import Monitor

from routing_makespan import RoutingEvaluator, genetic_assignment
from lkh_routing import make_evaluator


class Incumbent:
    """Best feasible solution, independent of the latest neural-network weights."""
    def __init__(self, evaluator):
        self.evaluator = evaluator
        self.assignment = None
        self.makespan = float("inf")
        self.source = None

    def consider(self, assignment, source):
        assignment = self.evaluator.validate_assignment(assignment)
        value, _, _ = self.evaluator.evaluate(assignment)
        if value < self.makespan - 1e-10:
            self.assignment = list(assignment)
            self.makespan = value
            self.source = source
            return True
        return False


class UWSNTaskAllocationEnv(gym.Env):
    """Assign sensors 1..N in order; fill the remaining suffix with a fixed GA seed.

    Exact per-step reward: (previous_makespan - new_makespan) / fixed_scale.
    With gamma=1, episode return = (GA_makespan - final_makespan) / scale.
    The reference assignment is immutable throughout training/evaluation.
    """
    metadata = {"render_modes": []}

    def __init__(self, delay_matrix, n_auvs, ga_strategy, lkh_runs=2,
                 evaluator=None, incumbent=None, exact_cutoff=7, cache_size=20000):
        super().__init__()
        self.evaluator = evaluator or make_evaluator(
            delay_matrix, n_auvs, runs=lkh_runs, cache_size=cache_size)
        self.delay_matrix = self.evaluator.delay_matrix
        self.n_nodes = self.evaluator.n_nodes
        self.n_auvs = n_auvs
        self.ga_strategy = self.evaluator.validate_assignment(ga_strategy)
        self.incumbent = incumbent or Incumbent(self.evaluator)
        self.incumbent.consider(self.ga_strategy, "GA")
        self.baseline_makespan = self.evaluator.evaluate(self.ga_strategy)[0]
        # Valid upper bound: at most N+1 nonnegative edges on any closed route.
        self.reward_scale = max(1.0, (self.n_nodes + 1) * float(self.delay_matrix.max()))
        dim = 2 * self.n_nodes * n_auvs + 2 * n_auvs + self.n_nodes + 1
        self.observation_space = spaces.Box(0.0, 1.0, shape=(dim,), dtype=np.float32)
        self.action_space = spaces.Discrete(n_auvs)
        self._step_idx = 0
        self._assignment = [-1] * self.n_nodes
        self._full = self.ga_strategy[:]
        self._current_cost = self.baseline_makespan
        self._results = self.evaluator.evaluate(self._full)[2]

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self._step_idx = 0
        self._assignment = [-1] * self.n_nodes
        self._full = self.ga_strategy[:]
        self._current_cost, _, self._results = self.evaluator.evaluate(self._full)
        return self._get_obs(), {"makespan_s": self._current_cost}

    def _get_obs(self):
        committed = np.zeros((self.n_nodes, self.n_auvs), dtype=np.float32)
        reference = np.zeros_like(committed)
        for i, owner in enumerate(self.ga_strategy):
            reference[i, owner] = 1.0
        for i in range(self._step_idx):
            committed[i, self._assignment[i]] = 1.0
        load = committed.sum(axis=0) / self.n_nodes
        next_node = np.zeros(self.n_nodes, dtype=np.float32)
        if self._step_idx < self.n_nodes:
            next_node[self._step_idx] = 1.0
        route_times = np.array([self._results[k]["path_delay"] / self.reward_scale
                                for k in range(self.n_auvs)], dtype=np.float32)
        return np.concatenate((committed.ravel(), reference.ravel(), load, next_node,
                               route_times, [self._current_cost / self.reward_scale])).astype(np.float32)

    def step(self, action):
        if self._step_idx >= self.n_nodes:
            raise RuntimeError("Episode has ended; call reset().")
        if not self.action_space.contains(action):
            raise ValueError(f"Invalid AUV action: {action}")
        self._assignment[self._step_idx] = int(action)
        self._full[self._step_idx] = int(action)
        self._step_idx += 1
        previous = self._current_cost
        self._current_cost, _, self._results = self.evaluator.evaluate(self._full)
        reward = (previous - self._current_cost) / self.reward_scale
        # Every GA-completed prefix is a feasible complete assignment, worth retaining.
        improved = self.incumbent.consider(self._full, getattr(self, "solution_source", "rollout"))
        done = self._step_idx == self.n_nodes
        info = {"makespan_s": self._current_cost,
                "incumbent_makespan_s": self.incumbent.makespan,
                "improved_incumbent": improved,
                "assignment": self._full[:] if done else None}
        return self._get_obs(), float(reward), done, False, info

    def get_cache_stats(self):
        total = self.evaluator.cache_hits + self.evaluator.cache_misses
        return {"cache_size": len(self.evaluator._cache),
                "cache_hits": self.evaluator.cache_hits,
                "cache_misses": self.evaluator.cache_misses,
                "hit_rate": self.evaluator.cache_hits / max(1, total)}


class MakespanMetricsCallback(BaseCallback):
    def __init__(self, incumbent, output_dir, verbose=0, started_at=None):
        super().__init__(verbose)
        self.incumbent = incumbent
        self.output_dir = Path(output_dir)
        self.episode_delays = []
        self.episode_costs = self.episode_delays  # Both are makespan in seconds.
        self.episode_rewards = []
        self.episode_count = 0
        self._reward = 0.0
        self._saved_cost = float("inf")
        self.started_at = time.perf_counter() if started_at is None else started_at
        self.convergence = [{"iteration": 0, "phase": "initialization",
                             "elapsed_seconds": time.perf_counter() - self.started_at,
                             "makespan_s": incumbent.makespan,
                             "best_makespan_s": incumbent.makespan}]

    def _on_step(self):
        self._reward += float(self.locals["rewards"][0])
        info = self.locals["infos"][0]
        self.convergence.append({"iteration": self.num_timesteps,
                                 "phase": "episode_end" if self.locals["dones"][0] else "training_step",
                                 "elapsed_seconds": time.perf_counter() - self.started_at,
                                 "makespan_s": float(info["makespan_s"]),
                                 "best_makespan_s": self.incumbent.makespan})
        if self.incumbent.makespan < self._saved_cost - 1e-10:
            save_incumbent(self.incumbent, self.output_dir / "best_solution.json")
            self._saved_cost = self.incumbent.makespan
        if self.locals["dones"][0]:
            info = self.locals["infos"][0]
            self.episode_delays.append(float(info["makespan_s"]))
            self.episode_rewards.append(self._reward)
            self.episode_count += 1
            self._reward = 0.0
            self.logger.record("custom/makespan_s", info["makespan_s"])
            self.logger.record("custom/incumbent_makespan_s", self.incumbent.makespan)
            self.logger.record("custom/epsilon", self.model.exploration_rate)
        return True


def save_incumbent(incumbent, path):
    value, allocation, results = incumbent.evaluator.evaluate(incumbent.assignment)
    payload = {"objective": "makespan", "units": "seconds", "depot_index": 0,
               "assignment": incumbent.assignment, "allocation": allocation,
               "routes": results, "makespan_s": value, "source": incumbent.source}
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    # Replace atomically so an interrupted write cannot corrupt the last good solution.
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    for attempt in range(5):
        try:
            temporary.replace(path)
            break
        except PermissionError:
            if attempt == 4:
                path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
            else:
                time.sleep(0.05 * (attempt + 1))


def _model_class(algorithm):
    if algorithm == "ndqn":
        return MSEDQN
    return QRDQN


def build_model(algorithm, env, params, seed, device, tensorboard_log=None):
    cls = _model_class(algorithm)
    # Older contrib QRDQN silently used gamma rather than gamma**n with a custom buffer.
    if "n_steps" not in inspect.signature(cls.__init__).parameters:
        raise RuntimeError("Install the paired stable-baselines3/sb3-contrib versions in requirements.txt (native n_steps support required).")
    if float(params.get("gamma", 1.0)) != 1.0:
        raise ValueError("Makespan difference rewards require gamma=1 for the telescoping objective.")
    policy_kwargs = {"net_arch": params["net_arch"]}
    if algorithm == "qrdqn":
        policy_kwargs["n_quantiles"] = params["n_quantiles"]
    return cls(
        "MlpPolicy", env, learning_rate=params["learning_rate"],
        buffer_size=params["buffer_size"], batch_size=params["batch_size"], gamma=1.0,
        n_steps=params["n_steps"], target_update_interval=params["target_update_interval"],
        exploration_fraction=params["exploration_fraction"], exploration_initial_eps=1.0,
        exploration_final_eps=params["exploration_final_eps"],
        learning_starts=params["learning_starts"], train_freq=1, gradient_steps=1,
        max_grad_norm=10.0, policy_kwargs=policy_kwargs, tensorboard_log=tensorboard_log,
        device=device, verbose=0, seed=seed)


def greedy_assignment(model, env):
    obs, _ = env.reset()
    for _ in range(env.unwrapped.n_nodes):
        action, _ = model.predict(obs, deterministic=True)
        obs, _, done, truncated, info = env.step(int(action))
        if done or truncated:
            return info["assignment"], float(info["makespan_s"])
    raise RuntimeError("The assignment episode did not terminate.")


class GAMakespanAlgorithm:
    algorithm = "ndqn"

    def __init__(self, delay_matrix, n_auvs, output_dir=str(RESULT_DIR / 'makespan'),
                 use_hpo=False, n_hpo_trials=10, hpo_timesteps=2000,
                 checkpoint_freq=5000, eval_freq=500, n_eval_episodes=1,
                 ga_pop_size=20, ga_generations=30, lkh_runs=2,
                 seed=42, verbose=1, ga_strategy=None, ga_delay=None,
                 ga_top_k=5, device="auto", exact_cutoff=7, cache_size=20000,
                 tensorboard=True, route_backend="lkh", **model_kwargs):
        self.started_at = time.perf_counter()
        allowed = {"learning_rate", "buffer_size", "batch_size", "gamma", "n_steps", "net_arch",
                   "target_update_interval", "exploration_fraction", "exploration_final_eps",
                   "learning_starts", "n_quantiles"}
        unexpected = set(model_kwargs) - allowed
        if unexpected:
            raise TypeError(f"Unknown model settings: {sorted(unexpected)}")
        if checkpoint_freq < 1 or eval_freq < 1 or n_eval_episodes < 1:
            raise ValueError("Callback frequencies and evaluation episode count must be positive.")
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.seed, self.device, self.verbose = seed, device, verbose
        self.evaluator = make_evaluator(delay_matrix, n_auvs, backend=route_backend,
                                        runs=lkh_runs, exact_cutoff=exact_cutoff, cache_size=cache_size)
        self.route_backend = route_backend
        self.delay_matrix = self.evaluator.delay_matrix
        self.n_nodes, self.n_auvs = self.evaluator.n_nodes, n_auvs
        if ga_strategy is None:
            pool, self.ga_delay = genetic_assignment(
                self.evaluator, ga_pop_size, ga_generations, seed=seed,
                top_k=ga_top_k if self.algorithm == "qrdqn" else 1)
            self.ga_strategy = pool[0]
        else:
            self.ga_strategy = self.evaluator.validate_assignment(ga_strategy)
            # Recompute rather than trust a possibly stale/open-route ga_delay.
            self.ga_delay = self.evaluator.evaluate(self.ga_strategy)[0]
        self.incumbent = Incumbent(self.evaluator)
        self.incumbent.consider(self.ga_strategy, "GA")
        self.best_params = dict(learning_rate=1e-4, buffer_size=10000, batch_size=32,
                                gamma=1.0, n_steps=min(3, self.n_nodes), net_arch=[256, 256],
                                target_update_interval=500, exploration_fraction=0.7,
                                exploration_final_eps=0.05, learning_starts=200, n_quantiles=50)
        self.best_params.update(model_kwargs)
        if isinstance(self.best_params["net_arch"], str):
            self.best_params["net_arch"] = [int(x) for x in self.best_params["net_arch"].split("-")]
        self.best_params["n_steps"] = min(int(self.best_params["n_steps"]), self.n_nodes)
        if self.best_params["n_steps"] < 1 or float(self.best_params["gamma"]) != 1.0:
            raise ValueError("Use n_steps >= 1 and gamma=1 for makespan optimization.")
        if use_hpo:
            self.best_params = self._run_hpo(n_hpo_trials, hpo_timesteps)
        self.env = self._environment(share_incumbent=True, source="training")
        self.eval_env = self._environment(share_incumbent=True, source="evaluation")
        log_dir = str(self.output_dir / "tensorboard") if tensorboard else None
        self.model = build_model(self.algorithm, self.env, self.best_params, seed, device, log_dir)
        self.metrics_cb = MakespanMetricsCallback(self.incumbent, self.output_dir, verbose, self.started_at)
        self._best_model_dir = self.output_dir / "best_model"
        self.eval_cb = EvalCallback(self.eval_env, best_model_save_path=str(self._best_model_dir),
                                    log_path=str(self._best_model_dir), eval_freq=eval_freq,
                                    n_eval_episodes=n_eval_episodes, deterministic=True, verbose=0)
        self.ckpt_cb = CheckpointCallback(checkpoint_freq, str(self.output_dir / "checkpoints"),
                                          name_prefix=self.algorithm, verbose=0)
        self._trained = False
        self.best_strategy = None
        save_incumbent(self.incumbent, self.output_dir / "best_solution.json")
        (self.output_dir / "training_config.json").write_text(json.dumps({
            "algorithm": self.algorithm, "objective": "makespan", "depot_index": 0,
            "loss": "quantile_huber" if self.algorithm == "qrdqn" else "mse",
            "loss_reduction": "sum_current_quantiles_mean_batch_target_quantiles" if self.algorithm == "qrdqn" else "mean",
            "loss_scope": "pairwise_quantiles" if self.algorithm == "qrdqn" else "scalar_q",
            "seed": seed, "device": device, "params": self.best_params,
            "ga_makespan_s": self.ga_delay, "route_backend": route_backend,
            "exact_cutoff": exact_cutoff if route_backend == "shared" else None,
            "lkh_runs": lkh_runs if route_backend == "lkh" else None,
            "improvement_passes": lkh_runs if route_backend == "shared" else None},
            indent=2), encoding="utf-8")

    def _environment(self, share_incumbent=False, source="hpo"):
        env = UWSNTaskAllocationEnv(
            self.delay_matrix, self.n_auvs, self.ga_strategy,
            evaluator=self.evaluator,
            incumbent=self.incumbent if share_incumbent else None)
        env.solution_source = source
        return Monitor(env)

    def _run_hpo(self, trials, timesteps):
        if trials < 1 or timesteps < 1:
            raise ValueError("HPO requires positive trials and timesteps.")
        # Every trial starts from the same GA baseline; no shared trial incumbent.
        def objective(trial):
            params = dict(self.best_params)
            params.update(
                learning_rate=trial.suggest_float("learning_rate", 1e-5, 1e-3, log=True),
                batch_size=trial.suggest_categorical("batch_size", [16, 32, 64]),
                n_steps=trial.suggest_int("n_steps", 1, min(5, self.n_nodes)),
                net_arch=[int(x) for x in trial.suggest_categorical("net_arch", ["64-64", "128-128", "256-256"]).split("-")],
                exploration_fraction=trial.suggest_float("exploration_fraction", 0.4, 0.9))
            if self.algorithm == "qrdqn":
                params["n_quantiles"] = trial.suggest_categorical("n_quantiles", [25, 50, 100])
            trial.set_user_attr("resolved_params", params)
            env = self._environment()
            eval_env = self._environment()
            try:
                model = build_model(self.algorithm, env, params, self.seed, self.device)
                model.learning_starts = min(params["learning_starts"], max(0, timesteps // 10))
                model.learn(total_timesteps=timesteps)
                # Deterministic policy objective, not exploratory training returns.
                return greedy_assignment(model, eval_env)[1]
            finally:
                env.close()
                eval_env.close()
        study = optuna.create_study(direction="minimize", sampler=optuna.samplers.TPESampler(seed=self.seed))
        study.optimize(objective, n_trials=trials)
        path = self.output_dir / "optuna"
        path.mkdir(exist_ok=True)
        (path / "best_params.json").write_text(json.dumps({
            "best_params": study.best_trial.user_attrs["resolved_params"],
            "validation_makespan_s": study.best_value,
            "scope": "same scenario; not held-out generalization"}, indent=2), encoding="utf-8")
        return study.best_trial.user_attrs["resolved_params"]

    def train(self, total_timesteps=5000):
        if total_timesteps < 1:
            raise ValueError("Training timesteps must be positive.")
        # A short smoke run must still execute gradient updates.
        self.model.learning_starts = min(self.best_params["learning_starts"], max(0, total_timesteps // 10))
        callbacks = CallbackList([self.metrics_cb, self.eval_cb, self.ckpt_cb])
        self.model.learn(total_timesteps=total_timesteps, callback=callbacks, progress_bar=False)
        self._trained = True
        self._consider_policy("final_policy")
        self.model.save(str(self.output_dir / "final_model"))
        # An explicit final evaluation is needed if eval_freq exceeds the run budget.
        final_policy_cost = self.policy_makespan
        previous_best = self.eval_cb.best_mean_reward
        final_return = (self.ga_delay - final_policy_cost) / self.env.unwrapped.reward_scale
        if final_return > previous_best:
            self._best_model_dir.mkdir(parents=True, exist_ok=True)
            self.model.save(str(self._best_model_dir / "best_model"))
        save_incumbent(self.incumbent, self.output_dir / "best_solution.json")
        self.best_delay = self.incumbent.makespan

    def _consider_policy(self, source):
        assignment, value = greedy_assignment(self.model, self.eval_env)
        self.policy_makespan = value
        self.incumbent.consider(assignment, source)

    def load_best_model(self):
        if not self._trained:
            raise RuntimeError("Train this agent before loading its best policy; legacy energy checkpoints are incompatible.")
        path = self._best_model_dir / "best_model.zip"
        if path.exists():
            self.model = _model_class(self.algorithm).load(
                str(path), env=self.env, device=self.device, replay_buffer_class=None)
        self._consider_policy("best_policy")
        save_incumbent(self.incumbent, self.output_dir / "best_solution.json")

    def get_best_strategy(self, n_eval_episodes=1):
        if n_eval_episodes < 1:
            raise ValueError("n_eval_episodes must be positive.")
        # One deterministic rollout suffices for this fixed deterministic environment.
        self._consider_policy("evaluation")
        value, allocation, results = self.evaluator.evaluate(self.incumbent.assignment)
        self.best_strategy = {"allocation": allocation, "results": results,
                              "assignment": self.incumbent.assignment[:],
                              "source": self.incumbent.source}
        self.best_delay = value
        save_incumbent(self.incumbent, self.output_dir / "best_solution.json")
        return allocation, value, results

    def close(self):
        self.env.close()
        self.eval_env.close()


def model_cli(algorithm_class):
    from generate_dataset import ScenarioLoader
    parser = argparse.ArgumentParser(description="Closed-depot GA + DQN makespan optimization")
    parser.add_argument("--dataset_dir", default=str(DATASET_DIR))
    parser.add_argument("--scenario_id", type=int, default=0)
    parser.add_argument("--output_dir", default=str(RESULT_DIR / algorithm_class.algorithm))
    parser.add_argument("--total_steps", type=int, default=10000)
    parser.add_argument("--n_hpo_trials", type=int, default=5)
    parser.add_argument("--hpo", action="store_true")
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()
    scenario = ScenarioLoader(args.dataset_dir).load(args.scenario_id)
    agent = algorithm_class(scenario.delay_matrix, scenario.metadata["n_auvs"],
                             output_dir=args.output_dir, use_hpo=args.hpo,
                             n_hpo_trials=args.n_hpo_trials, device=args.device)
    try:
        agent.train(args.total_steps)
        agent.load_best_model()
        allocation, makespan, routes = agent.get_best_strategy()
        print(f"Makespan: {makespan:.6f} s; GA baseline: {agent.ga_delay:.6f} s")
        print(f"Greedy policy: {agent.policy_makespan:.6f} s; incumbent source: {agent.incumbent.source}")
        for k in allocation:
            print(f"AUV {k}: {routes[k]['visit_order']}; return={routes[k]['path_delay']:.6f} s")
    finally:
        agent.close()
