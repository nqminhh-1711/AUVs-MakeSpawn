"""N-step DQN with MSE. QRDQN uses sb3-contrib's native quantile loss."""
import numpy as np
import torch
from torch.nn import functional as F
from stable_baselines3 import DQN


class MSETraining:
    def train(self, gradient_steps: int, batch_size: int = 100) -> None:
        self.policy.set_training_mode(True)
        self._update_learning_rate(self.policy.optimizer)
        losses = []
        for _ in range(gradient_steps):
            data = self.replay_buffer.sample(batch_size, env=self._vec_normalize_env)
            discounts = data.discounts if data.discounts is not None else self.gamma
            with torch.no_grad():
                following = self._next_values(data.next_observations)
                target = data.rewards + (1 - data.dones) * discounts * following
            current = self._action_values(data.observations, data.actions)
            loss = F.mse_loss(current, target)
            losses.append(loss.item())
            self.policy.optimizer.zero_grad()
            loss.backward()
            if self.max_grad_norm is not None:
                torch.nn.utils.clip_grad_norm_(self.policy.parameters(), self.max_grad_norm)
            self.policy.optimizer.step()
        self._n_updates += gradient_steps
        if losses:
            self.logger.record("train/loss", np.mean(losses))
        self.logger.record("train/n_updates", self._n_updates, exclude="tensorboard")


class MSEDQN(MSETraining, DQN):
    def _next_values(self, observations):
        return self.q_net_target(observations).max(dim=1, keepdim=True).values

    def _action_values(self, observations, actions):
        return self.q_net(observations).gather(1, actions.long())


