"""Check exact MSE/quantile losses and terminal masking for both models."""
from types import SimpleNamespace
import unittest
from unittest.mock import Mock

import torch

from dqn_mse import MSEDQN
from sb3_contrib import QRDQN
from makespan_rl import _model_class


class MSELossTests(unittest.TestCase):
    def check_loss(self, cls, terminal, expected):
        model = cls.__new__(cls)
        parameter = torch.nn.Parameter(torch.tensor([3.0, 5.0]))
        model.policy = SimpleNamespace(
            set_training_mode=Mock(), parameters=lambda: [parameter],
            optimizer=torch.optim.SGD([parameter], lr=0.0))
        model._update_learning_rate = Mock()
        model._logger = Mock()
        model._n_updates = 0
        model._vec_normalize_env = None
        model.max_grad_norm = 10.0
        model.gamma = 0.5
        data = SimpleNamespace(
            observations=torch.zeros(1, 1), next_observations=torch.zeros(1, 1),
            actions=torch.tensor([[0]]), rewards=torch.zeros(1, 1),
            dones=torch.tensor([[float(terminal)]]), discounts=torch.tensor([[0.5]]))
        model.replay_buffer = SimpleNamespace(sample=Mock(return_value=data))
        if cls is MSEDQN:
            model.q_net = lambda obs: parameter.reshape(1, 2)
            model.q_net_target = lambda obs: torch.tensor([[2.0, 0.0]])
        else:
            model.n_quantiles = 2
            model.quantile_net = lambda obs: torch.stack((parameter, parameter - 1), dim=1).unsqueeze(0)
            model.quantile_net_target = lambda obs: torch.tensor([[[0.0, -1.0], [2.0, -1.0]]])
        model.train(1, batch_size=1)
        recorded = dict((call.args[0], call.args[1]) for call in model._logger.record.call_args_list)
        self.assertAlmostEqual(recorded['train/loss'], expected)
        self.assertEqual(model._n_updates, 1)
        self.assertTrue(torch.isfinite(parameter.grad).all())

    def test_ndqn_mse_and_terminal_mask(self):
        self.check_loss(MSEDQN, False, 4.0)
        self.check_loss(MSEDQN, True, 9.0)

    def test_qrdqn_standard_quantile_huber_and_terminal_mask(self):
        self.assertIs(_model_class('qrdqn'), QRDQN)
        self.assertIs(_model_class('ndqn'), MSEDQN)
        self.check_loss(QRDQN, False, 2.5)
        self.check_loss(QRDQN, True, 3.0)
