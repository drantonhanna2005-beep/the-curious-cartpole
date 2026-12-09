"""
test_architectures.py
=====================
Unit and integration tests for Member 8 (Anton) - architectures.py
Run: pytest test_architectures.py -v
"""

import copy
import numpy as np
import pytest
import torch
import torch.nn as nn
import torch.optim as optim

from architectures import (
    ARCHITECTURES,
    DeepDQN,
    ShallowDQN,
    WideDQN,
    build_architecture,
    count_parameters,
    summarize_architecture,
)
from dqn import DQN
from train_batch import train_batch


class _MinimalReplayBuffer:
    """Lightweight ReplayBuffer matching Tarek's interface for isolated unit tests."""

    def __init__(self, capacity=100, seed=0):
        self.capacity = capacity
        self.rng = np.random.default_rng(seed)
        self.data = []

    def push(self, s, a, r, ns, d):
        if len(self.data) >= self.capacity:
            self.data.pop(0)
        self.data.append((np.array(s, dtype=np.float32), int(a), float(r), np.array(ns, dtype=np.float32), float(d)))

    def sample(self, batch_size):
        idx = self.rng.choice(len(self.data), batch_size, replace=False)
        batch = [self.data[i] for i in idx]
        s, a, r, ns, d = zip(*batch)
        return (
            np.array(s, dtype=np.float32),
            np.array(a, dtype=np.int64),
            np.array(r, dtype=np.float32),
            np.array(ns, dtype=np.float32),
            np.array(d, dtype=np.float32),
        )

    def __len__(self):
        return len(self.data)


# ---------------- Architecture Structure & Parameters ---------------- #
def test_shallow_layer_structure_and_params():
    model = ShallowDQN(4, 2)
    assert isinstance(model, DQN)
    linear_dims = [(m.in_features, m.out_features) for m in model.network if isinstance(m, nn.Linear)]
    assert linear_dims == [(4, 128), (128, 128), (128, 2)]
    assert count_parameters(model) == 17410


def test_deep_layer_structure_and_params():
    model = DeepDQN(4, 2)
    assert isinstance(model, DQN)
    linear_dims = [(m.in_features, m.out_features) for m in model.network if isinstance(m, nn.Linear)]
    assert linear_dims == [(4, 256), (256, 128), (128, 64), (64, 2)]
    assert count_parameters(model) == 42562


def test_wide_layer_structure_and_params():
    model = WideDQN(4, 2)
    assert isinstance(model, DQN)
    linear_dims = [(m.in_features, m.out_features) for m in model.network if isinstance(m, nn.Linear)]
    assert linear_dims == [(4, 512), (512, 2)]
    assert count_parameters(model) == 3586


def test_relu_activations_present_in_all_hidden_layers():
    for name in ARCHITECTURES:
        model = build_architecture(name)
        layers = list(model.network)
        assert not isinstance(layers[-1], nn.ReLU), f"{name} output should not have ReLU"
        relus = [m for m in layers if isinstance(m, nn.ReLU)]
        linears = [m for m in layers if isinstance(m, nn.Linear)]
        assert len(relus) == len(linears) - 1


def test_summarize_architecture_fields():
    summary = summarize_architecture(DeepDQN(4, 2))
    assert summary["layer_dims"] == [4, 256, 128, 64, 2]
    assert summary["num_linear_layers"] == 4
    assert summary["num_hidden_layers"] == 3
    assert summary["total_params"] == 42562
    assert summary["trainable_params"] == 42562


def test_build_architecture_invalid_name_raises():
    with pytest.raises(ValueError):
        build_architecture("InvalidNet")


# ---------------- Forward Pass & Action Selection ---------------- #
@pytest.mark.parametrize("name", ["Shallow", "Deep", "Wide"])
def test_forward_single_and_batch_shapes(name):
    model = build_architecture(name, state_dim=4, action_dim=2)
    single_out = model(torch.randn(4))
    batch_out = model(torch.randn(32, 4))
    assert single_out.shape == (2,)
    assert batch_out.shape == (32, 2)
    assert torch.isfinite(batch_out).all()


@pytest.mark.parametrize("name", ["Shallow", "Deep", "Wide"])
def test_act_greedy_and_exploratory(name):
    model = build_architecture(name, state_dim=4, action_dim=2)
    state = np.array([0.05, -0.02, 0.01, 0.03], dtype=np.float32)
    greedy_action = model.act(state, epsilon=0.0)
    assert greedy_action in (0, 1)
    for _ in range(20):
        assert model.act(state, epsilon=1.0) in (0, 1)


# ---------------- Integration with Target Network & Miran's train_batch ---------------- #
@pytest.mark.parametrize("name", ["Shallow", "Deep", "Wide"])
def test_deepcopy_target_network_and_train_batch_integration(name):
    q_net = build_architecture(name, state_dim=4, action_dim=2)
    target_net = copy.deepcopy(q_net)
    target_net.eval()
    for p in target_net.parameters():
        p.requires_grad_(False)

    buf = _MinimalReplayBuffer(capacity=100, seed=7)
    rng = np.random.default_rng(7)
    for _ in range(32):
        buf.push(rng.normal(size=4), int(rng.integers(2)), 1.0, rng.normal(size=4), False)

    q_before = [p.clone() for p in q_net.parameters()]
    t_before = [p.clone() for p in target_net.parameters()]

    optimizer = optim.Adam(q_net.parameters(), lr=1e-3)
    loss = train_batch(q_net, target_net, optimizer, buf, batch_size=16, gamma=0.99)

    assert np.isfinite(loss)
    assert any(not torch.equal(b, a.data) for b, a in zip(q_before, q_net.parameters()))
    assert all(torch.equal(b, a.data) for b, a in zip(t_before, target_net.parameters()))
