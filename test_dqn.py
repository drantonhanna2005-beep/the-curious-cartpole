"""
Tests for dqn.py      run:  python -m pytest test_dqn.py -v
"""
import numpy as np
import pytest
import torch
import torch.nn as nn

from dqn import DQN


def make_net_with_fixed_q(q_values):
    """Network that outputs the same Q-values for any state (all weights 0, bias = q_values)."""
    net = DQN(4, 2)
    with torch.no_grad():
        for p in net.parameters():
            p.zero_()
        net.network[-1].bias.copy_(torch.tensor(q_values))
    return net


# ---------- architecture ----------
def test_layer_sizes():
    net = DQN(4, 2)
    sizes = [(m.in_features, m.out_features) for m in net.network if isinstance(m, nn.Linear)]
    assert sizes == [(4, 128), (128, 128), (128, 2)]


def test_hidden_layers_use_relu():
    net = DQN(4, 2)
    assert isinstance(net.network[1], nn.ReLU)
    assert isinstance(net.network[3], nn.ReLU)


def test_single_state_output_shape():
    assert DQN(4, 2)(torch.zeros(4)).shape == (2,)


def test_batch_output_shape():
    assert DQN(4, 2)(torch.zeros(64, 4)).shape == (64, 2)


def test_q_values_are_finite():
    assert torch.isfinite(DQN(4, 2)(torch.randn(100, 4))).all()


def test_parameters_are_trainable():
    net = DQN(4, 2)
    net(torch.randn(8, 4)).sum().backward()
    for p in net.parameters():
        assert p.requires_grad
        assert p.grad is not None


# ---------- epsilon-greedy ----------
def test_epsilon_zero_picks_best_action():
    state = np.zeros(4)
    for _ in range(20):
        assert make_net_with_fixed_q([0.2, 0.7]).act(state, epsilon=0.0) == 1
        assert make_net_with_fixed_q([0.7, 0.2]).act(state, epsilon=0.0) == 0


def test_epsilon_one_gives_valid_actions():
    net = make_net_with_fixed_q([0.2, 0.7])
    for _ in range(100):
        assert net.act(np.zeros(4), epsilon=1.0) in (0, 1)


def test_epsilon_one_does_not_use_q_values(monkeypatch):
    net = make_net_with_fixed_q([0.2, 0.7])                  # best action would be 1
    monkeypatch.setattr(np.random, "random", lambda: 0.0)    # force exploration
    monkeypatch.setattr(np.random, "randint", lambda n: 0)   # random action = 0
    assert net.act(np.zeros(4), epsilon=0.5) == 0


def test_invalid_epsilon_raises():
    net = DQN(4, 2)
    for bad in (-0.1, 1.5):
        with pytest.raises(ValueError):
            net.act(np.zeros(4), epsilon=bad)


def test_wrong_state_shape_raises():
    net = DQN(4, 2)
    for bad_state in (np.zeros(3), np.zeros((2, 4))):
        with pytest.raises(ValueError):
            net.act(bad_state, epsilon=0.0)


def test_act_does_not_change_weights():
    net = DQN(4, 2)
    before = [p.clone() for p in net.parameters()]
    for eps in (0.0, 1.0):
        net.act(np.random.randn(4), eps)
    for old, new in zip(before, net.parameters()):
        assert torch.equal(old, new)
