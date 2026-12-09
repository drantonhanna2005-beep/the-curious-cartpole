"""
test_integration.py
===================
Integration tests for the merged pipeline in ``train_dqn.py``.

Run:  python -m pytest test_integration.py -v
"""

import numpy as np
import pytest
import torch
import gymnasium as gym
from gymnasium import spaces

from dqn import DQN
from train_dqn import load_model, save_model, train_dqn, train_episode


class _OneStepTruncatedEnv:
    """Fake CartPole-like env: every episode truncates after one step, never terminates."""

    def __init__(self):
        self.observation_space = spaces.Box(
            low=-np.inf, high=np.inf, shape=(4,), dtype=np.float32
        )
        self.action_space = spaces.Discrete(2)

    def reset(self, seed=None, options=None):
        return np.zeros(4, dtype=np.float32), {}

    def step(self, action):
        # reward=1, terminated=False, truncated=True  -> done must NOT be stored as 1
        return np.zeros(4, dtype=np.float32), 1.0, False, True, {}


def test_train_dqn_returns_complete_metrics():
    env = gym.make("CartPole-v1")
    try:
        result = train_dqn(
            env,
            episodes=2,
            hidden_dim=16,
            batch_size=8,
            buffer_capacity=200,
            val_interval=1,
            val_episodes=1,
            seed=0,
            checkpoint_path=None,
        )
    finally:
        env.close()

    required = {
        "q_network", "target_network", "training_rewards", "validation_rewards",
        "losses", "td_errors", "epsilons", "best_episode", "best_val_reward",
        "test_stats", "train_time_sec", "config",
    }
    assert required <= set(result)
    assert len(result["training_rewards"]) == 2
    assert len(result["losses"]) == 2
    assert len(result["epsilons"]) == 2
    assert len(result["validation_rewards"]) >= 1
    assert result["test_stats"]["rewards"]
    assert 0.0 <= result["test_stats"]["mean"] <= 500.0
    assert isinstance(result["q_network"], DQN)


def test_truncation_is_not_stored_as_done(tmp_path):
    """A time-limit truncation must not teach the agent that the state is terminal."""
    env = _OneStepTruncatedEnv()
    result = train_dqn(
        env,
        episodes=8,
        hidden_dim=8,
        batch_size=8,
        buffer_capacity=8,
        val_interval=100,
        val_episodes=1,
        seed=1,
        checkpoint_path=tmp_path / "best.pth",
    )
    buffer = result["replay_buffer"]
    assert len(buffer) == 8
    dones = buffer.sample(8)[4]
    assert np.all(dones == 0.0), "truncated transitions were stored as terminal"


def test_save_load_roundtrip(tmp_path):
    net = DQN(4, 2, hidden_dim=32)
    path = tmp_path / "model.pth"
    save_model(
        net,
        path,
        training_rewards=[1.0, 2.0, 3.0],
        validation_rewards=[(0, 10.0)],
        config={"hidden_dim": 32, "lr": 1e-3},
    )
    loaded, train_hist, val_hist, config = load_model(path)

    assert train_hist == [1.0, 2.0, 3.0]
    assert val_hist == [(0, 10.0)]
    assert config["hidden_dim"] == 32
    assert all(torch.equal(a, b) for a, b in zip(net.parameters(), loaded.parameters()))

    states = torch.randn(16, 4)
    net.eval()
    loaded.eval()
    with torch.no_grad():
        assert torch.equal(net(states), loaded(states))


def test_greedy_action_does_not_consume_rng():
    """epsilon=0 must be a pure function of the network, with no RNG side effects."""
    net = DQN(4, 2, hidden_dim=16)
    np.random.seed(123)
    before = np.random.get_state()
    net.act(np.zeros(4, dtype=np.float32), epsilon=0.0)
    after = np.random.get_state()
    assert before[0] == after[0]
    assert np.array_equal(before[1], after[1])
    assert before[2:] == after[2:]


def test_train_episode_smoke():
    env = gym.make("CartPole-v1")
    net = DQN(4, 2, hidden_dim=16)
    target = DQN(4, 2, hidden_dim=16)
    target.load_state_dict(net.state_dict())
    optimizer = torch.optim.Adam(net.parameters(), lr=1e-3)
    from replay_buffer import ReplayBuffer

    buffer = ReplayBuffer(1000, seed=0, num_actions=2)
    try:
        out = train_episode(
            env, net, target, optimizer, buffer,
            batch_size=8, gamma=0.99, epsilon=1.0,
        )
    finally:
        env.close()

    assert out["reward"] >= 1.0
    assert out["steps"] >= 0
    assert np.isfinite(out["loss"]) or np.isnan(out["loss"])
