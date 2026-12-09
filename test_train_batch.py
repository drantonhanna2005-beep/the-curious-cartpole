"""
test_train_batch.py
===================
Integration & Unit tests for train_batch (Miran Nageh)
Run using: python test_train_batch.py
"""

import copy
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

from dqn import DQN
from replay_buffer import ReplayBuffer
from train_batch import train_batch


def _make_fixed_q_net(q_values):
    """Helper: Create a DQN whose output equals q_values for any input."""
    net = DQN(4, 2)
    with torch.no_grad():
        for p in net.parameters():
            p.zero_()
        net.network[-1].bias.copy_(torch.tensor(q_values, dtype=torch.float32))
    return net


def test_done_one_zeros_future_term():
    """1. Verify that done=1.0 zeroes out future reward term gamma * max Q(s')."""
    q_net = _make_fixed_q_net([0.0, 0.0])
    target_net = _make_fixed_q_net([100.0, 100.0])  # High future Q-value
    target_net.eval()
    for p in target_net.parameters():
        p.requires_grad_(False)

    buf = ReplayBuffer(capacity=10, seed=0, num_actions=2)
    for _ in range(4):
        buf.push(np.zeros(4, dtype=np.float32), 0, 1.0, np.ones(4, dtype=np.float32), True)

    optimizer = optim.SGD(q_net.parameters(), lr=0.0)
    loss, td_err = train_batch(
        q_net, target_net, optimizer, buf, batch_size=4, gamma=0.99, return_td_error=True
    )
    # Target should be reward (1.0) since done=1.0. Current Q is 0.0 -> loss = (1-0)^2 = 1.0
    assert np.isclose(loss, 1.0, atol=1e-6)
    assert torch.allclose(td_err, torch.ones_like(td_err))


def test_q_network_updates_while_target_network_stays_unchanged():
    """2. Verify q_network receives gradients & updates weights while target_network stays frozen."""
    q_net = DQN(4, 2, hidden_dim=32)
    target_net = copy.deepcopy(q_net)
    target_net.eval()
    for p in target_net.parameters():
        p.requires_grad_(False)

    buf = ReplayBuffer(capacity=64, seed=1, num_actions=2)
    rng = np.random.default_rng(1)
    for _ in range(32):
        s = rng.normal(size=4).astype(np.float32)
        ns = rng.normal(size=4).astype(np.float32)
        buf.push(s, int(rng.integers(2)), 1.0, ns, False)

    q_before = [p.clone() for p in q_net.parameters()]
    t_before = [p.clone() for p in target_net.parameters()]

    optimizer = optim.Adam(q_net.parameters(), lr=1e-3)
    loss = train_batch(q_net, target_net, optimizer, buf, batch_size=16, gamma=0.99)

    assert np.isfinite(loss)
    # Check q_network updated and has gradients
    assert any(not torch.equal(b, a.data) for b, a in zip(q_before, q_net.parameters()))
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in q_net.parameters())
    # Check target_network remains unchanged with no gradients
    assert all(torch.equal(b, a.data) for b, a in zip(t_before, target_net.parameters()))
    assert all(p.grad is None for p in target_net.parameters())


def test_loss_decreases_on_repeated_batch():
    """3. Verify loss decreases over repeated training iterations on a fixed batch."""
    q_net = DQN(4, 2, hidden_dim=64)
    target_net = copy.deepcopy(q_net)
    target_net.eval()
    for p in target_net.parameters():
        p.requires_grad_(False)

    buf = ReplayBuffer(capacity=64, seed=2, num_actions=2)
    rng = np.random.default_rng(2)
    for _ in range(32):
        s = rng.normal(size=4).astype(np.float32)
        ns = rng.normal(size=4).astype(np.float32)
        buf.push(s, int(rng.integers(2)), 1.0, ns, False)

    optimizer = optim.Adam(q_net.parameters(), lr=5e-3)
    first_loss = train_batch(q_net, target_net, optimizer, buf, batch_size=16, gamma=0.99)
    last_loss = first_loss
    for _ in range(39):
        last_loss = train_batch(q_net, target_net, optimizer, buf, batch_size=16, gamma=0.99)

    assert last_loss < first_loss


def test_raises_when_buffer_has_fewer_than_batch_size():
    """4. Verify ValueError is raised when sampling more items than stored in the buffer."""
    q_net = DQN(4, 2)
    target_net = copy.deepcopy(q_net)
    optimizer = optim.Adam(q_net.parameters(), lr=1e-3)
    buf = ReplayBuffer(capacity=10, num_actions=2)
    buf.push(np.zeros(4, dtype=np.float32), 0, 1.0, np.zeros(4, dtype=np.float32), False)

    try:
        train_batch(q_net, target_net, optimizer, buf, batch_size=4, gamma=0.99)
        assert False, "Should have raised ValueError"
    except ValueError:
        pass


if __name__ == "__main__":
    tests = [
        test_done_one_zeros_future_term,
        test_q_network_updates_while_target_network_stays_unchanged,
        test_loss_decreases_on_repeated_batch,
        test_raises_when_buffer_has_fewer_than_batch_size,
    ]
    for test_fn in tests:
        test_fn()
        print("PASS", test_fn.__name__)

    print("\nAll integration tests passed successfully!")