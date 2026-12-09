"""
Tests for target_validation.py  (run:  python test_target_validation.py   or   pytest -q)

Uses the DQN class exactly as given in the project PDF (Task 2.2), so the tests do not
depend on teammates' work.
"""
import os
import tempfile

import numpy as np
import torch
import torch.nn as nn

from target_validation import (
    BestModelTracker, TargetUpdater, create_target_network, final_evaluation,
    hard_update, make_eval_env, soft_update, validate_agent,
)


# ---- DQN copied from the project PDF (Task 2.2) ---------------------------- #
class DQN(nn.Module):
    def __init__(self, state_dim, action_dim, hidden_dim=128):
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(state_dim, hidden_dim), nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim), nn.ReLU(),
            nn.Linear(hidden_dim, action_dim))

    def forward(self, x):
        return self.network(x)

    def act(self, state, epsilon=0.0):
        if np.random.random() < epsilon:
            return np.random.randint(self.network[-1].out_features)
        with torch.no_grad():
            q = self.forward(torch.FloatTensor(state).unsqueeze(0))
            return q.argmax().item()


def weights_equal(a, b):
    return all(torch.equal(p, q) for p, q in zip(a.parameters(), b.parameters()))


def perturb(net):
    with torch.no_grad():
        for p in net.parameters():
            p.add_(torch.randn_like(p))


# ---- target network -------------------------------------------------------- #
def test_target_is_independent_frozen_copy():
    q = DQN(4, 2)
    t = create_target_network(q)
    assert t is not q
    assert weights_equal(q, t)
    assert not t.training
    assert all(not p.requires_grad for p in t.parameters())
    perturb(q)                              # changing Q must NOT change the target
    assert not weights_equal(q, t)


def test_hard_update_syncs_weights():
    q = DQN(4, 2)
    t = create_target_network(q)
    perturb(q)
    hard_update(t, q)
    assert weights_equal(q, t)
    assert all(not p.requires_grad for p in t.parameters())   # still frozen


def test_soft_update():
    q, t = DQN(4, 2), DQN(4, 2)
    before = [p.clone() for p in t.parameters()]
    soft_update(t, q, tau=0.25)
    for b, tp, qp in zip(before, t.parameters(), q.parameters()):
        assert torch.allclose(tp, 0.25 * qp + 0.75 * b, atol=1e-6)
    soft_update(t, q, tau=1.0)               # tau=1 == hard update
    assert weights_equal(q, t)


def test_works_with_other_architectures():
    deep = nn.Sequential(nn.Linear(4, 256), nn.ReLU(), nn.Linear(256, 64), nn.ReLU(),
                         nn.Linear(64, 2))
    t = create_target_network(deep)
    assert weights_equal(deep, t)


def test_updater_episode_schedule():
    q = DQN(4, 2)
    t = create_target_network(q)
    up = TargetUpdater(q, t, mode="hard", unit="episode", freq=10)
    synced = [e for e in range(31) if up.on_episode_end(e)]
    assert synced == [0, 10, 20, 30]         # same as `episode % 10 == 0`
    assert up.num_syncs == 4
    assert all(not up.on_step() for _ in range(50))   # steps never sync in this mode


def test_updater_step_schedule():
    q = DQN(4, 2)
    t = create_target_network(q)
    up = TargetUpdater(q, t, mode="hard", unit="step", freq=5)
    synced = [i + 1 for i in range(20) if up.on_step()]
    assert synced == [5, 10, 15, 20]


def test_updater_soft_moves_every_step():
    q = DQN(4, 2)
    t = create_target_network(q)
    perturb(q)
    up = TargetUpdater(q, t, mode="soft", tau=0.5)
    for _ in range(40):
        up.on_step()
    assert all(torch.allclose(a, b, atol=1e-4) for a, b in zip(t.parameters(), q.parameters()))


# ---- validation ------------------------------------------------------------ #
class SpyDQN(DQN):
    """Records every epsilon passed to act()."""
    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        self.epsilons = []

    def act(self, state, epsilon=0.0):
        self.epsilons.append(epsilon)
        return super().act(state, epsilon)


def test_validation_is_greedy_and_restores_mode():
    env = make_eval_env()
    q = SpyDQN(4, 2)
    q.train()
    validate_agent(env, q, episodes=3)
    assert q.epsilons and all(e == 0.0 for e in q.epsilons)   # NO exploration
    assert q.training                                          # mode restored
    q.eval()
    validate_agent(env, q, episodes=1)
    assert not q.training
    env.close()


def test_validation_returns_python_float_and_valid_range():
    env = make_eval_env()
    q = DQN(4, 2)
    mean = validate_agent(env, q, episodes=5)
    assert isinstance(mean, float)
    assert 8 <= mean <= 500
    stats = validate_agent(env, q, episodes=5, return_stats=True)
    assert set(["mean", "std", "min", "max", "rewards", "solved"]) <= set(stats)
    assert len(stats["rewards"]) == 5
    env.close()


def test_validation_is_reproducible_with_seed():
    env = make_eval_env()
    q = DQN(4, 2)
    a = validate_agent(env, q, episodes=5, seed=123)
    b = validate_agent(env, q, episodes=5, seed=123)
    assert a == b                             # greedy + same seeds => identical
    env.close()


def test_validation_does_not_change_weights():
    env = make_eval_env()
    q = DQN(4, 2)
    snapshot = [p.clone() for p in q.parameters()]
    validate_agent(env, q, episodes=3)
    assert all(torch.equal(s, p) for s, p in zip(snapshot, q.parameters()))
    env.close()


def test_final_evaluation():
    stats = final_evaluation(DQN(4, 2), episodes=5)
    assert len(stats["rewards"]) == 5


# ---- best-model tracker ---------------------------------------------------- #
def test_best_model_tracker():
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "best.pth")
        tracker = BestModelTracker(path)
        q = DQN(4, 2)
        assert tracker.update(0, 20.0, q) is True
        saved = [p.clone() for p in q.parameters()]
        perturb(q)
        assert tracker.update(50, 10.0, q) is False           # worse -> not saved
        assert tracker.update(100, 150.0, q) is True          # better -> saved
        assert tracker.best_episode == 100 and tracker.best_reward == 150.0
        fresh = DQN(4, 2)
        tracker.load_best(fresh)
        assert weights_equal(fresh, q) and not all(
            torch.equal(s, p) for s, p in zip(saved, fresh.parameters()))


if __name__ == "__main__":
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for t in tests:
        t()
        print("PASS", t.__name__)
    print(f"\nAll {len(tests)} tests passed.")
