"""
test_architectures.py
=====================
Unit and integration tests for Member 8 (Anton) - architectures.py
Run: pytest test_architectures.py -v
"""

import copy
import math
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import pytest
import torch
import torch.nn as nn
import torch.optim as optim

_THIS_DIR = Path(__file__).resolve().parent
_REPO_ROOT = _THIS_DIR.parent
if (_REPO_ROOT / "dqn.py").exists() and str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

from architectures import (
    ARCHITECTURES,
    DeepDQN,
    ShallowDQN,
    WideDQN,
    build_architecture,
    count_parameters,
    summarize_architecture,
)
from architecture_comparison import (
    EXTERNAL_VERIFICATION_SEED_START,
    FINAL_EVAL_SEED_START,
    VAL_SEED_START,
    compare_architectures,
    select_best_run_by_validation,
    validate_disjoint_seed_ranges,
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


# ---------------- Regression Tests: Validation-Only Selection ---------------- #
def test_select_best_run_uses_validation_not_final_eval():
    """
    Regression test for test-set leakage:
    Run A has higher validation score but lower final-test score.
    Run B has lower validation score but higher final-test score.
    Selection MUST choose Run A.
    """
    state_a = {"weight": torch.tensor([1.0])}
    state_b = {"weight": torch.tensor([2.0])}
    run_a = {
        "seed": 123,
        "best_val_reward": 485.0,
        "best_episode": 250,
        "final_eval_mean": 410.0,
        "final_eval_std": 45.0,
        "best_state_dict": state_a,
    }
    run_b = {
        "seed": 42,
        "best_val_reward": 460.0,
        "best_episode": 300,
        "final_eval_mean": 500.0,
        "final_eval_std": 0.0,
        "best_state_dict": state_b,
    }

    selected = select_best_run_by_validation([run_b, run_a])
    assert selected is run_a
    assert selected["seed"] == 123
    assert torch.equal(selected["best_state_dict"]["weight"], state_a["weight"])


def test_select_best_run_ignores_missing_or_nan_test_metrics():
    """Selection must not read or require final-test metrics."""
    run_a = {"seed": 42, "best_val_reward": 350.0, "best_state_dict": {"w": torch.tensor([1.0])}}
    run_b = {
        "seed": 123,
        "best_val_reward": 300.0,
        "final_eval_mean": float("nan"),
        "best_state_dict": {"w": torch.tensor([2.0])},
    }
    selected = select_best_run_by_validation([run_b, run_a])
    assert selected is run_a


def test_select_best_run_deterministic_tie_breaking_by_ascending_seed():
    """When best_val_reward ties, smaller seed must win regardless of list order."""
    run_456 = {"seed": 456, "best_val_reward": 500.0, "best_state_dict": {"w": torch.tensor([4.0])}}
    run_42 = {"seed": 42, "best_val_reward": 500.0, "best_state_dict": {"w": torch.tensor([1.0])}}
    run_123 = {"seed": 123, "best_val_reward": 500.0, "best_state_dict": {"w": torch.tensor([2.0])}}

    selected = select_best_run_by_validation([run_456, run_123, run_42])
    assert selected["seed"] == 42


@pytest.mark.parametrize(
    "bad_runs",
    [
        [],
        ["not_a_dict"],
        [{"seed": 42, "best_state_dict": {"w": torch.tensor([1.0])}}],
        [{"seed": 42, "best_val_reward": None, "best_state_dict": {"w": torch.tensor([1.0])}}],
        [{"seed": 42, "best_val_reward": float("nan"), "best_state_dict": {"w": torch.tensor([1.0])}}],
        [{"seed": 42, "best_val_reward": float("inf"), "best_state_dict": {"w": torch.tensor([1.0])}}],
        [{"seed": 42, "best_val_reward": 100.0, "best_state_dict": None}],
    ],
)
def test_select_best_run_rejects_invalid_inputs(bad_runs):
    with pytest.raises(ValueError):
        select_best_run_by_validation(bad_runs)


def test_seed_split_ranges_are_disjoint():
    ranges = validate_disjoint_seed_ranges(
        seeds=(42, 123, 456),
        episodes=350,
        val_seed_start=VAL_SEED_START,
        val_episodes=10,
        final_eval_seed_start=FINAL_EVAL_SEED_START,
        final_eval_episodes=20,
    )
    assert ranges["validation"] == (10000, 10009)
    assert ranges["final_eval"] == (20000, 20019)
    assert ranges["train"] == (42000, 456349)
    assert EXTERNAL_VERIFICATION_SEED_START == 30000
    assert ranges["final_eval"][1] < EXTERNAL_VERIFICATION_SEED_START

    # Overlapping training and validation seeds (seed=10 -> 10000..10009) must raise
    with pytest.raises(ValueError):
        validate_disjoint_seed_ranges(seeds=(10,), episodes=5, val_seed_start=10000, val_episodes=10)


# ---------------- Lightweight End-to-End Smoke Test ---------------- #
def test_compare_architectures_smoke_end_to_end(tmp_path):
    seeds = (42, 123)
    episodes = 6
    val_episodes = 2
    final_eval_episodes = 3

    summary_df, all_runs, best_arch = compare_architectures(
        seeds=seeds,
        episodes=episodes,
        output_dir=str(tmp_path),
        val_interval=3,
        val_episodes=val_episodes,
        final_eval_episodes=final_eval_episodes,
    )

    assert best_arch in ARCHITECTURES
    assert len(summary_df) == 3

    expected_summary_cols = {
        "Rank",
        "Architecture",
        "Layer_Dims",
        "Hidden_Layers",
        "Parameters",
        "Selected_Checkpoint_Seed",
        "Selected_Checkpoint_Best_Val",
        "Final_Eval_Mean",
        "Final_Eval_Std",
        "Pooled_Eval_Episode_Mean",
        "Pooled_Eval_Episode_Std",
        "Best_Val_Mean",
        "Final_Train_MA20",
        "Avg_Ep_to_195",
        "Solved_195_Rate",
        "Avg_Ep_to_475",
        "Solved_475_Rate",
        "Avg_Train_Time_s",
        "Reward_per_1k_Params",
    }
    assert expected_summary_cols.issubset(set(summary_df.columns))

    # Check all expected output files exist
    for fname in (
        "architecture_summary.csv",
        "per_seed_results.csv",
        "final_eval_episodes.csv",
        "learning_curves.csv",
        "architecture_learning_curves.png",
        "architecture_summary_comparison.png",
    ):
        assert (tmp_path / fname).exists(), f"Missing output file: {fname}"

    per_seed_df = pd.read_csv(tmp_path / "per_seed_results.csv")
    assert len(per_seed_df) == len(ARCHITECTURES) * len(seeds)
    assert set(per_seed_df.columns) >= {
        "Architecture",
        "Seed",
        "Parameters",
        "Best_Val_Reward",
        "Best_Val_Episode",
        "Selected_For_Checkpoint",
        "Final_Eval_Mean",
        "Final_Eval_Std",
        "Train_Time_s",
    }

    ep_df = pd.read_csv(tmp_path / "final_eval_episodes.csv")
    assert len(ep_df) == len(ARCHITECTURES) * len(seeds) * final_eval_episodes
    assert list(ep_df.columns) == [
        "Architecture",
        "Training_Seed",
        "Eval_Episode_Index",
        "Env_Reset_Seed",
        "Episode_Reward",
    ]
    assert set(ep_df["Env_Reset_Seed"].unique()) == {20000, 20001, 20002}

    # Verify checkpoints load, match validation selection, and carry transparent metadata
    for name in ARCHITECTURES:
        ckpt_path = tmp_path / "checkpoints" / f"{name.lower()}_best.pth"
        assert ckpt_path.exists()
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        assert ckpt["arch_name"] == name
        assert ckpt["selection_metric"] == "best_val_reward"
        assert ckpt["tie_breaker"] == "ascending_seed"
        assert math.isfinite(ckpt["best_val_reward"])
        assert "config" in ckpt and ckpt["config"]["episodes"] == episodes
        assert "provenance" in ckpt and "torch_version" in ckpt["provenance"]

        expected_run = select_best_run_by_validation(all_runs[name])
        assert ckpt["seed"] == expected_run["seed"]
        for k, v in expected_run["best_state_dict"].items():
            assert torch.equal(ckpt["model_state_dict"][k], v)

        model = build_architecture(name)
        model.load_state_dict(ckpt["model_state_dict"])
        out = model(torch.randn(4))
        assert out.shape == (2,)
