"""
architecture_comparison.py
==========================
Member 8 (Anton) - Neural Network Architecture Comparison
Project: The Curious CartPole - Mastering Balance with Q-Learning (Stage 5, Task 5.2)

Compares three DQN architectures under identical, controlled conditions:
  - ShallowDQN : 4 -> 128 -> 128 -> 2        (17,410 params)
  - DeepDQN    : 4 -> 256 -> 128 -> 64 -> 2  (42,562 params)
  - WideDQN    : 4 -> 512 -> 2               ( 3,586 params)

Integrates seamlessly with teammates' modules (`dqn.py`, `train_batch.py`, and
optional `replay_buffer.py` / `target_validation.py` when present in the project).
"""

import argparse
import copy
import math
import os
import platform
import random
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

_THIS_DIR = Path(__file__).resolve().parent
_REPO_ROOT = _THIS_DIR.parent
if (_REPO_ROOT / "dqn.py").exists() and str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import gymnasium as gym
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.optim as optim

from architectures import ARCHITECTURES, build_architecture, count_parameters, summarize_architecture
from train_batch import train_batch

# Explicit, disjoint environment reset seed ranges for experimental splits:
# - Training resets: seed * 1000 + episode (e.g. 42000..42349, 123000..123349, 456000..456349)
# - Validation resets: VAL_SEED_START + i (10000..10009 for 10 episodes)
# - Held-out final evaluation resets: FINAL_EVAL_SEED_START + i (20000..20019 for 20 episodes)
# - External verification (run_project.py): 30000..30029
VAL_SEED_START = 10000
FINAL_EVAL_SEED_START = 20000
EXTERNAL_VERIFICATION_SEED_START = 30000

# Use Tarek's ReplayBuffer if available in the merged repo, else compatible fallback
try:
    from replay_buffer import ReplayBuffer  # type: ignore
except ImportError:
    class ReplayBuffer:
        """Circular experience replay buffer matching Tarek's exact interface."""

        def __init__(self, capacity: int, seed: Optional[int] = None, num_actions: Optional[int] = None):
            self.capacity = capacity
            self.num_actions = num_actions
            self.rng = np.random.default_rng(seed)
            self.position = 0
            self.size = 0
            self.states = None
            self.actions = np.empty(capacity, dtype=np.int64)
            self.rewards = np.empty(capacity, dtype=np.float32)
            self.next_states = None
            self.dones = np.empty(capacity, dtype=np.float32)

        def push(self, state, action, reward, next_state, done):
            s = np.asarray(state, dtype=np.float32)
            ns = np.asarray(next_state, dtype=np.float32)
            if self.states is None:
                dim = s.shape[0]
                self.states = np.empty((self.capacity, dim), dtype=np.float32)
                self.next_states = np.empty((self.capacity, dim), dtype=np.float32)
            self.states[self.position] = s
            self.actions[self.position] = int(action)
            self.rewards[self.position] = float(reward)
            self.next_states[self.position] = ns
            self.dones[self.position] = float(done)
            self.position = (self.position + 1) % self.capacity
            self.size = min(self.size + 1, self.capacity)

        def sample(self, batch_size: int):
            if batch_size > self.size:
                raise ValueError(f"Cannot sample {batch_size} from {self.size} transitions.")
            idx = self.rng.choice(self.size, size=batch_size, replace=False)
            return (
                self.states[idx].copy(),
                self.actions[idx].copy(),
                self.rewards[idx].copy(),
                self.next_states[idx].copy(),
                self.dones[idx].copy(),
            )

        def __len__(self) -> int:
            return self.size


# Use Ali's target_validation helpers if available in the merged repo, else compatible fallback
try:
    from target_validation import create_target_network, make_eval_env, validate_agent  # type: ignore
except ImportError:
    def create_target_network(q_network: torch.nn.Module) -> torch.nn.Module:
        target = copy.deepcopy(q_network)
        target.eval()
        for p in target.parameters():
            p.requires_grad_(False)
        return target

    def make_eval_env(env_id: str = "CartPole-v1"):
        return gym.make(env_id)

    def validate_agent(env, q_network, episodes: int = 10, seed: int = 10000) -> float:
        was_training = q_network.training
        q_network.eval()
        rewards = []
        for i in range(episodes):
            state, _ = env.reset(seed=seed + i)
            ep_reward = 0.0
            done = False
            while not done:
                action = q_network.act(state, epsilon=0.0)
                state, reward, terminated, truncated, _ = env.step(action)
                ep_reward += reward
                done = terminated or truncated
            rewards.append(ep_reward)
        if was_training:
            q_network.train()
        return float(np.mean(rewards))


def set_global_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def validate_disjoint_seed_ranges(
    seeds: Sequence[int],
    episodes: int,
    val_seed_start: int = VAL_SEED_START,
    val_episodes: int = 10,
    final_eval_seed_start: int = FINAL_EVAL_SEED_START,
    final_eval_episodes: int = 20,
) -> Dict[str, Tuple[int, int]]:
    """
    Verify that training, validation, and held-out final evaluation reset seed
    ranges are pairwise disjoint, and return the seed-range summary.
    """
    if not seeds:
        raise ValueError("seeds must be non-empty.")
    if episodes <= 0 or val_episodes <= 0 or final_eval_episodes <= 0:
        raise ValueError("episodes, val_episodes, and final_eval_episodes must be positive.")

    train_seeds = {int(s) * 1000 + ep for s in seeds for ep in range(episodes)}
    val_seeds = {val_seed_start + i for i in range(val_episodes)}
    final_eval_seeds = {final_eval_seed_start + i for i in range(final_eval_episodes)}

    if train_seeds & val_seeds:
        raise ValueError(
            f"Training seeds overlap with validation seeds: {sorted(train_seeds & val_seeds)[:5]}"
        )
    if train_seeds & final_eval_seeds:
        raise ValueError(
            f"Training seeds overlap with final evaluation seeds: {sorted(train_seeds & final_eval_seeds)[:5]}"
        )
    if val_seeds & final_eval_seeds:
        raise ValueError(
            f"Validation seeds overlap with final evaluation seeds: {sorted(val_seeds & final_eval_seeds)[:5]}"
        )

    return {
        "train": (min(train_seeds), max(train_seeds)),
        "validation": (min(val_seeds), max(val_seeds)),
        "final_eval": (min(final_eval_seeds), max(final_eval_seeds)),
    }


def select_best_run_by_validation(runs: Sequence[Dict]) -> Dict:
    """
    Select the best training-seed run using validation performance only.

    Selection maximizes `best_val_reward` and breaks ties deterministically by
    ascending `seed`. Held-out test metrics (`final_eval_mean`, `final_eval_std`,
    `final_eval_rewards`) are never inspected.
    """
    if not runs:
        raise ValueError("Cannot select best run from an empty sequence of runs.")

    validated_keys: List[Tuple[float, int, int]] = []
    for idx, run in enumerate(runs):
        if not isinstance(run, dict):
            raise ValueError(f"Run at index {idx} must be a dict, got {type(run).__name__}.")
        if "best_val_reward" not in run or "seed" not in run or "best_state_dict" not in run:
            raise ValueError(
                f"Run at index {idx} is missing required keys "
                "('best_val_reward', 'seed', 'best_state_dict')."
            )
        val_score = run["best_val_reward"]
        if val_score is None or isinstance(val_score, bool):
            raise ValueError(f"Run at index {idx} has invalid best_val_reward: {val_score!r}.")
        val_float = float(val_score)
        if not math.isfinite(val_float):
            raise ValueError(f"Run at index {idx} has non-finite best_val_reward: {val_float!r}.")
        if run["best_state_dict"] is None:
            raise ValueError(f"Run at index {idx} has None best_state_dict.")
        seed_val = int(run["seed"])
        validated_keys.append((-val_float, seed_val, idx))

    _, _, best_idx = min(validated_keys)
    return runs[best_idx]


def train_single_architecture(
    arch_name: str,
    seed: int = 42,
    episodes: int = 350,
    lr: float = 1e-3,
    gamma: float = 0.99,
    batch_size: int = 64,
    buffer_capacity: int = 10000,
    target_update_freq: int = 10,
    epsilon_start: float = 1.0,
    epsilon_end: float = 0.01,
    epsilon_decay: float = 140.0,
    val_interval: int = 25,
    val_episodes: int = 10,
    val_seed_start: int = VAL_SEED_START,
    final_eval_episodes: int = 20,
    final_eval_seed_start: int = FINAL_EVAL_SEED_START,
) -> Dict:
    """Train one architecture for one seed and return full learning curves & metrics."""
    validate_disjoint_seed_ranges(
        seeds=[seed],
        episodes=episodes,
        val_seed_start=val_seed_start,
        val_episodes=val_episodes,
        final_eval_seed_start=final_eval_seed_start,
        final_eval_episodes=final_eval_episodes,
    )
    set_global_seed(seed)
    env = gym.make("CartPole-v1")
    eval_env = make_eval_env()

    try:
        state_dim = env.observation_space.shape[0]
        action_dim = env.action_space.n

        q_network = build_architecture(arch_name, state_dim=state_dim, action_dim=action_dim)
        target_network = create_target_network(q_network)
        optimizer = optim.Adam(q_network.parameters(), lr=lr)
        replay_buffer = ReplayBuffer(buffer_capacity, seed=seed, num_actions=action_dim)

        training_rewards: List[float] = []
        validation_rewards: List[Tuple[int, float]] = []
        losses: List[float] = []

        best_val_reward = -float("inf")
        best_state_dict = copy.deepcopy(q_network.state_dict())
        best_episode = 0

        t0 = time.perf_counter()

        for episode in range(episodes):
            epsilon = epsilon_end + (epsilon_start - epsilon_end) * np.exp(-episode / epsilon_decay)
            state, _ = env.reset(seed=seed * 1000 + episode)
            ep_reward = 0.0
            ep_losses: List[float] = []
            done = False

            while not done:
                action = q_network.act(state, epsilon=float(epsilon))
                next_state, reward, terminated, truncated, _ = env.step(action)

                # Tarek's contract: store terminated (not truncated) so 500-step cap isn't penalized
                replay_buffer.push(state, action, reward, next_state, terminated)
                state = next_state
                ep_reward += reward
                done = terminated or truncated

                if len(replay_buffer) >= batch_size:
                    loss = train_batch(
                        q_network, target_network, optimizer, replay_buffer, batch_size, gamma
                    )
                    ep_losses.append(loss)

            if episode % target_update_freq == 0:
                target_network.load_state_dict(q_network.state_dict())

            training_rewards.append(float(ep_reward))
            losses.append(float(np.mean(ep_losses)) if ep_losses else 0.0)

            if episode % val_interval == 0 or episode == episodes - 1:
                val_r = validate_agent(eval_env, q_network, episodes=val_episodes, seed=val_seed_start)
                validation_rewards.append((episode, float(val_r)))
                if val_r >= best_val_reward:
                    best_val_reward = float(val_r)
                    best_state_dict = copy.deepcopy(q_network.state_dict())
                    best_episode = episode

        elapsed = time.perf_counter() - t0

        # Final greedy evaluation using the validation-selected checkpoint (held-out seeds)
        q_network.load_state_dict(best_state_dict)
        final_eval_rewards: List[float] = []
        final_eval_seeds: List[int] = []
        was_training = q_network.training
        q_network.eval()
        try:
            for i in range(final_eval_episodes):
                eval_seed = final_eval_seed_start + i
                state, _ = eval_env.reset(seed=eval_seed)
                ep_r = 0.0
                done = False
                while not done:
                    action = q_network.act(state, epsilon=0.0)
                    state, r, term, trunc, _ = eval_env.step(action)
                    ep_r += float(r)
                    done = term or trunc
                final_eval_rewards.append(ep_r)
                final_eval_seeds.append(eval_seed)
        finally:
            q_network.train(was_training)
    finally:
        env.close()
        eval_env.close()

    # Convergence metrics (20-episode moving average >= 195 and >= 475)
    if len(training_rewards) >= 20:
        ma20 = np.convolve(training_rewards, np.ones(20) / 20.0, mode="valid")
        solve_195 = next((i + 20 for i, v in enumerate(ma20) if v >= 195.0), None)
        solve_475 = next((i + 20 for i, v in enumerate(ma20) if v >= 475.0), None)
    else:
        solve_195 = None
        solve_475 = None
    val_solve_475 = next((ep for ep, vr in validation_rewards if vr >= 475.0), None)
    tail_window = min(20, len(training_rewards))

    return {
        "arch_name": arch_name,
        "seed": int(seed),
        "params": count_parameters(q_network),
        "training_rewards": training_rewards,
        "validation_rewards": validation_rewards,
        "losses": losses,
        "best_val_reward": float(best_val_reward),
        "best_episode": int(best_episode),
        "final_eval_mean": float(np.mean(final_eval_rewards)),
        "final_eval_std": float(np.std(final_eval_rewards, ddof=0)),
        "final_eval_rewards": final_eval_rewards,
        "final_eval_seeds": final_eval_seeds,
        "final_train_mean20": float(np.mean(training_rewards[-tail_window:])),
        "solve_ep_195": solve_195,
        "solve_ep_475": solve_475,
        "val_solve_ep_475": val_solve_475,
        "train_time_sec": float(elapsed),
        "best_state_dict": best_state_dict,
    }


def compare_architectures(
    seeds: Tuple[int, ...] = (42, 123, 456),
    episodes: int = 350,
    output_dir: str = "artifacts",
    val_interval: int = 25,
    val_episodes: int = 10,
    val_seed_start: int = VAL_SEED_START,
    final_eval_episodes: int = 20,
    final_eval_seed_start: int = FINAL_EVAL_SEED_START,
) -> Tuple[pd.DataFrame, Dict[str, List[Dict]], str]:
    """
    Train and compare Shallow, Deep, and Wide DQN across multiple seeds.
    Selects each architecture's saved checkpoint exclusively via validation
    performance (`select_best_run_by_validation`), saves plots, CSVs, and
    checkpoints to `output_dir`.
    Returns: (summary_df, all_runs_dict, best_arch_name)
    """
    validate_disjoint_seed_ranges(
        seeds=seeds,
        episodes=episodes,
        val_seed_start=val_seed_start,
        val_episodes=val_episodes,
        final_eval_seed_start=final_eval_seed_start,
        final_eval_episodes=final_eval_episodes,
    )

    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    ckpt_dir = out_path / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    experiment_config = {
        "env_id": "CartPole-v1",
        "seeds": [int(s) for s in seeds],
        "episodes": int(episodes),
        "lr": 1e-3,
        "gamma": 0.99,
        "batch_size": 64,
        "buffer_capacity": 10000,
        "target_update_freq": 10,
        "epsilon_start": 1.0,
        "epsilon_end": 0.01,
        "epsilon_decay": 140.0,
        "val_interval": int(val_interval),
        "val_episodes": int(val_episodes),
        "val_seed_start": int(val_seed_start),
        "final_eval_episodes": int(final_eval_episodes),
        "final_eval_seed_start": int(final_eval_seed_start),
        "std_ddof": 0,
    }

    all_runs: Dict[str, List[Dict]] = {}
    summary_rows = []
    per_seed_rows = []
    final_eval_episode_rows = []

    for arch_name in ARCHITECTURES:
        print(f"\n{'='*60}\nTraining {arch_name} DQN ({len(seeds)} seeds x {episodes} episodes)\n{'='*60}")
        runs = []

        for seed in seeds:
            res = train_single_architecture(
                arch_name,
                seed=seed,
                episodes=episodes,
                val_interval=val_interval,
                val_episodes=val_episodes,
                val_seed_start=val_seed_start,
                final_eval_episodes=final_eval_episodes,
                final_eval_seed_start=final_eval_seed_start,
            )
            runs.append(res)
            print(
                f"  [Seed {seed}] Params={res['params']:,} | "
                f"BestVal={res['best_val_reward']:.1f} (ep {res['best_episode']}) | "
                f"FinalEval{final_eval_episodes}={res['final_eval_mean']:.1f}±{res['final_eval_std']:.1f} | "
                f"MA195={res['solve_ep_195']} | Time={res['train_time_sec']:.1f}s"
            )

        best_overall_run = select_best_run_by_validation(runs)
        all_runs[arch_name] = runs
        print(
            f"  -> Validation-selected checkpoint: Seed {best_overall_run['seed']} "
            f"(BestVal={best_overall_run['best_val_reward']:.1f} at ep {best_overall_run['best_episode']})"
        )

        # Save validation-selected best checkpoint for this architecture
        torch.save(
            {
                "arch_name": arch_name,
                "seed": int(best_overall_run["seed"]),
                "model_state_dict": best_overall_run["best_state_dict"],
                "best_val_reward": float(best_overall_run["best_val_reward"]),
                "best_episode": int(best_overall_run["best_episode"]),
                "selection_metric": "best_val_reward",
                "tie_breaker": "ascending_seed",
                "final_eval_mean": float(best_overall_run["final_eval_mean"]),
                "final_eval_std_episode": float(best_overall_run["final_eval_std"]),
                "config": experiment_config,
                "provenance": {
                    "torch_version": torch.__version__,
                    "gymnasium_version": gym.__version__,
                    "python_version": platform.python_version(),
                    "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                },
            },
            ckpt_dir / f"{arch_name.lower()}_best.pth",
        )

        # Per-seed and per-episode records
        for r in runs:
            per_seed_rows.append(
                {
                    "Architecture": arch_name,
                    "Seed": int(r["seed"]),
                    "Parameters": int(r["params"]),
                    "Best_Val_Reward": round(float(r["best_val_reward"]), 2),
                    "Best_Val_Episode": int(r["best_episode"]),
                    "Selected_For_Checkpoint": bool(r["seed"] == best_overall_run["seed"]),
                    "Final_Eval_Mean": round(float(r["final_eval_mean"]), 2),
                    "Final_Eval_Std": round(float(r["final_eval_std"]), 2),
                    "Final_Train_MA20": round(float(r["final_train_mean20"]), 2),
                    "Solve_Ep_195": r["solve_ep_195"],
                    "Solve_Ep_475": r["solve_ep_475"],
                    "Val_Solve_Ep_475": r["val_solve_ep_475"],
                    "Train_Time_s": round(float(r["train_time_sec"]), 2),
                }
            )
            for eval_idx, (env_seed, ep_reward) in enumerate(
                zip(r["final_eval_seeds"], r["final_eval_rewards"])
            ):
                final_eval_episode_rows.append(
                    {
                        "Architecture": arch_name,
                        "Training_Seed": int(r["seed"]),
                        "Eval_Episode_Index": int(eval_idx),
                        "Env_Reset_Seed": int(env_seed),
                        "Episode_Reward": float(ep_reward),
                    }
                )

        # Aggregate metrics across seeds (population std ddof=0 over training-seed means)
        # and pooled across all evaluation episodes (repeated fixed test seeds across training seeds)
        model_meta = summarize_architecture(build_architecture(arch_name))
        final_evals = [r["final_eval_mean"] for r in runs]
        pooled_eval_episodes = np.concatenate([r["final_eval_rewards"] for r in runs])
        best_vals = [r["best_val_reward"] for r in runs]
        final_trains = [r["final_train_mean20"] for r in runs]
        times = [r["train_time_sec"] for r in runs]
        s195 = [r["solve_ep_195"] for r in runs if r["solve_ep_195"] is not None]
        s475 = [r["solve_ep_475"] for r in runs if r["solve_ep_475"] is not None]

        summary_rows.append(
            {
                "Architecture": arch_name,
                "Layer_Dims": " -> ".join(map(str, model_meta["layer_dims"])),
                "Hidden_Layers": model_meta["num_hidden_layers"],
                "Parameters": model_meta["total_params"],
                "Selected_Checkpoint_Seed": int(best_overall_run["seed"]),
                "Selected_Checkpoint_Best_Val": round(float(best_overall_run["best_val_reward"]), 2),
                "Final_Eval_Mean": round(float(np.mean(final_evals)), 2),
                "Final_Eval_Std": round(float(np.std(final_evals, ddof=0)), 2),
                "Pooled_Eval_Episode_Mean": round(float(np.mean(pooled_eval_episodes)), 2),
                "Pooled_Eval_Episode_Std": round(float(np.std(pooled_eval_episodes, ddof=0)), 2),
                "Best_Val_Mean": round(float(np.mean(best_vals)), 2),
                "Final_Train_MA20": round(float(np.mean(final_trains)), 2),
                "Avg_Ep_to_195": round(float(np.mean(s195)), 1) if s195 else None,
                "Solved_195_Rate": f"{len(s195)}/{len(runs)}",
                "Avg_Ep_to_475": round(float(np.mean(s475)), 1) if s475 else None,
                "Solved_475_Rate": f"{len(s475)}/{len(runs)}",
                "Avg_Train_Time_s": round(float(np.mean(times)), 2),
                "Reward_per_1k_Params": round(float(np.mean(final_evals)) / (model_meta["total_params"] / 1000.0), 2),
            }
        )

    summary_df = pd.DataFrame(summary_rows)
    # Composite ranking: higher Final_Eval_Mean, lower Final_Eval_Std, faster Avg_Ep_to_195, fewer Parameters
    # Note: NaNs in Avg_Ep_to_195 sort last automatically in pandas sort_values(na_position="last")
    summary_df = summary_df.sort_values(
        by=["Final_Eval_Mean", "Final_Eval_Std", "Avg_Ep_to_195", "Parameters"],
        ascending=[False, True, True, True],
        na_position="last",
    ).reset_index(drop=True)
    summary_df.insert(0, "Rank", range(1, len(summary_df) + 1))

    best_arch = str(summary_df.iloc[0]["Architecture"])
    summary_df.to_csv(out_path / "architecture_summary.csv", index=False)
    pd.DataFrame(per_seed_rows).to_csv(out_path / "per_seed_results.csv", index=False)
    pd.DataFrame(final_eval_episode_rows).to_csv(out_path / "final_eval_episodes.csv", index=False)

    # Save episode-level curves CSV
    curve_rows = []
    for arch_name, runs in all_runs.items():
        for r in runs:
            for ep, (tr, ls) in enumerate(zip(r["training_rewards"], r["losses"])):
                curve_rows.append(
                    {
                        "Architecture": arch_name,
                        "Seed": r["seed"],
                        "Episode": ep,
                        "Train_Reward": tr,
                        "Loss": ls,
                    }
                )
    pd.DataFrame(curve_rows).to_csv(out_path / "learning_curves.csv", index=False)

    _plot_learning_curves(all_runs, out_path / "architecture_learning_curves.png")
    _plot_summary_comparison(summary_df, out_path / "architecture_summary_comparison.png", episodes=episodes)

    print("\n=== Architecture Comparison Summary ===")
    print(summary_df.to_string(index=False))
    print(f"\nBest Overall Architecture (by Final_Eval_Mean): {best_arch}")
    return summary_df, all_runs, best_arch


def _plot_learning_curves(all_runs: Dict[str, List[Dict]], save_path: Path) -> None:
    colors = {"Shallow": "#2563EB", "Deep": "#DC2626", "Wide": "#059669"}
    n_seeds = len(next(iter(all_runs.values())))
    n_eval_eps = len(next(iter(all_runs.values()))[0]["final_eval_rewards"])
    fig, axes = plt.subplots(2, 2, figsize=(14, 10), dpi=150)
    fig.suptitle(
        f"DQN Architecture Comparison: Learning Curves on CartPole-v1 (Mean ± 1 Std across {n_seeds} Seeds)",
        fontsize=14,
        fontweight="bold",
        y=0.98,
    )

    # 1. Training Reward (Moving Average, up to 20 episodes)
    ax = axes[0, 0]
    first_mat_len = len(next(iter(all_runs.values()))[0]["training_rewards"])
    ma_win = min(20, first_mat_len)
    for arch_name, runs in all_runs.items():
        mat = np.array([r["training_rewards"] for r in runs])
        ma_mat = np.array([np.convolve(row, np.ones(ma_win) / ma_win, mode="valid") for row in mat])
        x = np.arange(ma_win, mat.shape[1] + 1)
        mean, std = ma_mat.mean(axis=0), ma_mat.std(axis=0, ddof=0)
        c = colors[arch_name]
        ax.plot(x, mean, color=c, lw=2.2, label=f"{arch_name} ({runs[0]['params']:,} params)")
        ax.fill_between(x, np.clip(mean - std, 0, 500), np.clip(mean + std, 0, 500), color=c, alpha=0.16)
    ax.axhline(195, color="#6B7280", ls="--", lw=1.2, label="v0 Solved (195)")
    ax.axhline(475, color="#111827", ls=":", lw=1.4, label="v1 Solved (475)")
    ax.set_title(f"Training Reward ({ma_win}-Episode Moving Average)", fontweight="bold")
    ax.set_xlabel("Episode")
    ax.set_ylabel("Reward")
    ax.set_ylim(0, 525)
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8.5, loc="upper left")

    # 2. Validation Reward (Greedy, epsilon=0)
    ax = axes[0, 1]
    for arch_name, runs in all_runs.items():
        eps = [p[0] for p in runs[0]["validation_rewards"]]
        vmat = np.array([[p[1] for p in r["validation_rewards"]] for r in runs])
        mean, std = vmat.mean(axis=0), vmat.std(axis=0, ddof=0)
        c = colors[arch_name]
        ax.plot(eps, mean, "o-", color=c, lw=2.2, ms=4.5, label=arch_name)
        ax.fill_between(eps, np.clip(mean - std, 0, 500), np.clip(mean + std, 0, 500), color=c, alpha=0.16)
    ax.axhline(475, color="#111827", ls=":", lw=1.4, label="v1 Solved (475)")
    ax.set_title("Greedy Validation Reward (epsilon = 0.0, Seeds 10000+)", fontweight="bold")
    ax.set_xlabel("Training Episode")
    ax.set_ylabel("Validation Reward")
    ax.set_ylim(0, 525)
    ax.grid(alpha=0.25)
    ax.legend(fontsize=9, loc="lower right")

    # 3. Training Loss (Smoothed, up to 15 episodes)
    ax = axes[1, 0]
    loss_win = min(15, first_mat_len)
    for arch_name, runs in all_runs.items():
        lmat = np.array([r["losses"] for r in runs])
        ma_l = np.array([np.convolve(row, np.ones(loss_win) / loss_win, mode="valid") for row in lmat])
        x = np.arange(loss_win, lmat.shape[1] + 1)
        mean, std = ma_l.mean(axis=0), ma_l.std(axis=0, ddof=0)
        c = colors[arch_name]
        ax.plot(x, mean, color=c, lw=2.0, label=arch_name)
        ax.fill_between(x, np.maximum(mean - std, 0), mean + std, color=c, alpha=0.15)
    ax.set_title(f"Training Loss ({loss_win}-Episode Moving Average)", fontweight="bold")
    ax.set_xlabel("Episode")
    ax.set_ylabel("MSE TD Loss")
    ax.grid(alpha=0.25)
    ax.legend(fontsize=9)

    # 4. Final Greedy Evaluation Distribution (per-seed best-val checkpoints on fixed test seeds)
    ax = axes[1, 1]
    names = list(all_runs.keys())
    data = [np.concatenate([r["final_eval_rewards"] for r in all_runs[n]]) for n in names]
    bp = ax.boxplot(data, tick_labels=names, patch_artist=True, widths=0.45)
    for patch, n in zip(bp["boxes"], names):
        patch.set_facecolor(colors[n])
        patch.set_alpha(0.55)
    for median in bp["medians"]:
        median.set_color("#111827")
        median.set_linewidth(2)
    ax.axhline(475, color="#111827", ls=":", lw=1.4, label="v1 Solved (475)")
    ax.set_title(
        f"Pooled Final Eval ({n_seeds} Seeds × {n_eval_eps} Fixed Test Seeds 20000+)",
        fontweight="bold",
    )
    ax.set_ylabel("Episode Reward")
    ax.set_ylim(0, 525)
    ax.grid(axis="y", alpha=0.25)
    ax.legend(fontsize=9, loc="lower right")

    plt.tight_layout(rect=[0, 0, 1, 0.95])
    plt.savefig(save_path, dpi=180)
    plt.close(fig)


def _plot_summary_comparison(summary_df: pd.DataFrame, save_path: Path, episodes: int = 350) -> None:
    colors = {"Shallow": "#2563EB", "Deep": "#DC2626", "Wide": "#059669"}
    order = ["Wide", "Shallow", "Deep"]
    df = summary_df.set_index("Architecture").loc[order].reset_index()
    bar_colors = [colors[a] for a in df["Architecture"]]

    fig, axes = plt.subplots(1, 3, figsize=(14, 4.6), dpi=150)
    fig.suptitle(
        "Architecture Trade-offs: Capacity vs. Final Performance & Speed",
        fontsize=13,
        fontweight="bold",
        y=0.98,
    )

    # Panel 1: Trainable Parameters
    bars = axes[0].bar(df["Architecture"], df["Parameters"], color=bar_colors, alpha=0.85, width=0.5)
    axes[0].set_title("Model Size (Trainable Parameters)", fontweight="bold")
    axes[0].set_ylabel("Parameters")
    axes[0].grid(axis="y", alpha=0.25)
    for b in bars:
        h = b.get_height()
        axes[0].text(b.get_x() + b.get_width() / 2, h + 800, f"{int(h):,}", ha="center", va="bottom", fontsize=9.5, fontweight="bold")
    axes[0].set_ylim(0, max(df["Parameters"]) * 1.18)

    # Panel 2: Final Greedy Evaluation Reward (Seed Mean ± Seed Std)
    bars = axes[1].bar(
        df["Architecture"],
        df["Final_Eval_Mean"],
        yerr=df["Final_Eval_Std"],
        capsize=5,
        color=bar_colors,
        alpha=0.85,
        width=0.5,
    )
    axes[1].axhline(475, color="#111827", ls=":", lw=1.3, label="v1 Solved (475)")
    axes[1].set_title("Final Eval Reward (Seed Mean ± Seed Std)", fontweight="bold")
    axes[1].set_ylabel("Greedy Reward (max 500)")
    axes[1].set_ylim(0, 560)
    axes[1].grid(axis="y", alpha=0.25)
    axes[1].legend(fontsize=8.5, loc="lower right")
    for b, std in zip(bars, df["Final_Eval_Std"]):
        h = b.get_height()
        axes[1].text(b.get_x() + b.get_width() / 2, h + std + 10, f"{h:.1f}", ha="center", va="bottom", fontsize=9.5, fontweight="bold")

    # Panel 3: Avg Training Time (s)
    bars = axes[2].bar(df["Architecture"], df["Avg_Train_Time_s"], color=bar_colors, alpha=0.85, width=0.5)
    axes[2].set_title(f"Average Training Time ({episodes} Episodes)", fontweight="bold")
    axes[2].set_ylabel("Time (seconds)")
    axes[2].grid(axis="y", alpha=0.25)
    for b in bars:
        h = b.get_height()
        axes[2].text(b.get_x() + b.get_width() / 2, h + 0.3, f"{h:.1f}s", ha="center", va="bottom", fontsize=9.5, fontweight="bold")
    axes[2].set_ylim(0, max(max(df["Avg_Train_Time_s"]) * 1.2, 1.0))

    plt.tight_layout(rect=[0, 0, 1, 0.93])
    plt.savefig(save_path, dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Anton Stage 5: DQN Architecture Comparison")
    parser.add_argument("--episodes", type=int, default=350, help="Training episodes per seed")
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 123, 456], help="Random seeds")
    parser.add_argument("--output", type=str, default="artifacts", help="Output directory")
    args = parser.parse_args()

    compare_architectures(seeds=tuple(args.seeds), episodes=args.episodes, output_dir=args.output)
