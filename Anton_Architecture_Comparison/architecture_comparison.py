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
import os
import random
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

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
) -> Dict:
    """Train one architecture for one seed and return full learning curves & metrics."""
    set_global_seed(seed)
    env = gym.make("CartPole-v1")
    eval_env = make_eval_env()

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
            val_r = validate_agent(eval_env, q_network, episodes=val_episodes)
            validation_rewards.append((episode, val_r))
            if val_r >= best_val_reward:
                best_val_reward = val_r
                best_state_dict = copy.deepcopy(q_network.state_dict())
                best_episode = episode

    elapsed = time.perf_counter() - t0

    # Final greedy evaluation using the best checkpoint (20 episodes, unseen seeds)
    q_network.load_state_dict(best_state_dict)
    final_eval_rewards = []
    q_network.eval()
    for i in range(20):
        state, _ = eval_env.reset(seed=20000 + i)
        ep_r = 0.0
        done = False
        while not done:
            action = q_network.act(state, epsilon=0.0)
            state, r, term, trunc, _ = eval_env.step(action)
            ep_r += r
            done = term or trunc
        final_eval_rewards.append(ep_r)

    env.close()
    eval_env.close()

    # Convergence metrics (20-episode moving average >= 195 and >= 475)
    ma20 = np.convolve(training_rewards, np.ones(20) / 20.0, mode="valid")
    solve_195 = next((i + 20 for i, v in enumerate(ma20) if v >= 195.0), None)
    solve_475 = next((i + 20 for i, v in enumerate(ma20) if v >= 475.0), None)
    val_solve_475 = next((ep for ep, vr in validation_rewards if vr >= 475.0), None)

    return {
        "arch_name": arch_name,
        "seed": seed,
        "params": count_parameters(q_network),
        "training_rewards": training_rewards,
        "validation_rewards": validation_rewards,
        "losses": losses,
        "best_val_reward": float(best_val_reward),
        "best_episode": int(best_episode),
        "final_eval_mean": float(np.mean(final_eval_rewards)),
        "final_eval_std": float(np.std(final_eval_rewards)),
        "final_eval_rewards": final_eval_rewards,
        "final_train_mean20": float(np.mean(training_rewards[-20:])),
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
) -> Tuple[pd.DataFrame, Dict[str, List[Dict]], str]:
    """
    Train and compare Shallow, Deep, and Wide DQN across multiple seeds.
    Saves plots, CSVs, and best model checkpoints to `output_dir`.
    Returns: (summary_df, all_runs_dict, best_arch_name)
    """
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    ckpt_dir = out_path / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    all_runs: Dict[str, List[Dict]] = {}
    summary_rows = []

    for arch_name in ARCHITECTURES:
        print(f"\n{'='*60}\nTraining {arch_name} DQN ({len(seeds)} seeds x {episodes} episodes)\n{'='*60}")
        runs = []
        best_overall_run = None

        for seed in seeds:
            res = train_single_architecture(arch_name, seed=seed, episodes=episodes)
            runs.append(res)
            print(
                f"  [Seed {seed}] Params={res['params']:,} | "
                f"BestVal={res['best_val_reward']:.1f} (ep {res['best_episode']}) | "
                f"FinalEval20={res['final_eval_mean']:.1f}±{res['final_eval_std']:.1f} | "
                f"MA195={res['solve_ep_195']} | Time={res['train_time_sec']:.1f}s"
            )
            if best_overall_run is None or res["final_eval_mean"] > best_overall_run["final_eval_mean"]:
                best_overall_run = res

        all_runs[arch_name] = runs

        # Save best checkpoint for this architecture
        torch.save(
            {
                "arch_name": arch_name,
                "model_state_dict": best_overall_run["best_state_dict"],
                "final_eval_mean": best_overall_run["final_eval_mean"],
                "best_val_reward": best_overall_run["best_val_reward"],
                "seed": best_overall_run["seed"],
            },
            ckpt_dir / f"{arch_name.lower()}_best.pth",
        )

        # Aggregate metrics across seeds
        model_meta = summarize_architecture(build_architecture(arch_name))
        final_evals = [r["final_eval_mean"] for r in runs]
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
                "Final_Eval_Mean": round(float(np.mean(final_evals)), 2),
                "Final_Eval_Std": round(float(np.std(final_evals)), 2),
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
    summary_df = summary_df.sort_values(
        by=["Final_Eval_Mean", "Final_Eval_Std", "Avg_Ep_to_195", "Parameters"],
        ascending=[False, True, True, True],
    ).reset_index(drop=True)
    summary_df.insert(0, "Rank", range(1, len(summary_df) + 1))

    best_arch = str(summary_df.iloc[0]["Architecture"])
    summary_df.to_csv(out_path / "architecture_summary.csv", index=False)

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
    _plot_summary_comparison(summary_df, out_path / "architecture_summary_comparison.png")

    print("\n=== Architecture Comparison Summary ===")
    print(summary_df.to_string(index=False))
    print(f"\nBest Overall Architecture: {best_arch}")
    return summary_df, all_runs, best_arch


def _plot_learning_curves(all_runs: Dict[str, List[Dict]], save_path: Path) -> None:
    colors = {"Shallow": "#2563EB", "Deep": "#DC2626", "Wide": "#059669"}
    fig, axes = plt.subplots(2, 2, figsize=(14, 10), dpi=150)
    fig.suptitle(
        "DQN Architecture Comparison: Learning Curves on CartPole-v1 (Mean ± 1 Std across 3 Seeds)",
        fontsize=14,
        fontweight="bold",
        y=0.98,
    )

    # 1. Training Reward (20-ep Moving Average)
    ax = axes[0, 0]
    for arch_name, runs in all_runs.items():
        mat = np.array([r["training_rewards"] for r in runs])
        ma_mat = np.array([np.convolve(row, np.ones(20) / 20.0, mode="valid") for row in mat])
        x = np.arange(20, mat.shape[1] + 1)
        mean, std = ma_mat.mean(axis=0), ma_mat.std(axis=0)
        c = colors[arch_name]
        ax.plot(x, mean, color=c, lw=2.2, label=f"{arch_name} ({runs[0]['params']:,} params)")
        ax.fill_between(x, np.clip(mean - std, 0, 500), np.clip(mean + std, 0, 500), color=c, alpha=0.16)
    ax.axhline(195, color="#6B7280", ls="--", lw=1.2, label="v0 Solved (195)")
    ax.axhline(475, color="#111827", ls=":", lw=1.4, label="v1 Solved (475)")
    ax.set_title("Training Reward (20-Episode Moving Average)", fontweight="bold")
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
        mean, std = vmat.mean(axis=0), vmat.std(axis=0)
        c = colors[arch_name]
        ax.plot(eps, mean, "o-", color=c, lw=2.2, ms=4.5, label=arch_name)
        ax.fill_between(eps, np.clip(mean - std, 0, 500), np.clip(mean + std, 0, 500), color=c, alpha=0.16)
    ax.axhline(475, color="#111827", ls=":", lw=1.4, label="v1 Solved (475)")
    ax.set_title("Greedy Validation Reward (epsilon = 0.0)", fontweight="bold")
    ax.set_xlabel("Training Episode")
    ax.set_ylabel("Validation Reward")
    ax.set_ylim(0, 525)
    ax.grid(alpha=0.25)
    ax.legend(fontsize=9, loc="lower right")

    # 3. Training Loss (Smoothed)
    ax = axes[1, 0]
    for arch_name, runs in all_runs.items():
        lmat = np.array([r["losses"] for r in runs])
        ma_l = np.array([np.convolve(row, np.ones(15) / 15.0, mode="valid") for row in lmat])
        x = np.arange(15, lmat.shape[1] + 1)
        mean, std = ma_l.mean(axis=0), ma_l.std(axis=0)
        c = colors[arch_name]
        ax.plot(x, mean, color=c, lw=2.0, label=arch_name)
        ax.fill_between(x, np.maximum(mean - std, 0), mean + std, color=c, alpha=0.15)
    ax.set_title("Training Loss (15-Episode Moving Average)", fontweight="bold")
    ax.set_xlabel("Episode")
    ax.set_ylabel("MSE TD Loss")
    ax.grid(alpha=0.25)
    ax.legend(fontsize=9)

    # 4. Final Greedy Evaluation Distribution (20 unseen episodes per seed = 60 episodes)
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
    ax.set_title("Final Best-Checkpoint Evaluation (60 Greedy Episodes)", fontweight="bold")
    ax.set_ylabel("Episode Reward")
    ax.set_ylim(0, 525)
    ax.grid(axis="y", alpha=0.25)
    ax.legend(fontsize=9, loc="lower right")

    plt.tight_layout(rect=[0, 0, 1, 0.95])
    plt.savefig(save_path, dpi=180)
    plt.close(fig)


def _plot_summary_comparison(summary_df: pd.DataFrame, save_path: Path) -> None:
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

    # Panel 2: Final Greedy Evaluation Reward (Mean ± Std)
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
    axes[1].set_title("Final Evaluation Reward (Mean ± Std)", fontweight="bold")
    axes[1].set_ylabel("Greedy Reward (max 500)")
    axes[1].set_ylim(0, 560)
    axes[1].grid(axis="y", alpha=0.25)
    axes[1].legend(fontsize=8.5, loc="lower right")
    for b, std in zip(bars, df["Final_Eval_Std"]):
        h = b.get_height()
        axes[1].text(b.get_x() + b.get_width() / 2, h + std + 10, f"{h:.1f}", ha="center", va="bottom", fontsize=9.5, fontweight="bold")

    # Panel 3: Avg Training Time (s)
    bars = axes[2].bar(df["Architecture"], df["Avg_Train_Time_s"], color=bar_colors, alpha=0.85, width=0.5)
    axes[2].set_title("Average Training Time (350 Episodes)", fontweight="bold")
    axes[2].set_ylabel("Time (seconds)")
    axes[2].grid(axis="y", alpha=0.25)
    for b in bars:
        h = b.get_height()
        axes[2].text(b.get_x() + b.get_width() / 2, h + 0.3, f"{h:.1f}s", ha="center", va="bottom", fontsize=9.5, fontweight="bold")
    axes[2].set_ylim(0, max(df["Avg_Train_Time_s"]) * 1.2)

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
