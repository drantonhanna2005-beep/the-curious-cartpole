"""
run_project.py
==============
End-to-end runner for *The Curious CartPole* (Stages 1-5).

It executes the complete project with the team's modules and writes every artifact needed
for review:

    Stage 1  environment inspection + random-agent baseline
    Stage 2  replay buffer / DQN smoke checks
    Stage 3  full DQN training + greedy validation + best checkpoint
    Stage 4  learning curves, policy map, recorded demo, held-out test, save/load check
    Stage 5  hyperparameter sweep + verification of the architecture comparison

Usage
-----
    python run_project.py                          # full run (~3-6 min on CPU)
    python run_project.py --episodes 300 --seed 7
    python run_project.py --skip-sweep             # skip Stage 5.1
    python run_project.py --quick                  # 100 episodes, 1 sweep point, no GIF

Everything is written to ``artifacts/project_run`` by default.
"""

from __future__ import annotations

import argparse
import base64
import csv
import json
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import gymnasium as gym
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
import numpy as np
from PIL import Image
import torch

# Single-threaded BLAS/GEMM keeps runs bit-for-bit reproducible across processes and is
# fast enough for these tiny networks. Set to 0 to let PyTorch choose.
torch.set_num_threads(1)

from dqn import DQN
from replay_buffer import ReplayBuffer
from target_validation import final_evaluation, make_eval_env, validate_agent
from train_dqn import load_model, save_model, train_dqn
from train_batch import train_batch

ROOT = Path(__file__).resolve().parent
ARCH_DIR = ROOT / "Anton_Architecture_Comparison"
CAP = 500.0
SOLVED = 475.0


# --------------------------------------------------------------------------- #
# helpers
# --------------------------------------------------------------------------- #
def _json_default(obj):
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    raise TypeError(f"not JSON serialisable: {type(obj)}")


def _write_json(path: Path, data: dict) -> None:
    path.write_text(json.dumps(data, indent=2, default=_json_default), encoding="utf-8")


def _print_header(title: str) -> None:
    print("\n" + "=" * 78)
    print(title)
    print("=" * 78)


# --------------------------------------------------------------------------- #
# Stage 1
# --------------------------------------------------------------------------- #
def stage1_environment(out: Path, n_random_episodes: int = 20, seed: int = 1000) -> Dict:
    _print_header("STAGE 1 - Environment setup & random-agent baseline")
    env = gym.make("CartPole-v1")
    env.reset(seed=seed)

    info = {
        "observation_space": str(env.observation_space),
        "observation_shape": list(env.observation_space.shape),
        "action_space": str(env.action_space),
        "action_count": int(env.action_space.n),
        "max_episode_steps": int(env.spec.max_episode_steps),
        "initial_state_bounds": [
            [-4.8, 4.8], [-4.0, 4.0], [-0.418, 0.418], [-4.0, 4.0]
        ],
    }
    print("Observation space :", env.observation_space)
    print("Action space      :", env.action_space, "->", env.action_space.n, "actions")
    print("Max episode steps :", env.spec.max_episode_steps)

    rewards: List[float] = []
    observations: List[np.ndarray] = []
    lengths: List[int] = []

    for episode in range(n_random_episodes):
        state, _ = env.reset(seed=seed + episode)
        total = 0.0
        terminated = truncated = False
        while not (terminated or truncated):
            observations.append(np.asarray(state, dtype=np.float64))
            action = int(env.action_space.sample())
            state, reward, terminated, truncated, _ = env.step(action)
            total += float(reward)
        rewards.append(total)
        lengths.append(int(total))

    env.close()
    obs = np.asarray(observations)
    ranges = {
        "cart_position": [float(obs[:, 0].min()), float(obs[:, 0].max())],
        "cart_velocity": [float(obs[:, 1].min()), float(obs[:, 1].max())],
        "pole_angle": [float(obs[:, 2].min()), float(obs[:, 2].max())],
        "pole_angular_velocity": [float(obs[:, 3].min()), float(obs[:, 3].max())],
    }
    print(f"Random agent over {n_random_episodes} episodes: "
          f"mean={np.mean(rewards):.2f}, std={np.std(rewards):.2f}, "
          f"min={np.min(rewards):.1f}, max={np.max(rewards):.1f}")

    # Histogram of random-agent returns
    fig, ax = plt.subplots(figsize=(7, 4.2), dpi=150)
    ax.hist(rewards, bins=10, color="#2563EB", alpha=0.8, edgecolor="white")
    ax.axvline(np.mean(rewards), color="#DC2626", lw=2, label=f"mean = {np.mean(rewards):.1f}")
    ax.set(title="Stage 1 - Random-agent baseline returns",
           xlabel="Episode return", ylabel="Episodes")
    ax.grid(axis="y", alpha=0.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out / "stage1_random_baseline.png")
    plt.close(fig)

    with (out / "stage1_observations.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["episode", "return", "steps"])
        writer.writerows(zip(range(len(rewards)), rewards, lengths))

    return {
        "environment": info,
        "random_agent": {
            "episodes": n_random_episodes,
            "mean": float(np.mean(rewards)),
            "std": float(np.std(rewards)),
            "min": float(np.min(rewards)),
            "max": float(np.max(rewards)),
            "rewards": rewards,
        },
        "observed_ranges_500_to_2000_steps": ranges,
    }


# --------------------------------------------------------------------------- #
# Stage 2
# --------------------------------------------------------------------------- #
def stage2_smoke() -> Dict:
    _print_header("STAGE 2 - Replay buffer & Q-network smoke checks")
    net = DQN(4, 2, hidden_dim=128)
    n_params = sum(p.numel() for p in net.parameters())
    buffer = ReplayBuffer(capacity=1000, seed=0, num_actions=2)
    rng = np.random.default_rng(0)
    for _ in range(256):
        s = rng.normal(size=4).astype(np.float32)
        ns = rng.normal(size=4).astype(np.float32)
        buffer.push(s, int(rng.integers(2)), 1.0, ns, bool(rng.random() < 0.05))
    states, actions, rewards, next_states, dones = buffer.sample(64)
    result = {
        "architecture": "4 -> 128 -> ReLU -> 128 -> ReLU -> 2",
        "parameters": n_params,
        "buffer_capacity": buffer.capacity,
        "buffer_size": len(buffer),
        "sample_shapes": {
            "states": list(states.shape),
            "actions": list(actions.shape),
            "rewards": list(rewards.shape),
            "next_states": list(next_states.shape),
            "dones": list(dones.shape),
        },
        "sample_dtypes": {
            "states": str(states.dtype),
            "actions": str(actions.dtype),
            "rewards": str(rewards.dtype),
            "next_states": str(next_states.dtype),
            "dones": str(dones.dtype),
        },
        "q_output_shape": list(net(torch.zeros(8, 4)).shape),
    }
    print("DQN parameters:", n_params)
    print("Buffer sample:", {k: v for k, v in result["sample_shapes"].items()})
    print("dtypes:", result["sample_dtypes"])
    return result


# --------------------------------------------------------------------------- #
# Stage 3 + 4
# --------------------------------------------------------------------------- #
def plot_training_progress(result: Dict, out: Path) -> None:
    train = np.asarray(result["training_rewards"], dtype=float)
    val_pairs = result["validation_rewards"]
    val_ep = [p[0] for p in val_pairs]
    val_r = [p[1] for p in val_pairs]
    losses = np.asarray(result["losses"], dtype=float)
    eps = np.asarray(result["epsilons"], dtype=float)

    fig, axes = plt.subplots(2, 2, figsize=(13, 8.5), dpi=150)
    fig.suptitle("The Curious CartPole - Training Progress", fontsize=15, fontweight="bold")

    ax = axes[0, 0]
    ax.plot(train, color="#2563EB", alpha=0.45, lw=1, label="Episode return")
    if len(train) >= 20:
        ma = np.convolve(train, np.ones(20) / 20.0, mode="valid")
        ax.plot(np.arange(19, len(train)), ma, color="#DC2626", lw=2, label="20-episode mean")
    ax.axhline(195, color="#6B7280", ls="--", lw=1, label="v0 threshold (195)")
    ax.axhline(SOLVED, color="#111827", ls=":", lw=1.2, label="v1 solved (475)")
    ax.set(title="Training rewards", xlabel="Episode", ylabel="Return")
    ax.set_ylim(0, 525)
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8)

    ax = axes[0, 1]
    ax.plot(val_ep, val_r, "o-", color="#059669", lw=2, ms=4, label="Greedy validation")
    ax.axhline(SOLVED, color="#111827", ls=":", lw=1.2, label="v1 solved (475)")
    ax.set(title="Validation (epsilon = 0, fixed seeds)",
           xlabel="Training episode", ylabel="Mean return")
    ax.set_ylim(0, 525)
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8)

    ax = axes[1, 0]
    ax.plot(losses, color="#7C3AED", lw=1)
    ax.set(title="TD MSE loss per episode", xlabel="Episode", ylabel="Mean loss")
    ax.grid(alpha=0.25)
    ax.set_yscale("symlog", linthresh=1e-2)

    ax = axes[1, 1]
    ax.plot(eps, color="#DB2777", lw=1.8)
    ax.set(title="Exploration schedule", xlabel="Episode", ylabel="Epsilon")
    ax.set_ylim(0, 1.02)
    ax.grid(alpha=0.25)

    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(out / "training_curves.png")
    plt.close(fig)


def plot_policy(q_network: DQN, out: Path, grid: int = 41) -> Dict:
    positions = np.linspace(-2.4, 2.4, grid)
    angles = np.linspace(-0.2, 0.2, grid)
    x, theta = np.meshgrid(positions, angles)
    zeros = np.zeros_like(x)
    states = np.stack([x, zeros, theta, zeros], axis=-1).reshape(-1, 4).astype(np.float32)

    was_training = q_network.training
    q_network.eval()
    with torch.no_grad():
        actions = q_network(torch.as_tensor(states)).argmax(dim=1).numpy().reshape(grid, grid)
    q_network.train(was_training)

    fig, ax = plt.subplots(figsize=(7.8, 4.9), dpi=150)
    image = ax.pcolormesh(x, theta, actions, shading="nearest",
                          cmap=ListedColormap(["#3556a8", "#d36637"]), vmin=-0.5, vmax=1.5)
    ax.scatter([0, 0, 0], [-0.1, 0.0, 0.1], s=42, facecolors="white",
               edgecolors="#111111", linewidths=1.2, zorder=3, label="probe states")
    cbar = fig.colorbar(image, ax=ax, ticks=[0, 1])
    cbar.set_ticklabels(["Push left (0)", "Push right (1)"])
    ax.set(title="Greedy policy slice (cart & pole velocities = 0)",
           xlabel="Cart position (m)", ylabel="Pole angle (rad)",
           xlim=(-2.4, 2.4), ylim=(-0.2, 0.2))
    ax.legend(loc="upper right", fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "policy_map.png")
    plt.close(fig)

    probes = []
    for angle in (-0.1, 0.0, 0.1):
        state = np.array([0.0, 0.0, angle, 0.0], dtype=np.float32)
        with torch.no_grad():
            q = q_network(torch.as_tensor(state).unsqueeze(0)).numpy()[0]
        probes.append({"cart_position": 0.0, "pole_angle": angle,
                       "q_left": float(q[0]), "q_right": float(q[1]),
                       "action": int(np.argmax(q))})
    for p in probes:
        print(f"  probe angle={p['pole_angle']:+.2f}: "
              f"Q(left)={p['q_left']:.3f}, Q(right)={p['q_right']:.3f} -> {p['action']}")
    return {"probes": probes, "grid_size": grid}


def record_demo(q_network: DQN, path: Path, seed: int = 900) -> Dict:
    env = gym.make("CartPole-v1", render_mode="rgb_array")
    state, _ = env.reset(seed=seed)
    frames: List[Image.Image] = []
    total = 0.0
    done = False
    step = 0
    was_training = q_network.training
    q_network.eval()
    while not done:
        frame = env.render()
        if step % 2 == 0:
            frames.append(Image.fromarray(frame).resize((480, 320)))
        action = q_network.act(state, epsilon=0.0)
        state, reward, terminated, truncated, _ = env.step(action)
        total += float(reward)
        done = terminated or truncated
        step += 1
    env.close()
    q_network.train(was_training)
    if not frames:
        raise RuntimeError("no frames recorded")
    duration_ms = max(20, int(round(1000 / 30)))
    frames[0].save(path, save_all=True, append_images=frames[1:],
                   duration=duration_ms, loop=0, optimize=True)
    return {"seed": seed, "return": total, "steps": step,
            "frames": len(frames), "gif": str(path.name)}


def heldout_evaluation(q_network: DQN, out: Path, episodes: int = 30,
                       seed: int = 30000, csv_name: str | None = "heldout_evaluation.csv") -> Dict:
    env = make_eval_env()
    rewards: List[float] = []
    was_training = q_network.training
    q_network.eval()
    try:
        for i in range(episodes):
            state, _ = env.reset(seed=seed + i)
            total = 0.0
            terminated = truncated = False
            while not (terminated or truncated):
                action = q_network.act(state, epsilon=0.0)
                state, reward, terminated, truncated, _ = env.step(action)
                total += float(reward)
            rewards.append(total)
    finally:
        env.close()
        q_network.train(was_training)

    if csv_name:
        with (out / csv_name).open("w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(["evaluation_seed", "return"])
            writer.writerows((seed + i, r) for i, r in enumerate(rewards))

    return {
        "seeds": [seed, seed + episodes - 1],
        "episodes": episodes,
        "mean": float(np.mean(rewards)),
        "std": float(np.std(rewards)),
        "min": float(np.min(rewards)),
        "max": float(np.max(rewards)),
        "perfect_500": int(sum(1 for r in rewards if r >= CAP)),
        "rewards": rewards,
    }


def verify_save_load(q_network: DQN, metrics: Dict, out: Path) -> Dict:
    path = out / "cartpole_dqn.pth"
    save_model(q_network, path,
               training_rewards=metrics["training_rewards"],
               validation_rewards=[list(p) for p in metrics["validation_rewards"]],
               config={**metrics["config"], "hidden_dim": q_network.network[0].out_features})
    loaded, train_hist, val_hist, config = load_model(path)

    same_weights = all(
        torch.equal(a, b) for a, b in zip(q_network.parameters(), loaded.parameters())
    )
    rng = np.random.default_rng(123)
    sample_states = rng.normal(size=(32, 4)).astype(np.float32)
    q_network.eval()
    loaded.eval()
    with torch.no_grad():
        q_orig = q_network(torch.as_tensor(sample_states))
        q_load = loaded(torch.as_tensor(sample_states))
    same_outputs = bool(torch.allclose(q_orig, q_load, atol=0.0, rtol=0.0))

    orig_eval = heldout_evaluation(q_network, out, episodes=10, seed=40000, csv_name=None)
    loaded_eval = heldout_evaluation(loaded, out, episodes=10, seed=40000, csv_name=None)
    same_returns = orig_eval["rewards"] == loaded_eval["rewards"]
    print(f"  save/load: weights={same_weights}, outputs={same_outputs}, "
          f"returns={same_returns}, history={len(train_hist)} episodes")
    return {
        "path": str(path),
        "same_weights": same_weights,
        "same_outputs_exact": same_outputs,
        "same_heldout_returns": same_returns,
        "saved_training_history": len(train_hist) if train_hist else 0,
        "saved_validation_history": len(val_hist) if val_hist else 0,
        "hidden_dim_roundtrip": int(config.get("hidden_dim", -1)),
    }


def stage3_and_4(
    out: Path,
    episodes: int,
    seed: int,
    make_gif: bool,
    lr: float = 1e-3,
    hidden_dim: int = 128,
    epsilon_decay: float = 200.0,
    val_interval: int = 50,
) -> Dict:
    _print_header("STAGE 3 - Full DQN training")
    env = gym.make("CartPole-v1")
    result = train_dqn(
        env,
        episodes=episodes,
        hidden_dim=hidden_dim,
        lr=lr,
        buffer_capacity=10_000,
        batch_size=64,
        gamma=0.99,
        target_update_freq=10,
        epsilon_start=1.0,
        epsilon_end=0.01,
        epsilon_decay=epsilon_decay,
        val_interval=val_interval,
        val_episodes=10,
        seed=seed,
        checkpoint_path=str(out / "best_validation.pth"),
        verbose=True,
    )
    env.close()

    metrics = {k: v for k, v in result.items() if k not in ("q_network", "target_network", "optimizer", "replay_buffer")}
    _write_json(out / "metrics.json", metrics)
    np.savez_compressed(
        out / "metrics.npz",
        training_rewards=np.asarray(result["training_rewards"]),
        losses=np.asarray(result["losses"]),
        epsilons=np.asarray(result["epsilons"]),
        validation_episodes=np.asarray([p[0] for p in result["validation_rewards"]]),
        validation_rewards=np.asarray([p[1] for p in result["validation_rewards"]]),
    )

    _print_header("STAGE 4 - Visualization, evaluation, save/load")
    plot_training_progress(result, out)
    policy = plot_policy(result["q_network"], out)
    heldout = heldout_evaluation(result["q_network"], out, episodes=30, seed=30000)
    print(f"  held-out 30 episodes: mean={heldout['mean']:.1f} "
          f"std={heldout['std']:.1f} min={heldout['min']:.0f} max={heldout['max']:.0f} "
          f"perfect={heldout['perfect_500']}/30")

    gif = None
    if make_gif:
        gif = record_demo(result["q_network"], out / "cartpole_demo.gif", seed=900)
        print(f"  GIF: return={gif['return']:.0f}, frames={gif['frames']}")

    save_load = verify_save_load(result["q_network"], result, out)

    return {
        "training": metrics,
        "policy": policy,
        "heldout": heldout,
        "gif": gif,
        "save_load": save_load,
    }


# --------------------------------------------------------------------------- #
# Stage 5.1
# --------------------------------------------------------------------------- #
def stage5_hyperparameter_sweep(out: Path, episodes: int, seed: int = 7) -> Dict:
    _print_header(f"STAGE 5.1 - Hyperparameter sweep ({episodes} episodes per config)")
    learning_rates = [1e-2, 1e-3, 1e-4]
    hidden_dims = [64, 128, 256]
    rows = []
    start = time.perf_counter()

    for lr in learning_rates:
        for hd in hidden_dims:
            env = gym.make("CartPole-v1")
            res = train_dqn(
                env, episodes=episodes, hidden_dim=hd, lr=lr, seed=seed,
                val_interval=50, val_episodes=5, verbose=False,
                checkpoint_path=str(out / f"_sweep_lr{lr}_hd{hd}.pth"),
            )
            env.close()
            final20 = float(np.mean(res["training_rewards"][-20:]))
            conv = next((i for i, r in enumerate(res["training_rewards"]) if r >= 195), None)
            rows.append({
                "learning_rate": lr,
                "hidden_dim": hd,
                "final_train_mean20": round(final20, 2),
                "best_val": round(float(res["best_val_reward"]), 2),
                "test_mean": round(float(res["test_stats"]["mean"]), 2),
                "convergence_ep_195": conv,
                "train_time_s": round(float(res["train_time_sec"]), 1),
            })
            print(f"  lr={lr:g} hd={hd:3d} | trainMA20={final20:6.1f} | "
                  f"bestVal={res['best_val_reward']:6.1f} | "
                  f"test={res['test_stats']['mean']:6.1f} | {res['train_time_sec']:.1f}s")

    with (out / "stage5_hyperparameter_sweep.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    # 3x3 heatmap of held-out test mean
    grid = np.zeros((len(learning_rates), len(hidden_dims)))
    for row in rows:
        grid[learning_rates.index(row["learning_rate"]),
             hidden_dims.index(row["hidden_dim"])] = row["test_mean"]
    fig, ax = plt.subplots(figsize=(7.2, 4.4), dpi=150)
    im = ax.imshow(grid, cmap="viridis", vmin=0, vmax=CAP, aspect="auto")
    ax.set_xticks(range(len(hidden_dims)), [str(h) for h in hidden_dims])
    ax.set_yticks(range(len(learning_rates)), [f"{lr:g}" for lr in learning_rates])
    ax.set(xlabel="Hidden dimension", ylabel="Learning rate",
           title=f"Stage 5.1 - Held-out test reward ({episodes} training episodes)")
    for i in range(len(learning_rates)):
        for j in range(len(hidden_dims)):
            ax.text(j, i, f"{grid[i, j]:.0f}", ha="center", va="center",
                    color="white" if grid[i, j] < 300 else "black", fontweight="bold")
    fig.colorbar(im, ax=ax, label="Mean return (max 500)")
    fig.tight_layout()
    fig.savefig(out / "stage5_hyperparameter_heatmap.png")
    plt.close(fig)

    best = max(rows, key=lambda r: (r["best_val"], -r["learning_rate"], -r["hidden_dim"]))
    print(f"  sweep time: {time.perf_counter() - start:.1f}s | best: {best}")
    return {"episodes": episodes, "seed": seed, "rows": rows, "best": best}


# --------------------------------------------------------------------------- #
# Stage 5.2 verification of Anton's architecture comparison
# --------------------------------------------------------------------------- #
def verify_architecture_artifacts(out: Path, episodes: int = 10) -> Dict:
    _print_header("STAGE 5.2 - Verifying architecture-comparison artifacts")
    summary_path = ARCH_DIR / "artifacts" / "architecture_summary.csv"
    if not summary_path.exists():
        print("  architecture artifacts not found - skipped")
        return {"available": False}

    sys.path.insert(0, str(ARCH_DIR))
    from architectures import build_architecture  # noqa: E402

    recorded: Dict[str, Dict] = {}
    with summary_path.open(newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            recorded[row["Architecture"]] = row

    env = gym.make("CartPole-v1")
    checks = []
    for name in ("Shallow", "Deep", "Wide"):
        ckpt_path = ARCH_DIR / "artifacts" / "checkpoints" / f"{name.lower()}_best.pth"
        if not ckpt_path.exists():
            checks.append({"architecture": name, "checkpoint": str(ckpt_path), "found": False})
            continue
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        model = build_architecture(name)
        model.load_state_dict(ckpt["model_state_dict"])
        model.eval()
        rewards = []
        for i in range(episodes):
            state, _ = env.reset(seed=30000 + i)
            total = 0.0
            terminated = truncated = False
            while not (terminated or truncated):
                action = model.act(state, epsilon=0.0)
                state, reward, terminated, truncated, _ = env.step(action)
                total += float(reward)
            rewards.append(total)
        checks.append({
            "architecture": name,
            "checkpoint": ckpt_path.name,
            "found": True,
            "saved_seed": int(ckpt.get("seed", -1)),
            "reported_final_eval_mean": float(ckpt.get("final_eval_mean", float("nan"))),
            "csv_final_eval_mean": float(recorded[name]["Final_Eval_Mean"]),
            "csv_parameters": int(recorded[name]["Parameters"]),
            "verified_mean": float(np.mean(rewards)),
            "verified_std": float(np.std(rewards)),
            "verified_min": float(np.min(rewards)),
            "verified_max": float(np.max(rewards)),
            "verified_perfect": int(sum(1 for r in rewards if r >= CAP)),
            "verification_episodes": episodes,
        })
        print(f"  {name:8s}: saved seed={checks[-1]['saved_seed']}, "
              f"reported={checks[-1]['reported_final_eval_mean']:.1f}, "
              f"verified={checks[-1]['verified_mean']:.1f} "
              f"({checks[-1]['verified_perfect']}/{episodes} perfect)")
    env.close()

    return {"available": True, "summary_csv": str(summary_path), "checks": checks}


# --------------------------------------------------------------------------- #
# Report
# --------------------------------------------------------------------------- #
def write_report(out: Path, results: Dict) -> None:
    r1 = results["stage1"]
    r2 = results["stage2"]
    r34 = results["stage3_4"]
    train = r34["training"]
    held = r34["heldout"]
    sl = r34["save_load"]
    sweep = results.get("stage5_sweep")
    arch = results.get("stage5_arch")

    lines = []
    lines.append("# The Curious CartPole - Verified Project Run\n")
    lines.append(f"Generated: {time.strftime('%Y-%m-%d %H:%M:%S')}\n")

    lines.append("## Stage 1 - Environment & random baseline\n")
    lines.append(f"- Observation space: `{r1['environment']['observation_space']}`")
    lines.append(f"- Action space: `{r1['environment']['action_space']}` "
                 f"({r1['environment']['action_count']} actions)")
    lines.append(f"- Max episode steps: {r1['environment']['max_episode_steps']}")
    lines.append(f"- Random agent ({r1['random_agent']['episodes']} episodes): "
                 f"mean **{r1['random_agent']['mean']:.2f}**, "
                 f"std {r1['random_agent']['std']:.2f}, "
                 f"range [{r1['random_agent']['min']:.0f}, {r1['random_agent']['max']:.0f}]")
    lines.append("")

    lines.append("## Stage 2 - Module smoke checks\n")
    lines.append(f"- DQN: `{r2['architecture']}` = **{r2['parameters']:,} parameters**")
    lines.append(f"- Sample shapes: {r2['sample_shapes']}")
    lines.append(f"- Sample dtypes: {r2['sample_dtypes']}")
    lines.append("")

    lines.append("## Stage 3 - DQN training\n")
    cfg = train["config"]
    lines.append(
        f"- Config: episodes={cfg['episodes']}, seed={cfg['seed']}, "
        f"lr={cfg['lr']:g}, hidden={cfg['hidden_dim']}, gamma={cfg['gamma']}, "
        f"batch={cfg['batch_size']}, buffer={cfg['buffer_capacity']}, "
        f"target update every {cfg['target_update_freq']} episodes, "
        f"epsilon decay={cfg['epsilon_decay']:g}"
    )
    lines.append(f"- Best validation episode: {train['best_episode']} "
                 f"(mean return **{train['best_val_reward']:.1f}**)")
    lines.append(f"- Training time: {train['train_time_sec']:.1f} s")
    lines.append(f"- Final 20-episode training mean: "
                 f"{np.mean(train['training_rewards'][-20:]):.1f}")
    lines.append(f"- Internal held-out test (20 seeds 20000+): "
                 f"mean **{train['test_stats']['mean']:.2f}** ± {train['test_stats']['std']:.2f}, "
                 f"solved={train['test_stats']['solved']}")
    lines.append("")

    lines.append("## Stage 4 - Visualization & final evaluation\n")
    lines.append(f"- 30 held-out episodes (seeds 30000-30029): "
                 f"mean **{held['mean']:.2f}** ± {held['std']:.2f}, "
                 f"range [{held['min']:.0f}, {held['max']:.0f}], "
                 f"perfect **{held['perfect_500']}/30**")
    if r34.get("gif"):
        g = r34["gif"]
        lines.append(f"- Recorded demo (seed {g['seed']}): return **{g['return']:.0f}** "
                     f"in {g['steps']} steps, {g['frames']} frames")
    lines.append(f"- Save/load: weights={sl['same_weights']}, "
                 f"outputs exact={sl['same_outputs_exact']}, "
                 f"returns identical={sl['same_heldout_returns']}, "
                 f"hidden_dim={sl['hidden_dim_roundtrip']}")
    lines.append("")

    if sweep:
        lines.append(f"## Stage 5.1 - Hyperparameter sweep ({sweep['episodes']} episodes/config)\n")
        lines.append("| lr | hidden | train MA20 | best val | test mean | conv ep | time (s) |")
        lines.append("|---:|---:|---:|---:|---:|---:|---:|")
        for row in sweep["rows"]:
            lines.append(
                f"| {row['learning_rate']:g} | {row['hidden_dim']} | "
                f"{row['final_train_mean20']:.1f} | {row['best_val']:.1f} | "
                f"{row['test_mean']:.1f} | {row.get('convergence_ep_195', '-')} | "
                f"{row['train_time_s']:.1f} |"
            )
        best = sweep["best"]
        lines.append(f"\nBest config: lr={best['learning_rate']:g}, hidden={best['hidden_dim']} "
                     f"(test mean {best['test_mean']:.1f}).\n")

    if arch and arch.get("available"):
        lines.append("## Stage 5.2 - Architecture artifacts verification\n")
        lines.append("| Architecture | CSV params | CSV final eval | Verified mean | Perfect |")
        lines.append("|---|---:|---:|---:|---:|")
        for c in arch["checks"]:
            if not c.get("found"):
                lines.append(f"| {c['architecture']} | - | - | missing | - |")
                continue
            lines.append(
                f"| {c['architecture']} | {c['csv_parameters']:,} | "
                f"{c['csv_final_eval_mean']:.2f} | {c['verified_mean']:.2f} | "
                f"{c['verified_perfect']}/{c['verification_episodes']} |"
            )
        lines.append("")

    lines.append("## Reproducibility notes\n")
    lines.append("- `numpy`, `torch`, the replay buffer, and every environment reset are seeded.")
    lines.append("- Greedy validation (`epsilon = 0`) draws **no** random numbers, so changing "
                 "the validation interval cannot change the training trajectory.")
    lines.append("- CPU BLAS is pinned to one thread (`torch.set_num_threads(1)`) for "
                 "bit-for-bit repeatability of the published run.")
    lines.append("- Validation uses seeds 10000+, and the final test uses unseen seeds 20000+ "
                 "and 30000+, so model selection never sees test data.")
    lines.append("")

    lines.append("## Artifacts\n")
    lines.append("- `training_curves.png` - rewards, validation, loss, epsilon")
    lines.append("- `policy_map.png` - greedy action over cart position x pole angle")
    lines.append("- `cartpole_demo.gif` - recorded greedy rollout")
    lines.append("- `heldout_evaluation.csv` - 30 test episode returns")
    lines.append("- `metrics.json`, `metrics.npz` - full training curves")
    lines.append("- `cartpole_dqn.pth` - weights + history + config")
    lines.append("- `best_validation.pth` - best validation checkpoint")
    if sweep:
        lines.append("- `stage5_hyperparameter_sweep.csv`, "
                     "`stage5_hyperparameter_heatmap.png`")
    lines.append("")

    (out / "REPORT.md").write_text("\n".join(lines), encoding="utf-8")

    # Self-contained HTML with embedded images
    html = [
        "<!doctype html><html><head><meta charset='utf-8'>",
        "<title>The Curious CartPole - Verified Run</title>",
        "<style>body{font-family:Segoe UI,Arial,sans-serif;max-width:1100px;margin:24px auto;"
        "padding:0 18px;color:#111;background:#fafafa}h1,h2{color:#1f2937}"
        "img{max-width:100%;border:1px solid #ddd;border-radius:8px;margin:10px 0;background:white}"
        "table{border-collapse:collapse;margin:10px 0}td,th{border:1px solid #ccc;padding:6px 10px}"
        "code{background:#eee;padding:1px 4px;border-radius:3px}.ok{color:#047857;font-weight:bold}"
        "</style></head><body>",
        "<h1>The Curious CartPole - Verified Project Run</h1>",
        f"<p>Generated {time.strftime('%Y-%m-%d %H:%M:%S')} | "
        f"<span class='ok'>{r34['training']['test_stats']['mean']:.0f} / 500 held-out mean</span></p>",
    ]
    for img in ["training_curves.png", "policy_map.png",
                "stage5_hyperparameter_heatmap.png", "stage1_random_baseline.png",
                "cartpole_demo.gif"]:
        p = out / img
        if p.exists():
            mime = "image/gif" if p.suffix == ".gif" else "image/png"
            b64 = base64.b64encode(p.read_bytes()).decode("ascii")
            html.append(f"<h2>{img}</h2><img src='data:{mime};base64,{b64}'>")
    html.append("</body></html>")
    (out / "report.html").write_text("\n".join(html), encoding="utf-8")


# --------------------------------------------------------------------------- #
# main
# --------------------------------------------------------------------------- #
def main() -> None:
    parser = argparse.ArgumentParser(description="Run the complete Curious CartPole project")
    parser.add_argument("--episodes", type=int, default=500)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--hidden-dim", type=int, default=128)
    parser.add_argument("--epsilon-decay", type=float, default=200.0)
    parser.add_argument("--val-interval", type=int, default=50)
    parser.add_argument("--out", type=str, default=str(ROOT / "artifacts" / "project_run"))
    parser.add_argument("--skip-sweep", action="store_true")
    parser.add_argument("--sweep-episodes", type=int, default=150)
    parser.add_argument("--skip-arch-verify", action="store_true")
    parser.add_argument("--no-gif", action="store_true")
    parser.add_argument("--quick", action="store_true")
    args = parser.parse_args()

    if args.quick:
        args.episodes = min(args.episodes, 100)
        args.skip_sweep = True
        args.sweep_episodes = 50
        args.no_gif = True

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()

    results: Dict = {}
    results["stage1"] = stage1_environment(out)
    results["stage2"] = stage2_smoke()
    results["stage3_4"] = stage3_and_4(
        out,
        episodes=args.episodes,
        seed=args.seed,
        make_gif=not args.no_gif,
        lr=args.lr,
        hidden_dim=args.hidden_dim,
        epsilon_decay=args.epsilon_decay,
        val_interval=args.val_interval,
    )
    if not args.skip_sweep:
        results["stage5_sweep"] = stage5_hyperparameter_sweep(
            out, episodes=args.sweep_episodes, seed=args.seed + 1
        )
    if not args.skip_arch_verify:
        results["stage5_arch"] = verify_architecture_artifacts(out)

    _write_json(out / "summary.json", results)
    write_report(out, results)

    total = time.perf_counter() - t0
    print("\n" + "=" * 78)
    print(f"DONE in {total/60:.1f} min | artifacts: {out}")
    print(f"Report: {out / 'REPORT.md'}")
    print(f"HTML  : {out / 'report.html'}")


if __name__ == "__main__":
    main()
