"""Reproduce Abdullah's CartPole policy analysis using the delivered model weights."""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import gymnasium as gym
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
CAP = 500


class GreedyPolicy:
    """Run the exported linear layers and ReLUs in NumPy."""

    def __init__(self, arrays):
        self.layers = [(arrays[f"weight_{i}"], arrays[f"bias_{i}"])
                       for i in range(int(arrays["layer_count"]))]

    def q_values(self, states):
        values = np.asarray(states, dtype=np.float32)
        for index, (weight, bias) in enumerate(self.layers):
            values = values @ weight.T + bias
            if index < len(self.layers) - 1:
                values = np.maximum(values, 0)
        return values

    def actions(self, states):
        return self.q_values(states).argmax(axis=-1)


def plot_training(rows, checkpoint, path):
    episodes = np.array([int(row["episode"]) for row in rows])
    rewards = np.array([float(row["training_return"]) for row in rows])
    validation = [(int(row["episode"]), float(row["validation_mean"]))
                  for row in rows if row["validation_mean"]]
    losses = [float(row["loss"] or "nan") for row in rows]
    epsilon = [float(row["epsilon"]) for row in rows]
    window = 20
    rolling = np.convolve(rewards, np.ones(window) / window, mode="valid")

    fig, axes = plt.subplots(2, 2, figsize=(11, 7), layout="constrained")
    training, valid, loss, explore = axes.flat
    training.plot(episodes, rewards, color="#527c9e", alpha=.30, label="Episode return")
    training.plot(episodes[window - 1:], rolling, color="#006e71", lw=2, label="20-episode mean")
    training.set(title="Training return", ylabel="Return")
    training.legend(loc="upper left")
    ticks, scores = zip(*validation)
    valid.plot(ticks, scores, marker="o", color="#006e71")
    valid.scatter([checkpoint], [dict(validation)[checkpoint]], color="#db662d", zorder=3,
                  label=f"Saved checkpoint · episode {checkpoint}")
    valid.legend(loc="lower right")
    valid.set(title="Greedy validation", ylabel="Mean return over 10 episodes", ylim=(0, 540))
    loss.plot(episodes, losses, color="#51439c")
    loss.set(title="Training loss", ylabel="Mean Huber loss per episode")
    explore.plot(episodes, epsilon, color="#51439c")
    explore.set(title="Exploration", ylabel="Epsilon at end of episode", ylim=(0, 1))
    for ax in axes.flat:
        ax.axvline(checkpoint, color="#db662d", ls="--", lw=1, alpha=.7)
        ax.grid(axis="y", alpha=.20)
        ax.set_xlabel("Training episode")
    valid.axhline(CAP, color="#829298", ls=":", lw=1)
    fig.suptitle("CartPole DQN · Training seed 144")
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_policy(policy, path):
    positions = np.linspace(-2.4, 2.4, 81, dtype=np.float32)
    angles = np.linspace(-.2, .2, 81, dtype=np.float32)
    x, theta = np.meshgrid(positions, angles)
    zeros = np.zeros_like(x)
    states = np.stack([x, zeros, theta, zeros], axis=-1)
    actions = policy.actions(states)

    fig, ax = plt.subplots(figsize=(7.5, 4.6), layout="constrained")
    image = ax.pcolormesh(x, theta, actions, shading="nearest",
                          cmap=ListedColormap(["#3556a8", "#d36637"]), vmin=-.5, vmax=1.5)
    ax.scatter([0, 0, 0], [-.1, 0, .1], s=38, facecolors="white", edgecolors="#1a1a1a",
               linewidths=1.2, label="States discussed in the report")
    colorbar = fig.colorbar(image, ax=ax, ticks=[0, 1])
    colorbar.set_ticklabels(["Push left", "Push right"])
    ax.set(title="Greedy policy with both velocities fixed at zero",
           xlabel="Cart position (m)", ylabel="Pole angle (rad)", xlim=(-2.4, 2.4), ylim=(-.2, .2))
    ax.legend(loc="upper right")
    fig.savefig(path, dpi=150)
    plt.close(fig)


def rollout(policy, env, seed, recording=False):
    state, _ = env.reset(seed=seed)
    total, frames = 0.0, []
    step = 0
    while True:
        if recording and step % 2 == 0:
            frames.append(Image.fromarray(env.render()).resize((480, 320)))
        action = int(policy.actions(state))
        state, reward, terminated, truncated, _ = env.step(action)
        total += reward
        step += 1
        if terminated or truncated:
            return total, frames


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "artifacts")
    args = parser.parse_args()
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)

    with np.load(DATA / "policy_weights.npz", allow_pickle=False) as arrays:
        policy = GreedyPolicy(arrays)
        checkpoint = int(arrays["checkpoint_episode"].item())
    with (DATA / "training_history.csv").open(newline="", encoding="utf-8") as stream:
        plot_training(list(csv.DictReader(stream)), checkpoint, output / "training_curves.png")
    plot_policy(policy, output / "policy.png")
    with gym.make("CartPole-v1") as env:
        results = [(seed, rollout(policy, env, seed)[0]) for seed in range(30_000, 30_030)]
    with (output / "evaluation.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["evaluation_seed", "return"])
        writer.writerows(results)
    with gym.make("CartPole-v1", render_mode="rgb_array") as env:
        demo_reward, frames = rollout(policy, env, seed=900, recording=True)
        duration_ms = round(2_000 / env.metadata["render_fps"])
    frames[0].save(output / "cartpole_demo.gif", save_all=True, append_images=frames[1:],
                   duration=duration_ms, loop=0)
    rewards = [reward for _, reward in results]
    print(f"Mean return: {np.mean(rewards):.1f}/{CAP} across {len(results)} held-out episodes")
    print(f"Reached {CAP} steps: {rewards.count(CAP)}/{len(rewards)}")
    print(f"GIF demonstration return: {demo_reward:.0f}/{CAP} (reset seed 900)")


if __name__ == "__main__":
    main()
