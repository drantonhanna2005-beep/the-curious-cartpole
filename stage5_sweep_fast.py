"""Fast 3x3 verification sweep (shorter runs, multi-threaded) for the showcase."""
from __future__ import annotations

import csv
import json
from pathlib import Path

import gymnasium as gym
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from train_dqn import train_dqn

torch.set_num_threads(4)
OUT = Path("artifacts/final_verified")
EPISODES = 60
SEED = 43
LRS = [1e-2, 1e-3, 1e-4]
HDS = [64, 128, 256]

rows = []
for lr in LRS:
    for hd in HDS:
        env = gym.make("CartPole-v1")
        res = train_dqn(
            env, episodes=EPISODES, hidden_dim=hd, lr=lr, seed=SEED,
            val_interval=30, val_episodes=5, verbose=False,
            checkpoint_path=None,
        )
        env.close()
        row = {
            "learning_rate": lr,
            "hidden_dim": hd,
            "final_train_mean20": round(float(np.mean(res["training_rewards"][-20:])), 2),
            "best_val": round(float(res["best_val_reward"]), 2),
            "test_mean": round(float(res["test_stats"]["mean"]), 2),
            "test_perfect": int(sum(1 for r in res["test_stats"]["rewards"] if r >= 500)),
            "train_time_s": round(float(res["train_time_sec"]), 1),
        }
        rows.append(row)
        print(row, flush=True)

with (OUT / "stage5_hyperparameter_sweep.csv").open("w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
    w.writeheader()
    w.writerows(rows)

grid = np.zeros((len(LRS), len(HDS)))
for r in rows:
    grid[LRS.index(r["learning_rate"]), HDS.index(r["hidden_dim"])] = r["test_mean"]

fig, ax = plt.subplots(figsize=(7.2, 4.4), dpi=150)
im = ax.imshow(grid, cmap="viridis", vmin=0, vmax=500, aspect="auto")
ax.set_xticks(range(len(HDS)), [str(h) for h in HDS])
ax.set_yticks(range(len(LRS)), [f"{lr:g}" for lr in LRS])
ax.set(xlabel="Hidden dimension", ylabel="Learning rate",
       title=f"Stage 5.1 - Held-out test reward ({EPISODES} training episodes)")
for i in range(len(LRS)):
    for j in range(len(HDS)):
        ax.text(j, i, f"{grid[i, j]:.0f}", ha="center", va="center",
                color="white" if grid[i, j] < 300 else "black", fontweight="bold")
fig.colorbar(im, ax=ax, label="Mean return (max 500)")
fig.tight_layout()
fig.savefig(OUT / "stage5_hyperparameter_heatmap.png")
plt.close(fig)

best = max(rows, key=lambda r: (r["best_val"], -r["learning_rate"], -r["hidden_dim"]))
summary = {"episodes": EPISODES, "seed": SEED, "rows": rows, "best": best,
           "note": "Fast verification sweep; the final agent is the separate 500-episode run."}
(OUT / "stage5_sweep.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
print("BEST", best)
