"""Train one configuration/seed and write a compact JSON result (for seed selection)."""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import gymnasium as gym
import numpy as np
import torch

from train_dqn import save_model, train_dqn

sys.stdout.reconfigure(encoding="utf-8")
torch.set_num_threads(1)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--episodes", type=int, default=800)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--hidden", type=int, default=128)
    p.add_argument("--decay", type=float, default=200.0)
    p.add_argument("--val-interval", type=int, default=50)
    p.add_argument("--out", type=str, default="artifacts/seed_search")
    args = p.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    tag = f"seed{args.seed}_lr{args.lr:g}_hd{args.hidden}_decay{args.decay:g}"
    ckpt = out / f"{tag}.pth"

    env = gym.make("CartPole-v1")
    t0 = time.perf_counter()
    res = train_dqn(
        env,
        episodes=args.episodes,
        hidden_dim=args.hidden,
        lr=args.lr,
        epsilon_decay=args.decay,
        val_interval=args.val_interval,
        val_episodes=10,
        seed=args.seed,
        checkpoint_path=str(ckpt),
        verbose=False,
    )
    env.close()
    save_model(
        res["q_network"], ckpt.parent / f"{tag}_full.pth",
        res["training_rewards"], [list(v) for v in res["validation_rewards"]],
        {**res["config"], "hidden_dim": args.hidden},
    )

    data = {
        "tag": tag,
        "seed": args.seed,
        "episodes": args.episodes,
        "lr": args.lr,
        "hidden_dim": args.hidden,
        "epsilon_decay": args.decay,
        "val_interval": args.val_interval,
        "best_episode": res["best_episode"],
        "best_val_reward": res["best_val_reward"],
        "test_mean": res["test_stats"]["mean"],
        "test_std": res["test_stats"]["std"],
        "test_min": res["test_stats"]["min"],
        "test_max": res["test_stats"]["max"],
        "test_perfect": sum(1 for r in res["test_stats"]["rewards"] if r >= 500),
        "final_train_mean20": float(np.mean(res["training_rewards"][-20:])),
        "train_time_sec": res["train_time_sec"],
        "checkpoint": str(ckpt),
    }
    (out / f"{tag}.json").write_text(json.dumps(data, indent=2), encoding="utf-8")
    print(json.dumps(data, indent=2))


if __name__ == "__main__":
    main()
