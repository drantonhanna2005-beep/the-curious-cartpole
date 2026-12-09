"""Render the published solved agent to a high-quality MP4 video.

The video is H.264 (libx264) so it plays in every browser.  GitHub's README
renderer does not play repository-hosted MP4 files inline, so the README keeps
the GIF for automatic playback and links this MP4 for full-quality viewing;
the GitHub Pages showcase embeds the MP4 directly.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import gymnasium as gym
import imageio.v2 as imageio

from train_dqn import load_model


def record(model_path: str, out_path: str, seed: int = 900, fps: int = 50) -> dict:
    network = load_model(model_path)[0]
    network.eval()

    env = gym.make("CartPole-v1", render_mode="rgb_array")
    state, _ = env.reset(seed=seed)
    frames = []
    total = 0.0
    steps = 0
    done = False
    while not done:
        frames.append(env.render())
        action = network.act(state, epsilon=0.0)
        state, reward, terminated, truncated, _ = env.step(action)
        total += float(reward)
        steps += 1
        done = terminated or truncated
    env.close()

    if not frames:
        raise RuntimeError("no frames recorded")

    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    imageio.mimsave(
        out,
        frames,
        fps=fps,
        codec="libx264",
        quality=8,
        macro_block_size=None,
    )
    return {
        "path": str(out),
        "seed": seed,
        "return": total,
        "steps": steps,
        "fps": fps,
        "size_kb": round(out.stat().st_size / 1024, 1),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="artifacts/final_verified/cartpole_dqn.pth")
    parser.add_argument("--out", default="artifacts/final_verified/cartpole_demo.mp4")
    parser.add_argument("--seed", type=int, default=900)
    parser.add_argument("--fps", type=int, default=50)
    args = parser.parse_args()

    info = record(args.model, args.out, seed=args.seed, fps=args.fps)
    print(
        f"wrote {info['path']} | return={info['return']:.0f} | "
        f"steps={info['steps']} | {info['size_kb']} KB"
    )


if __name__ == "__main__":
    main()
