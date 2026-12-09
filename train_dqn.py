"""
train_dqn.py
============
Complete DQN training pipeline for The Curious CartPole (Stage 3, Task 3.2).

This is the integration layer that ties the team's modules together:

    dqn.py              -> DQN network + epsilon-greedy action selection   (Mina)
    replay_buffer.py    -> circular experience replay buffer               (Tarek)
    train_batch.py      -> Bellman target + TD loss + optimizer step       (Miran)
    target_validation.py-> target network, validation, best checkpoint     (Ali)

Corrections relative to the PDF skeleton
----------------------------------------
1. ``done`` stored in the replay buffer is ``terminated`` only. ``truncated`` (the
   500-step time limit) is used only to stop the episode loop, because a truncated state
   is not terminal and still has future value. This matches ``replay_buffer.py``.
2. Validation and final evaluation use separate environments and fixed seed ranges
   (validation 10000+, held-out test 20000+), so the reported score is not contaminated
   by training resets.
3. The best validation checkpoint is tracked and restored before the final test.
4. Every metric needed by Stage 4 is returned (rewards, losses, validation, epsilon).
"""

from __future__ import annotations

import copy
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.optim as optim

from dqn import DQN
from replay_buffer import ReplayBuffer
from target_validation import (
    BestModelTracker,
    TargetUpdater,
    create_target_network,
    final_evaluation,
    make_eval_env,
    validate_agent,
)
from train_batch import train_batch


def train_dqn(
    env,
    episodes: int = 500,
    hidden_dim: int = 128,
    lr: float = 1e-3,
    buffer_capacity: int = 10_000,
    batch_size: int = 64,
    gamma: float = 0.99,
    target_update_freq: int = 10,
    epsilon_start: float = 1.0,
    epsilon_end: float = 0.01,
    epsilon_decay: float = 200.0,
    val_interval: int = 50,
    val_episodes: int = 10,
    seed: Optional[int] = None,
    checkpoint_path: Optional[str] = None,
    verbose: bool = True,
) -> Dict:
    """Train a DQN agent on ``env`` and return networks, metrics, and test results.

    Parameters follow the project PDF. ``seed`` makes training reproducible.
    The function does not close ``env`` (the caller owns it).
    """
    if episodes < 1:
        raise ValueError(f"episodes must be positive, got {episodes!r}")
    if not 0.0 < gamma <= 1.0:
        raise ValueError(f"gamma must be in (0, 1], got {gamma!r}")
    if not 0.0 <= epsilon_end <= epsilon_start <= 1.0:
        raise ValueError("epsilon must satisfy 0 <= epsilon_end <= epsilon_start <= 1")

    if seed is not None:
        np.random.seed(seed)
        torch.manual_seed(seed)

    state_dim = env.observation_space.shape[0]
    action_dim = env.action_space.n

    q_network = DQN(state_dim, action_dim, hidden_dim)
    target_network = create_target_network(q_network)
    optimizer = optim.Adam(q_network.parameters(), lr=lr)
    replay_buffer = ReplayBuffer(buffer_capacity, seed=seed, num_actions=action_dim)
    updater = TargetUpdater(
        q_network, target_network, mode="hard", unit="episode", freq=target_update_freq
    )

    eval_env = make_eval_env()
    tracker = BestModelTracker(checkpoint_path)  # None => in-memory best weights only

    training_rewards: List[float] = []
    validation_rewards: List[Tuple[int, float]] = []
    losses: List[float] = []
    epsilons: List[float] = []
    td_errors: List[float] = []

    start = time.perf_counter()

    for episode in range(episodes):
        epsilon = epsilon_end + (epsilon_start - epsilon_end) * np.exp(
            -episode / float(epsilon_decay)
        )
        epsilons.append(float(epsilon))

        reset_seed = None if seed is None else int(seed) * 100_000 + episode
        state, _ = env.reset(seed=reset_seed)
        episode_reward = 0.0
        episode_losses: List[float] = []
        episode_td: List[float] = []
        terminated = truncated = False

        while not (terminated or truncated):
            action = q_network.act(state, epsilon=float(epsilon))
            next_state, reward, terminated, truncated, _ = env.step(action)

            # IMPORTANT: store terminated, not terminated or truncated.
            replay_buffer.push(state, action, reward, next_state, terminated)

            state = next_state
            episode_reward += float(reward)

            if replay_buffer.is_ready(batch_size):
                loss, td_error = train_batch(
                    q_network,
                    target_network,
                    optimizer,
                    replay_buffer,
                    batch_size,
                    gamma,
                    return_td_error=True,
                )
                episode_losses.append(loss)
                episode_td.append(float(td_error.abs().mean().item()))

        # Periodic target-network synchronisation (episode schedule).
        updater.on_episode_end(episode)

        training_rewards.append(float(episode_reward))
        losses.append(float(np.mean(episode_losses)) if episode_losses else float("nan"))
        td_errors.append(float(np.mean(episode_td)) if episode_td else float("nan"))

        if episode % val_interval == 0 or episode == episodes - 1:
            val_reward = validate_agent(eval_env, q_network, episodes=val_episodes)
            validation_rewards.append((episode, float(val_reward)))
            saved = tracker.update(episode, val_reward, q_network)
            if verbose:
                print(
                    f"Episode {episode:4d} | train {episode_reward:6.1f} | "
                    f"val {val_reward:6.1f} | eps {epsilon:.3f} | "
                    f"loss {losses[-1]:.4f}" + ("  *best saved*" if saved else "")
                )

    elapsed = time.perf_counter() - start

    # Restore the best validation weights before the held-out test.
    if tracker.best_episode is not None:
        tracker.load_best(q_network)

    test_stats = final_evaluation(
        q_network, episodes=20, seed=20000, return_stats=True
    )

    result = {
        "q_network": q_network,
        "target_network": target_network,
        "optimizer": optimizer,
        "replay_buffer": replay_buffer,
        "training_rewards": training_rewards,
        "validation_rewards": validation_rewards,
        "losses": losses,
        "td_errors": td_errors,
        "epsilons": epsilons,
        "best_episode": tracker.best_episode,
        "best_val_reward": tracker.best_reward,
        "test_stats": test_stats,
        "train_time_sec": float(elapsed),
        "config": {
            "hidden_dim": hidden_dim,
            "lr": lr,
            "buffer_capacity": buffer_capacity,
            "batch_size": batch_size,
            "gamma": gamma,
            "target_update_freq": target_update_freq,
            "epsilon_start": epsilon_start,
            "epsilon_end": epsilon_end,
            "epsilon_decay": epsilon_decay,
            "val_interval": val_interval,
            "val_episodes": val_episodes,
            "episodes": episodes,
            "seed": seed,
        },
    }

    eval_env.close()
    return result


def save_model(
    q_network: torch.nn.Module,
    path: str | Path = "cartpole_dqn.pth",
    training_rewards: Optional[List[float]] = None,
    validation_rewards: Optional[List[Tuple[int, float]]] = None,
    config: Optional[Dict] = None,
) -> Path:
    """Save weights + metrics + config (Stage 4.3)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model_state_dict": q_network.state_dict(),
            "training_rewards": training_rewards,
            "validation_rewards": validation_rewards,
            "config": config or {},
        },
        path,
    )
    return path


def load_model(
    path: str | Path = "cartpole_dqn.pth",
    state_dim: int = 4,
    action_dim: int = 2,
):
    """Load a model saved by :func:`save_model`.

    Uses ``weights_only=False`` because the checkpoint deliberately contains Python
    lists/dicts (metrics/config), which ``weights_only=True`` cannot reconstruct.
    Only load checkpoints you trust.
    """
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    config = checkpoint.get("config", {}) or {}
    network = DQN(
        state_dim,
        action_dim,
        hidden_dim=int(config.get("hidden_dim", 128)),
    )
    network.load_state_dict(checkpoint["model_state_dict"])
    network.eval()
    return (
        network,
        checkpoint.get("training_rewards"),
        checkpoint.get("validation_rewards"),
        config,
    )


def train_episode(
    env,
    q_network,
    target_network,
    optimizer,
    replay_buffer,
    batch_size: int = 64,
    gamma: float = 0.99,
    epsilon: float = 0.1,
    updater: Optional[TargetUpdater] = None,
    learn: bool = True,
) -> Dict:
    """One training episode (Stage 2.3 skeleton, corrected ``done`` handling)."""
    state, _ = env.reset()
    episode_reward = 0.0
    episode_losses: List[float] = []
    terminated = truncated = False

    while not (terminated or truncated):
        action = q_network.act(state, epsilon=epsilon)
        next_state, reward, terminated, truncated, _ = env.step(action)
        replay_buffer.push(state, action, reward, next_state, terminated)
        state = next_state
        episode_reward += float(reward)

        if learn and replay_buffer.is_ready(batch_size):
            episode_losses.append(
                train_batch(
                    q_network, target_network, optimizer, replay_buffer, batch_size, gamma
                )
            )
        if updater is not None:
            updater.on_step()

    return {
        "reward": episode_reward,
        "loss": float(np.mean(episode_losses)) if episode_losses else float("nan"),
        "steps": len(episode_losses),
    }
