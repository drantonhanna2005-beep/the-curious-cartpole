"""
target_validation.py
====================
Member (Ali) - Target Network & Validation
Project: The Curious CartPole - Mastering Balance with Q-Learning (Stage 3, Tasks 3.2-3.3)

This module supplies the pieces of the training loop that are deliberately kept out of
``train_batch`` (the pure Bellman update):

* ``create_target_network`` / ``hard_update`` / ``soft_update``
      Build and synchronise the frozen target network used in the Bellman target.
* ``TargetUpdater``
      A small scheduler: hard update every N episodes, hard update every N steps, or a
      soft (Polyak) update after every step.
* ``validate_agent`` / ``final_evaluation``
      Greedy evaluation (epsilon = 0) on fixed reset seeds, with the network's train/eval
      mode restored afterwards. Validation never mutates the weights.
* ``BestModelTracker``
      Save the network whenever validation improves and restore the best weights later.

Design notes
------------
* ``done`` stored in the replay buffer must be ``terminated`` (not ``terminated or
  truncated``); this module only evaluates, so it has no opinion on that, but the training
  loop that uses it should follow the contract documented in ``replay_buffer.py``.
* Evaluation uses ``epsilon=0.0``. Exploration during validation would mix policy quality
  with luck and make model selection noisy.
* ``CartPole-v1`` is considered solved at a mean return of 475 (the v1 threshold).
"""

from __future__ import annotations

import copy
import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import gymnasium as gym
import numpy as np
import torch
import torch.nn as nn

SOLVED_THRESHOLD = 475.0


# --------------------------------------------------------------------------- #
# Target network
# --------------------------------------------------------------------------- #
def create_target_network(q_network: nn.Module) -> nn.Module:
    """Return an independent, frozen copy of ``q_network`` in evaluation mode.

    ``copy.deepcopy`` preserves the exact architecture (Shallow/Deep/Wide/custom), so this
    works for every network in the project, unlike rebuilding ``DQN(...)`` by hand.
    """
    target_network = copy.deepcopy(q_network)
    target_network.eval()
    for parameter in target_network.parameters():
        parameter.requires_grad_(False)
    return target_network


def hard_update(target_network: nn.Module, q_network: nn.Module) -> None:
    """Copy every weight/bias from ``q_network`` into ``target_network`` (in place)."""
    with torch.no_grad():
        target_network.load_state_dict(q_network.state_dict())
    # ``load_state_dict`` keeps requires_grad as it was, but be explicit: the target must
    # never accumulate gradients.
    for parameter in target_network.parameters():
        parameter.requires_grad_(False)


def soft_update(target_network: nn.Module, q_network: nn.Module, tau: float = 0.005) -> None:
    """Polyak averaging: ``target <- (1 - tau) * target + tau * q_network``.

    ``tau=1.0`` is equivalent to a hard update. Must be called under ``torch.no_grad()``
    semantics; the function handles that internally.
    """
    if not 0.0 < tau <= 1.0:
        raise ValueError(f"tau must be in (0, 1], got {tau!r}")
    with torch.no_grad():
        for target_parameter, q_parameter in zip(
            target_network.parameters(), q_network.parameters()
        ):
            target_parameter.mul_(1.0 - tau).add_(q_parameter, alpha=tau)
    for parameter in target_network.parameters():
        parameter.requires_grad_(False)


class TargetUpdater:
    """Schedule target-network synchronisation during training.

    Parameters
    ----------
    q_network, target_network:
        Online and target networks.
    mode:
        ``"hard"`` (periodic full copy) or ``"soft"`` (Polyak every step).
    unit:
        For ``mode="hard"``: ``"episode"`` or ``"step"``.
    freq:
        Period for hard updates (episodes or steps). Ignored for soft updates.
    tau:
        Polyak coefficient for soft updates.

    Usage
    -----
    Call ``updater.on_step()`` after every environment step and
    ``updater.on_episode_end(episode)`` at the end of every episode. Both return ``True``
    exactly when a synchronisation happened, which is convenient for logging/tests.
    """

    def __init__(
        self,
        q_network: nn.Module,
        target_network: nn.Module,
        mode: str = "hard",
        unit: str = "episode",
        freq: int = 10,
        tau: float = 0.005,
    ):
        if mode not in ("hard", "soft"):
            raise ValueError(f"mode must be 'hard' or 'soft', got {mode!r}")
        if unit not in ("episode", "step"):
            raise ValueError(f"unit must be 'episode' or 'step', got {unit!r}")
        if not isinstance(freq, (int, np.integer)) or isinstance(freq, bool) or freq < 1:
            raise ValueError(f"freq must be a positive integer, got {freq!r}")
        if not 0.0 < tau <= 1.0:
            raise ValueError(f"tau must be in (0, 1], got {tau!r}")

        self.q_network = q_network
        self.target_network = target_network
        self.mode = mode
        self.unit = unit
        self.freq = int(freq)
        self.tau = float(tau)

        self.num_syncs = 0
        self._step_count = 0

    def on_step(self) -> bool:
        """Call after every environment step. Returns True if the target was updated."""
        self._step_count += 1

        if self.mode == "soft":
            soft_update(self.target_network, self.q_network, self.tau)
            self.num_syncs += 1
            return True

        if self.unit == "step" and self._step_count % self.freq == 0:
            hard_update(self.target_network, self.q_network)
            self.num_syncs += 1
            return True
        return False

    def on_episode_end(self, episode: int) -> bool:
        """Call at the end of ``episode``. Returns True if the target was updated."""
        if self.mode == "hard" and self.unit == "episode" and episode % self.freq == 0:
            hard_update(self.target_network, self.q_network)
            self.num_syncs += 1
            return True
        return False


# --------------------------------------------------------------------------- #
# Validation / evaluation
# --------------------------------------------------------------------------- #
def make_eval_env(env_id: str = "CartPole-v1", render_mode: Optional[str] = None) -> gym.Env:
    """Create the evaluation environment (separate from the training environment)."""
    kwargs: Dict[str, Any] = {}
    if render_mode is not None:
        kwargs["render_mode"] = render_mode
    return gym.make(env_id, **kwargs)


def _run_episode(
    env: gym.Env,
    q_network: nn.Module,
    seed: Optional[int],
    render: bool = False,
) -> tuple[float, List[np.ndarray]]:
    """Run one greedy episode; optionally collect RGB frames."""
    state, _ = env.reset(seed=seed)
    total_reward = 0.0
    done = False
    frames: List[np.ndarray] = []

    def capture() -> None:
        if not render:
            return
        frame = env.render()
        if isinstance(frame, np.ndarray):
            frames.append(frame)

    capture()  # initial frame for a GIF/recording
    while not done:
        action = q_network.act(state, epsilon=0.0)  # greedy: no exploration
        state, reward, terminated, truncated, _ = env.step(action)
        total_reward += float(reward)
        done = terminated or truncated
        capture()

    return total_reward, frames


def validate_agent(
    env: gym.Env,
    q_network: nn.Module,
    episodes: int = 10,
    seed: Optional[int] = 10000,
    render: bool = False,
    return_stats: bool = False,
):
    """Evaluate ``q_network`` greedily (epsilon = 0) and return the mean return.

    Parameters
    ----------
    env:
        Evaluation environment (use a dedicated one, never the training env).
    episodes:
        Number of evaluation episodes.
    seed:
        Episode ``i`` resets with ``seed + i``. The default (10000) keeps validation
        reproducible and disjoint from the final held-out test seeds (20000+), which is
        how the project implements a real training/validation/test split.
    render:
        If True, call ``env.render()`` and collect frames when the env returns RGB arrays.
    return_stats:
        If True, return a dict with mean/std/min/max/rewards/solved (plus frames when
        rendering) instead of only the mean.

    The network's ``training`` flag is restored on exit and the weights are never changed.
    """
    if not isinstance(episodes, (int, np.integer)) or isinstance(episodes, bool) or episodes < 1:
        raise ValueError(f"episodes must be a positive integer, got {episodes!r}")
    if seed is not None and not isinstance(seed, (int, np.integer)):
        raise ValueError(f"seed must be an integer or None, got {seed!r}")

    was_training = q_network.training
    q_network.eval()

    rewards: List[float] = []
    all_frames: List[np.ndarray] = []
    try:
        for episode in range(int(episodes)):
            episode_seed = None if seed is None else int(seed) + episode
            episode_reward, frames = _run_episode(
                env, q_network, episode_seed, render=render
            )
            rewards.append(episode_reward)
            all_frames.extend(frames)
    finally:
        # Restore mode even if the environment raises mid-episode.
        q_network.train(was_training)

    array = np.asarray(rewards, dtype=np.float64)
    stats: Dict[str, Any] = {
        "mean": float(array.mean()),
        "std": float(array.std()),
        "min": float(array.min()),
        "max": float(array.max()),
        "rewards": rewards,
        "solved": bool(array.mean() >= SOLVED_THRESHOLD),
    }
    if render:
        stats["frames"] = all_frames

    return stats if return_stats else stats["mean"]


def final_evaluation(
    q_network: nn.Module,
    episodes: int = 10,
    seed: int = 20000,
    env_id: str = "CartPole-v1",
    render: bool = False,
    return_stats: bool = True,
):
    """Evaluate the final policy on unseen reset seeds and close the environment.

    Default seeds (20000+) are disjoint from the training seeds and from the validation
    seeds (10000+), so this is a genuine held-out test.
    """
    env = make_eval_env(env_id, render_mode="rgb_array" if render else None)
    try:
        return validate_agent(
            env,
            q_network,
            episodes=episodes,
            seed=seed,
            render=render,
            return_stats=return_stats,
        )
    finally:
        env.close()


# --------------------------------------------------------------------------- #
# Best-model checkpointing
# --------------------------------------------------------------------------- #
class BestModelTracker:
    """Keep the weights of the best validation episode on disk.

    ``update`` returns True only when the reward is strictly better than the best seen so
    far, so the file always contains the best checkpoint. ``load_best`` restores it.
    """

    def __init__(self, path: Optional[str | os.PathLike] = "best_cartpole_dqn.pth"):
        # ``path=None`` keeps the best weights in memory only (useful for tests and for
        # short runs that should not leave checkpoint files behind).
        self.path = Path(path) if path is not None else None
        self.best_episode: Optional[int] = None
        self.best_reward: float = -float("inf")
        self._best_state_dict: Optional[Dict[str, torch.Tensor]] = None
        if self.path is not None:
            self.path.parent.mkdir(parents=True, exist_ok=True)

    def update(self, episode: int, reward: float, q_network: nn.Module) -> bool:
        """Save ``q_network`` if ``reward`` is the best so far. Returns True if saved."""
        reward = float(reward)
        if not np.isfinite(reward):
            raise ValueError(f"reward must be finite, got {reward!r}")
        if self.best_episode is not None and reward <= self.best_reward:
            return False

        self.best_episode = int(episode)
        self.best_reward = reward
        # Keep an in-memory copy so path=None works and so load_best never depends on a
        # file that a different run may have overwritten.
        self._best_state_dict = {
            key: value.detach().clone() for key, value in q_network.state_dict().items()
        }
        if self.path is not None:
            # Save only tensor weights: portable and safe to load with weights_only=True.
            torch.save(self._best_state_dict, self.path)
        return True

    def load_best(self, q_network: nn.Module) -> nn.Module:
        """Load the saved best weights into ``q_network`` (in place) and return it."""
        if self.best_episode is None:
            raise FileNotFoundError("no best model has been saved yet")

        state_dict = self._best_state_dict
        if state_dict is None:
            # Tracker restored from disk without calling update() in this process.
            if self.path is None or not self.path.exists():
                raise FileNotFoundError(f"no best model has been saved at {self.path}")
            try:
                state_dict = torch.load(self.path, map_location="cpu", weights_only=True)
            except TypeError:  # torch < 2.0 has no weights_only argument
                state_dict = torch.load(self.path, map_location="cpu")
        q_network.load_state_dict(state_dict)
        return q_network

    def __repr__(self) -> str:
        return (
            f"BestModelTracker(path={str(self.path)!r}, "
            f"best_episode={self.best_episode}, best_reward={self.best_reward})"
        )
