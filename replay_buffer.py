"""
replay_buffer.py
================
Member 1 (Tarek) - Experience Replay Buffer
Project: The Curious CartPole - Mastering Balance with Q-Learning (Stage 2, Task 2.1)

A fixed-capacity *circular* buffer of transitions

    (state, action, reward, next_state, done)

The agent pushes every transition it experiences; the trainer samples random
mini-batches from it. Random sampling breaks the correlation between consecutive
steps (which would otherwise destabilise the network) and lets every transition be
reused many times. When the buffer is full, the newest transition overwrites the
oldest one.

Agreed data format (see the README for the team):

    push(state, action, reward, next_state, done)

    sample(batch_size) -> (states, actions, rewards, next_states, dones)
        states      float32  (B, state_dim)
        actions     int64    (B,)
        rewards     float32  (B,)
        next_states float32  (B, state_dim)
        dones       float32  (B,)   1.0 = terminal, 0.0 = not terminal

This is exactly the order/dtypes that ``train_batch`` in the project PDF expects
(torch.FloatTensor(states), torch.LongTensor(actions).unsqueeze(1), ...).

IMPORTANT - ``done`` must be ``terminated``, not ``terminated or truncated``
    Gymnasium returns ``terminated`` (the pole really fell / cart left the track) and
    ``truncated`` (time limit of 500 steps reached) separately. The Bellman target is
    ``r + gamma * max Q(s') * (1 - done)``. After a time-limit truncation the state is
    NOT terminal - the pole is still balanced and has future value - so pass
    ``done=terminated`` to ``push``. Passing ``terminated or truncated`` teaches the
    agent that surviving 500 steps leads to zero future reward, which hurts exactly
    the episodes we care about (the successful ones). Use ``terminated or truncated``
    only to decide when to stop the episode loop.
"""

from __future__ import annotations

import numpy as np


def _is_int(x):
    """True for python / numpy integers (bool and floats are rejected)."""
    return isinstance(x, (int, np.integer)) and not isinstance(x, (bool, np.bool_))


def _check_batch_size(batch_size):
    if not _is_int(batch_size) or batch_size < 1:
        raise ValueError(f"batch_size must be a positive integer, got {batch_size!r}")


class ReplayBuffer:
    """Fixed-size circular experience replay buffer (numpy-backed)."""

    def __init__(self, capacity, seed=None, num_actions=None):
        """
        capacity    : maximum number of transitions stored (must be a positive int).
        seed        : optional seed for reproducible sampling (None = random).
        num_actions : optional size of the action space (2 for CartPole). If given,
                      ``push`` rejects actions outside ``0 .. num_actions - 1``.
        """
        if not _is_int(capacity) or capacity < 1:
            raise ValueError(f"capacity must be a positive integer, got {capacity!r}")
        if num_actions is not None and (not _is_int(num_actions) or num_actions < 1):
            raise ValueError(f"num_actions must be a positive integer or None, got {num_actions!r}")
        self.capacity = int(capacity)
        self.num_actions = None if num_actions is None else int(num_actions)
        self.position = 0           # index where the NEXT transition will be written
        self._size = 0              # number of valid transitions currently stored
        self._rng = np.random.default_rng(seed)

        # Arrays are allocated lazily on the first push, when state_dim is known.
        self._states = None
        self._actions = None
        self._rewards = None
        self._next_states = None
        self._dones = None

    # ------------------------------------------------------------------ #
    def _allocate(self, state_dim):
        n = self.capacity
        self._states = np.zeros((n, state_dim), dtype=np.float32)
        self._next_states = np.zeros((n, state_dim), dtype=np.float32)
        self._actions = np.zeros(n, dtype=np.int64)
        self._rewards = np.zeros(n, dtype=np.float32)
        self._dones = np.zeros(n, dtype=np.float32)

    def push(self, state, action, reward, next_state, done):
        """Save one transition. If the buffer is full, overwrite the oldest one.

        ``done`` should be ``terminated`` (not ``truncated``) - see module docstring.
        """
        # ---- validate everything BEFORE touching the buffer, so a rejected push
        # ---- never leaves it in a half-written state.
        state = np.asarray(state, dtype=np.float32).reshape(-1)
        next_state = np.asarray(next_state, dtype=np.float32).reshape(-1)
        if state.shape != next_state.shape:
            raise ValueError(f"state and next_state shapes differ: {state.shape} vs {next_state.shape}")
        if self._states is not None and state.shape[0] != self._states.shape[1]:
            raise ValueError(f"expected state of dimension {self._states.shape[1]}, got {state.shape[0]}")
        # NaN / Inf would silently poison the network weights during training.
        if not (np.isfinite(state).all() and np.isfinite(next_state).all()):
            raise ValueError("state/next_state contain NaN or Inf")
        if not np.isfinite(reward):
            raise ValueError(f"reward must be finite, got {reward!r}")
        # `int(1.7)` would silently become 1, so require a real integer action.
        if not _is_int(action) or action < 0:
            raise ValueError(f"action must be a non-negative integer, got {action!r}")
        if self.num_actions is not None and action >= self.num_actions:
            raise ValueError(f"action {action} is outside the action space 0..{self.num_actions - 1}")

        if self._states is None:
            self._allocate(state.shape[0])

        i = self.position
        self._states[i] = state
        self._actions[i] = int(action)
        self._rewards[i] = float(reward)
        self._next_states[i] = next_state
        self._dones[i] = float(bool(done))

        self.position = (i + 1) % self.capacity       # wrap around -> circular buffer
        self._size = min(self._size + 1, self.capacity)

    def sample(self, batch_size):
        """Return ``batch_size`` distinct random transitions as five numpy arrays.

        Order: states, actions, rewards, next_states, dones (dtypes in module docstring).
        Sampling is uniform and without replacement inside a batch. Returned arrays are
        copies, so modifying them never corrupts the buffer.
        """
        _check_batch_size(batch_size)
        if batch_size > self._size:
            raise ValueError(f"cannot sample {batch_size} transitions from a buffer holding {self._size}")

        idx = self._rng.choice(self._size, size=batch_size, replace=False)
        return (self._states[idx],            # fancy indexing => copies
                self._actions[idx],
                self._rewards[idx],
                self._next_states[idx],
                self._dones[idx])

    def __len__(self):
        """Number of transitions currently stored (never exceeds ``capacity``)."""
        return self._size

    # ----------------------------- helpers ----------------------------- #
    def is_ready(self, batch_size):
        """True if at least ``batch_size`` transitions are stored (safe to sample).

        Raises ValueError for a non-positive / non-integer ``batch_size``, exactly like
        ``sample`` does, so the two can never disagree.
        """
        _check_batch_size(batch_size)
        return self._size >= batch_size

    def clear(self):
        """Forget all stored transitions (keeps the allocated memory)."""
        self.position = 0
        self._size = 0

    def __repr__(self):
        return f"ReplayBuffer(size={self._size}, capacity={self.capacity})"
