"""
dqn.py - DQN neural network (Mina Amjad)

Network: 4 -> 128 -> ReLU -> 128 -> ReLU -> 2
The 2 outputs are Q(s, left) and Q(s, right).
"""

import numpy as np
import torch
import torch.nn as nn


class DQN(nn.Module):
    def __init__(self, state_dim, action_dim, hidden_dim=128):
        super().__init__()
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.network = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, action_dim),  # no activation: Q-values are not probabilities
        )

    def forward(self, x):
        """x: one state (4,) or a batch (batch_size, 4) -> Q-values (2,) or (batch_size, 2)."""
        return self.network(x)

    def act(self, state, epsilon=0.0):
        """Epsilon-greedy action for ONE state."""
        if not 0.0 <= epsilon <= 1.0:
            raise ValueError(f"epsilon must be between 0 and 1, got {epsilon}")

        state = torch.as_tensor(state, dtype=torch.float32)
        if state.shape != (self.state_dim,):
            raise ValueError(f"expected one state of shape ({self.state_dim},), got {tuple(state.shape)}")

        # Only draw from the RNG when exploration is actually possible. Drawing
        # unconditionally would make greedy validation (epsilon=0) consume the global
        # NumPy RNG stream, so changing the validation interval would silently change the
        # training trajectory and break reproducibility.
        if epsilon > 0.0 and np.random.random() < epsilon:
            return np.random.randint(self.action_dim)      # explore: random action

        with torch.no_grad():                               # exploit: best Q-value
            q_values = self.forward(state.unsqueeze(0))
            return q_values.argmax().item()
