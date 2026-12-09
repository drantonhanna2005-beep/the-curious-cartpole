"""
architectures.py
================
Member 8 (Anton) - Neural Network Architecture Comparison
Project: The Curious CartPole - Mastering Balance with Q-Learning (Stage 5, Task 5.2)

Defines and compares three DQN architectures built on Mina's base `DQN` class:
1. ShallowDQN (Baseline DQN): 4 -> 128 -> 128 -> 2  (17,410 parameters)
2. DeepDQN:                   4 -> 256 -> 128 -> 64 -> 2  (42,562 parameters)
3. WideDQN:                   4 -> 512 -> 2  (3,586 parameters)
"""

import sys
from pathlib import Path
from typing import Dict, Type
import torch
import torch.nn as nn

_REPO_ROOT = Path(__file__).resolve().parent.parent
if (_REPO_ROOT / "dqn.py").exists() and str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from dqn import DQN


class ShallowDQN(DQN):
    """Baseline 2-hidden-layer DQN (4 -> 128 -> ReLU -> 128 -> ReLU -> 2)."""

    def __init__(self, state_dim: int = 4, action_dim: int = 2, hidden_dim: int = 128):
        super().__init__(state_dim=state_dim, action_dim=action_dim, hidden_dim=hidden_dim)


class DeepDQN(DQN):
    """Deeper 3-hidden-layer DQN (4 -> 256 -> ReLU -> 128 -> ReLU -> 64 -> ReLU -> 2)."""

    def __init__(self, state_dim: int = 4, action_dim: int = 2):
        super().__init__(state_dim=state_dim, action_dim=action_dim)
        self.network = nn.Sequential(
            nn.Linear(state_dim, 256),
            nn.ReLU(),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, action_dim),
        )


class WideDQN(DQN):
    """Wider single-hidden-layer DQN (4 -> 512 -> ReLU -> 2)."""

    def __init__(self, state_dim: int = 4, action_dim: int = 2):
        super().__init__(state_dim=state_dim, action_dim=action_dim)
        self.network = nn.Sequential(
            nn.Linear(state_dim, 512),
            nn.ReLU(),
            nn.Linear(512, action_dim),
        )


ARCHITECTURES: Dict[str, Type[DQN]] = {
    "Shallow": ShallowDQN,
    "Deep": DeepDQN,
    "Wide": WideDQN,
}


def count_parameters(model: nn.Module, trainable_only: bool = True) -> int:
    """Return the number of parameters in a PyTorch model."""
    if trainable_only:
        return sum(p.numel() for p in model.parameters() if p.requires_grad)
    return sum(p.numel() for p in model.parameters())


def summarize_architecture(model: nn.Module) -> dict:
    """Return structural metadata (layer widths, depth, and parameter counts)."""
    linear_layers = [m for m in model.modules() if isinstance(m, nn.Linear)]
    layer_dims = [linear_layers[0].in_features] + [m.out_features for m in linear_layers]
    return {
        "layer_dims": layer_dims,
        "num_linear_layers": len(linear_layers),
        "num_hidden_layers": max(0, len(linear_layers) - 1),
        "total_params": count_parameters(model, trainable_only=False),
        "trainable_params": count_parameters(model, trainable_only=True),
    }


def build_architecture(name: str, state_dim: int = 4, action_dim: int = 2) -> DQN:
    """Instantiate an architecture by name ('Shallow', 'Deep', or 'Wide')."""
    if name not in ARCHITECTURES:
        raise ValueError(
            f"Unknown architecture '{name}'. Expected one of {list(ARCHITECTURES.keys())}."
        )
    return ARCHITECTURES[name](state_dim=state_dim, action_dim=action_dim)
