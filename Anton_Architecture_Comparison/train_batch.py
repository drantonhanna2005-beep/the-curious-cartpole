"""
train_batch.py
==============
Member 3 (Miran Nageh) - Bellman Equation & Optimization
Project: The Curious CartPole - Mastering Balance with Q-Learning (Stage 3, Task 3.1)
"""

import torch
import torch.nn as nn


def train_batch(
    q_network,
    target_network,
    optimizer,
    replay_buffer,
    batch_size,
    gamma,
    criterion=None,
    max_grad_norm=1.0,
    return_td_error=False,
):
    """Train q_network on one sampled batch using the Bellman target and target_network.
    
    Returns:
        float: loss.item() (and optionally td_error.detach() if return_td_error=True).
    """
    if len(replay_buffer) < batch_size:
        raise ValueError(
            f"Not enough samples in replay_buffer ({len(replay_buffer)}) for batch_size ({batch_size})."
        )
    if not (0.0 <= gamma <= 1.0):
        raise ValueError(f"gamma must be between 0.0 and 1.0, got {gamma}.")

    if criterion is None:
        criterion = nn.MSELoss()

    device = next(q_network.parameters()).device

    # Sample batch from replay buffer (returns numpy arrays from Tarek's buffer)
    states, actions, rewards, next_states, dones = replay_buffer.sample(batch_size)

    # Convert arrays to PyTorch tensors on the appropriate device
    states_t = torch.as_tensor(states, dtype=torch.float32, device=device)
    actions_t = torch.as_tensor(actions, dtype=torch.long, device=device).unsqueeze(1)
    rewards_t = torch.as_tensor(rewards, dtype=torch.float32, device=device).unsqueeze(1)
    next_states_t = torch.as_tensor(next_states, dtype=torch.float32, device=device)
    dones_t = torch.as_tensor(dones, dtype=torch.float32, device=device).unsqueeze(1)

    # Current Q-values for actions actually taken: Q(s, a)
    current_q = q_network(states_t).gather(1, actions_t)

    # Target Q-values using frozen target_network: r + gamma * max_a' Q_target(s', a') * (1 - done)
    with torch.no_grad():
        next_q = target_network(next_states_t).max(dim=1, keepdim=True)[0]
        target_q = rewards_t + gamma * next_q * (1.0 - dones_t)

    # Compute TD Error (target - current)
    td_error = target_q - current_q

    # Compute Loss
    loss = criterion(current_q, target_q)

    # Optimize: Zero gradients, Backpropagation, Gradient Clipping, Optimizer Step
    optimizer.zero_grad()
    loss.backward()
    if max_grad_norm is not None:
        nn.utils.clip_grad_norm_(q_network.parameters(), max_grad_norm)
    optimizer.step()

    if return_td_error:
        return float(loss.item()), td_error.detach()
    return float(loss.item())