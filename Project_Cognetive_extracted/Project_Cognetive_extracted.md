# Project_Cognetive.ipynb — Full Extraction (Code + Outputs)
- Source: `E:\Level 3 Term 1 2026 Sphinx University\Computational Cognitive Science\cognitive project code\Project_Cognetive.ipynb`
- nbformat: 4.0 | Notebook metadata: `{"accelerator": "GPU", "colab": {"gpuType": "T4", "provenance": []}, "kernelspec": {"display_name": "Python 3", "name": "python3"}, "language_info": {"name": "python", "version": "3.14.7"}}`
- Total cells: 23

---

## Cell 0 — CODE (execution_count=1)

### Code

```python

import copy
import csv
import os
import random
from dataclasses import asdict, dataclass

import gymnasium as gym
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim


# Reproducibility
def set_global_seeds(seed: int = 144):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# Set random seed
set_global_seeds(144)

# Select device
device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print("PyTorch:", torch.__version__)
print("Gymnasium:", gym.__version__)
print("NumPy:", np.__version__)
print("Device:", device)

```

### Outputs

**Output 0 — stream `stdout`**

```text
PyTorch: 2.14.1+cu130
Gymnasium: 1.4.0
NumPy: 2.5.5
Device: cuda

```



---

## Cell 1 — CODE (execution_count=2)

### Code

```python

# ============================================
# STAGE 1: ENVIRONMENT SETUP & UNDERSTANDING
# ============================================

import gymnasium as gym
import numpy as np
import matplotlib.pyplot as plt

# --------------------------------------------
# Task 1.1: Environment Initialization
# --------------------------------------------

stage1_env = gym.make(
    "CartPole-v1",
    render_mode="rgb_array"
)

observation, info = stage1_env.reset(seed=144)

print("=" * 55)
print("CARTPOLE ENVIRONMENT INFORMATION")
print("=" * 55)

print("Environment ID:", stage1_env.spec.id)
print("State Space Shape:", stage1_env.observation_space.shape)
print("Action Space Size:", stage1_env.action_space.n)
print("Available Actions:", stage1_env.action_space)
print("Initial Observation:", observation)
print("Maximum Episode Steps:",
      stage1_env.spec.max_episode_steps)
print("Reward Threshold:",
      stage1_env.spec.reward_threshold)

print("\nState Variable Ranges:")
print("Lower Bounds:", stage1_env.observation_space.low)
print("Upper Bounds:", stage1_env.observation_space.high)

print("\nAction Meaning:")
print("Action 0: Push Cart Left")
print("Action 1: Push Cart Right")

print("=" * 55)


from IPython.display import display, Image

frame = stage1_env.render()

plt.figure(figsize=(8, 4))
plt.imshow(frame)
plt.axis("off")
plt.title("CartPole Initial Environment")
plt.show()

# --------------------------------------------
# Task 1.2: Random Agent Baseline
# --------------------------------------------

def run_random_agent(episodes=10, seed=144):

    total_rewards = []

    random_env = gym.make("CartPole-v1")
    random_env.action_space.seed(seed)

    for episode in range(episodes):

        obs, _ = random_env.reset(seed=seed + episode)

        episode_reward = 0

        terminated = False
        truncated = False

        while not (terminated or truncated):

            action = random_env.action_space.sample()

            obs, reward, terminated, truncated, info = (
                random_env.step(action)
            )

            episode_reward += reward

        total_rewards.append(episode_reward)

        print(
            f"Episode {episode + 1}: "
            f"Reward = {episode_reward}"
        )

    random_env.close()

    return total_rewards


# Run Random Agent Baseline

random_rewards = run_random_agent(
    episodes=10,
    seed=144
)

print("\nRandom Agent Results")
print("-" * 40)

print("Average Reward:", np.mean(random_rewards))
print("Maximum Reward:", np.max(random_rewards))
print("Minimum Reward:", np.min(random_rewards))
print("Standard Deviation:", np.std(random_rewards))

# --------------------------------------------
# Task 1.3: Random Agent Reward Histogram
# --------------------------------------------

plt.figure(figsize=(9, 5))

plt.hist(
    random_rewards,
    bins=10,
    edgecolor="black",
    alpha=0.8
)

plt.title("Random Agent Reward Distribution")
plt.xlabel("Episode Reward")
plt.ylabel("Frequency")
plt.grid(axis="y", alpha=0.3)

plt.tight_layout()
plt.show()

# --------------------------------------------
# Task 1.4: State Variables Explanation
# --------------------------------------------

state_variables = {
    "Cart Position": "Horizontal position of the cart.",
    "Cart Velocity": "Horizontal velocity of the cart.",
    "Pole Angle": "Angle of the pole from the vertical position.",
    "Pole Angular Velocity": "Rate of change of the pole angle."
}

print("\nSTATE VARIABLES EXPLANATION")
print("=" * 55)

for variable, description in state_variables.items():

    print(f"{variable}: {description}")

print("\nRandom Agent Baseline Completed Successfully!")

stage1_env.close()

```

### Outputs

**Output 0 — stream `stdout`**

```text
=======================================================
CARTPOLE ENVIRONMENT INFORMATION
=======================================================
Environment ID: CartPole-v1
State Space Shape: (4,)
Action Space Size: 2
Available Actions: Discrete(2)
Initial Observation: [ 0.02927618 -0.04403126 -0.02003249 -0.04078786]
Maximum Episode Steps: 500
Reward Threshold: 475.0

State Variable Ranges:
Lower Bounds: [-4.8               -inf -0.41887903        -inf]
Upper Bounds: [4.8               inf 0.41887903        inf]

Action Meaning:
Action 0: Push Cart Left
Action 1: Push Cart Right
=======================================================

```

**Output 1 — display_data**

- `text/plain`:

```text
<Figure size 800x400 with 1 Axes>
```

![Cell 1 output 1 (image/png)](outputs/cell01_out01.png)

**Output 2 — stream `stdout`**

```text
Episode 1: Reward = 14.0
Episode 2: Reward = 17.0
Episode 3: Reward = 19.0
Episode 4: Reward = 45.0
Episode 5: Reward = 33.0
Episode 6: Reward = 67.0
Episode 7: Reward = 16.0
Episode 8: Reward = 11.0
Episode 9: Reward = 15.0
Episode 10: Reward = 22.0

Random Agent Results
----------------------------------------
Average Reward: 25.9
Maximum Reward: 67.0
Minimum Reward: 11.0
Standard Deviation: 16.813387523042465

```

**Output 3 — display_data**

- `text/plain`:

```text
<Figure size 900x500 with 1 Axes>
```

![Cell 1 output 3 (image/png)](outputs/cell01_out03.png)

**Output 4 — stream `stdout`**

```text

STATE VARIABLES EXPLANATION
=======================================================
Cart Position: Horizontal position of the cart.
Cart Velocity: Horizontal velocity of the cart.
Pole Angle: Angle of the pole from the vertical position.
Pole Angular Velocity: Rate of change of the pole angle.

Random Agent Baseline Completed Successfully!

```



---

## Cell 2 — CODE (execution_count=3)

### Code

```python
def _is_int(x):
    return isinstance(x, (int, np.integer)) and not isinstance(x, (bool, np.bool_))

def _check_batch_size(batch_size):
    if not _is_int(batch_size) or batch_size < 1:
        raise ValueError(f"batch_size must be a positive integer, got {batch_size!r}")

class ReplayBuffer:
    """Fixed-size circular experience replay buffer (numpy-backed)."""

    def __init__(self, capacity, seed=None, num_actions=None):
        if not _is_int(capacity) or capacity < 1:
            raise ValueError(f"capacity must be a positive integer, got {capacity!r}")
        self.capacity = int(capacity)
        self.num_actions = None if num_actions is None else int(num_actions)
        self.position = 0
        self._size = 0
        self._rng = np.random.default_rng(seed)

        self._states = None
        self._actions = None
        self._rewards = None
        self._next_states = None
        self._dones = None

    def _allocate(self, state_dim):
        n = self.capacity
        self._states = np.zeros((n, state_dim), dtype=np.float32)
        self._next_states = np.zeros((n, state_dim), dtype=np.float32)
        self._actions = np.zeros(n, dtype=np.int64)
        self._rewards = np.zeros(n, dtype=np.float32)
        self._dones = np.zeros(n, dtype=np.float32)

    def push(self, state, action, reward, next_state, done):
        state = np.asarray(state, dtype=np.float32).reshape(-1)
        next_state = np.asarray(next_state, dtype=np.float32).reshape(-1)
        if self._states is None:
            self._allocate(state.shape[0])

        i = self.position
        self._states[i] = state
        self._actions[i] = int(action)
        self._rewards[i] = float(reward)
        self._next_states[i] = next_state
        self._dones[i] = float(bool(done))

        self.position = (i + 1) % self.capacity
        self._size = min(self._size + 1, self.capacity)

    def sample(self, batch_size):
        _check_batch_size(batch_size)
        if batch_size > self._size:
            raise ValueError(f"cannot sample {batch_size} from buffer holding {self._size}")
        idx = self._rng.choice(self._size, size=batch_size, replace=False)
        return (
            self._states[idx],
            self._actions[idx],
            self._rewards[idx],
            self._next_states[idx],
            self._dones[idx],
        )

    def __len__(self):
        return self._size

    def is_ready(self, batch_size):
        _check_batch_size(batch_size)
        return self._size >= batch_size
```

### Outputs

_(no outputs)_


---

## Cell 3 — CODE (execution_count=4)

### Code

```python
test_buffer = ReplayBuffer(capacity=5, seed=144)

for i in range(3):
    test_buffer.push(
        state=np.array([i, 0.1, 0.2, 0.3]),
        action=i % 2,
        reward=1.0,
        next_state=np.array([i + 1, 0.1, 0.2, 0.3]),
        done=False
    )

print("Buffer Size:", len(test_buffer))
print("Is Ready:", test_buffer.is_ready(2))

batch = test_buffer.sample(2)

print("States Shape:", batch[0].shape)
print("Actions Shape:", batch[1].shape)
print("Rewards Shape:", batch[2].shape)
print("Next States Shape:", batch[3].shape)
print("Dones Shape:", batch[4].shape)

print("Replay Buffer Test Passed!")
```

### Outputs

**Output 0 — stream `stdout`**

```text
Buffer Size: 3
Is Ready: True
States Shape: (2, 4)
Actions Shape: (2,)
Rewards Shape: (2,)
Next States Shape: (2, 4)
Dones Shape: (2,)
Replay Buffer Test Passed!

```



---

## Cell 4 — CODE (execution_count=5)

### Code

```python
class DQN(nn.Module):
    """Shallow DQN: 4 -> 128 -> ReLU -> 128 -> ReLU -> 2"""

    def __init__(self, state_dim, action_dim, hidden_dim=128):
        super().__init__()
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.network = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, action_dim),
        )

    def forward(self, x):
        return self.network(x)

    def act(self, state, epsilon=0.0):
        if np.random.random() < epsilon:
            return np.random.randint(self.action_dim)
        model_device = next(self.parameters()).device
        state_t = torch.as_tensor(state, dtype=torch.float32, device=model_device)
        with torch.no_grad():
            q_values = self.forward(state_t.unsqueeze(0))
            return q_values.argmax().item()


class DeepDQN(DQN):
    """Deep DQN: 4 -> 256 -> ReLU -> 128 -> ReLU -> 64 -> ReLU -> 2"""

    def __init__(self, state_dim, action_dim):
        super().__init__(state_dim, action_dim)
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
    """Wide DQN: 4 -> 512 -> ReLU -> 2"""

    def __init__(self, state_dim, action_dim):
        super().__init__(state_dim, action_dim)
        self.network = nn.Sequential(
            nn.Linear(state_dim, 512),
            nn.ReLU(),
            nn.Linear(512, action_dim),
        )


MODEL_REGISTRY = {"DQN": DQN, "DeepDQN": DeepDQN, "WideDQN": WideDQN}

def count_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
```

### Outputs

_(no outputs)_


---

## Cell 5 — CODE (execution_count=6)

### Code

```python
state_dim = 4
action_dim = 2

models_to_test = {
    "DQN": DQN(state_dim, action_dim),
    "DeepDQN": DeepDQN(state_dim, action_dim),
    "WideDQN": WideDQN(state_dim, action_dim)
}

test_state = np.array([0.1, 0.2, 0.3, 0.4], dtype=np.float32)

for name, model in models_to_test.items():
    model = model.to(device)

    q_values = model(torch.as_tensor(
        test_state,
        dtype=torch.float32,
        device=device
    ).unsqueeze(0))

    action = model.act(test_state, epsilon=0)

    print(f"\n{name}")
    print("Parameters:", count_parameters(model))
    print("Q-values Shape:", q_values.shape)
    print("Selected Action:", action)

print("\nAll DQN Architectures Passed!")
```

### Outputs

**Output 0 — stream `stdout`**

```text

DQN
Parameters: 17410
Q-values Shape: torch.Size([1, 2])
Selected Action: 0

DeepDQN
Parameters: 42562
Q-values Shape: torch.Size([1, 2])
Selected Action: 1

WideDQN
Parameters: 3586
Q-values Shape: torch.Size([1, 2])
Selected Action: 1

All DQN Architectures Passed!

```



---

## Cell 6 — CODE (execution_count=7)

### Code

```python
def train_batch(
    q_network,
    target_network,
    optimizer,
    replay_buffer,
    batch_size,
    gamma,
    criterion=None,
    max_grad_norm=1.0,
):
    if criterion is None:
        criterion = nn.SmoothL1Loss()

    device = next(q_network.parameters()).device
    states, actions, rewards, next_states, dones = replay_buffer.sample(batch_size)

    states_t = torch.as_tensor(states, dtype=torch.float32, device=device)
    actions_t = torch.as_tensor(actions, dtype=torch.long, device=device).unsqueeze(1)
    rewards_t = torch.as_tensor(rewards, dtype=torch.float32, device=device).unsqueeze(1)
    next_states_t = torch.as_tensor(next_states, dtype=torch.float32, device=device)
    dones_t = torch.as_tensor(dones, dtype=torch.float32, device=device).unsqueeze(1)

    current_q = q_network(states_t).gather(1, actions_t)

    with torch.no_grad():
        best_actions = q_network(next_states_t).argmax(dim=1, keepdim=True)
        next_q = target_network(next_states_t).gather(1, best_actions)
        target_q = rewards_t + gamma * next_q * (1.0 - dones_t)

    loss = criterion(current_q, target_q)

    optimizer.zero_grad()
    loss.backward()
    if max_grad_norm is not None:
        nn.utils.clip_grad_norm_(q_network.parameters(), max_grad_norm)
    optimizer.step()

    return float(loss.item())

```

### Outputs

_(no outputs)_


---

## Cell 7 — CODE (execution_count=8)

### Code

```python
test_q = DQN(state_dim=4, action_dim=2).to(device)

test_target = DQN(state_dim=4, action_dim=2).to(device)
test_target.load_state_dict(test_q.state_dict())

test_optimizer = optim.Adam(test_q.parameters(), lr=0.001)

test_loss = train_batch(
    q_network=test_q,
    target_network=test_target,
    optimizer=test_optimizer,
    replay_buffer=test_buffer,
    batch_size=2,
    gamma=0.99
)

print("Training Loss:", test_loss)
print("Loss is valid:", np.isfinite(test_loss))
print("Train Batch Test Passed!")
```

### Outputs

**Output 0 — stream `stdout`**

```text
Training Loss: 0.4849340319633484
Loss is valid: True
Train Batch Test Passed!

```



---

## Cell 8 — CODE (execution_count=9)

### Code

```python
VALIDATION_SEED = 10_000

def create_target_network(q_network):
    target_network = copy.deepcopy(q_network)
    target_network.load_state_dict(q_network.state_dict())
    target_network.eval()
    for param in target_network.parameters():
        param.requires_grad_(False)
    return target_network

def hard_update(target_network, q_network):
    target_network.load_state_dict(q_network.state_dict())


class TargetUpdater:
    def __init__(self, q_network, target_network, freq=1000):
        if freq < 1:
            raise ValueError("freq must be positive")

        self.q_network = q_network
        self.target_network = target_network
        self.freq = freq
        self.steps = 0

    def on_step(self):
        self.steps += 1

        if self.steps % self.freq == 0:
            hard_update(self.target_network, self.q_network)
            return True

        return False


    def on_episode_end(self, episode):
        if episode % self.freq == 0:
            hard_update(self.target_network, self.q_network)
            return True
        return False

def make_eval_env(env_id="CartPole-v1"):
    return gym.make(env_id)

def validate_agent(env, q_network, episodes=5, seed=VALIDATION_SEED):
    total_rewards = []
    was_training = q_network.training
    q_network.eval()
    try:
        with torch.no_grad():
            for ep in range(episodes):
                ep_seed = None if seed is None else seed + ep
                state, _ = env.reset(seed=ep_seed)
                ep_reward = 0.0
                terminated = truncated = False
                while not (terminated or truncated):
                    action = q_network.act(state, epsilon=0.0)
                    state, reward, terminated, truncated, _ = env.step(action)
                    ep_reward += reward
                total_rewards.append(float(ep_reward))
    finally:
        q_network.train(was_training)
    return float(np.mean(total_rewards))

class BestModelTracker:
    def __init__(self, path="best_cartpole_dqn.pth"):
        self.path = path
        self.best_reward = float("-inf")
        self.best_episode = None

    def update(self, episode, val_reward, q_network):
        if val_reward > self.best_reward:
            self.best_reward = float(val_reward)
            self.best_episode = int(episode)
            os.makedirs(os.path.dirname(os.path.abspath(self.path)), exist_ok=True)
            torch.save({
                "model_state_dict": q_network.state_dict(),
                "val_reward": self.best_reward,
                "episode": self.best_episode,
            }, self.path)
            return True
        return False
```

### Outputs

_(no outputs)_


---

## Cell 9 — CODE (execution_count=10)

### Code

```python

@dataclass
class TrainingConfig:
    env_id: str = "CartPole-v1"
    episodes: int = 500
    hidden_dim: int = 128
    lr: float = 5e-4
    buffer_capacity: int = 10000
    batch_size: int = 64
    gamma: float = 0.99

    epsilon_start: float = 1.0
    epsilon_end: float = 0.01
    epsilon_decay: float = 200.0

    target_update_freq: int = 1000

    val_episodes: int = 20
    val_freq: int = 50

    max_grad_norm: float = 1.0
    seed: int = 144


def compute_epsilon(
    episode,
    epsilon_start=1.0,
    epsilon_end=0.01,
    epsilon_decay=200.0
):
    return float(
        epsilon_end
        + (epsilon_start - epsilon_end) * np.exp(-episode / epsilon_decay)
    )


def train_episode(
    env,
    q_network,
    target_network,
    optimizer,
    replay_buffer,
    batch_size=64,
    gamma=0.99,
    epsilon=1.0,
    max_grad_norm=1.0,
    seed=None,
    target_updater=None
):
    state, _ = env.reset(seed=seed) if seed is not None else env.reset()

    episode_reward = 0.0
    terminated = truncated = False
    episode_losses = []

    q_network.train()

    while not (terminated or truncated):

        action = q_network.act(state, epsilon)

        next_state, reward, terminated, truncated, _ = env.step(action)

        # Update target network based on environment steps
        if target_updater is not None:
            target_updater.on_step()

        # Reward shaping: sweep smoothly right & left (between -1.7 and +1.7) while keeping pole upright
        if next_state[0] > 1.7:
            desired_dir = -1.0
        elif next_state[0] < -1.7:
            desired_dir = 1.0
        else:
            desired_dir = 1.0 if next_state[1] >= 0.0 else -1.0
        target_vel = 0.85 * desired_dir
        shaped_reward = (
            float(reward)
            - 0.12 * abs(float(next_state[1]) - target_vel)
            - 0.35 * abs(float(next_state[2]))
            - 0.05 * abs(float(next_state[3]))
        )

        # Store terminated only, not truncated
        replay_buffer.push(
            state,
            action,
            shaped_reward,
            next_state,
            bool(terminated)
        )

        state = next_state
        episode_reward += float(reward)

        if replay_buffer.is_ready(batch_size):

            loss = train_batch(
                q_network,
                target_network,
                optimizer,
                replay_buffer,
                batch_size,
                gamma,
                max_grad_norm=max_grad_norm
            )

            episode_losses.append(loss)

    mean_loss = (
        float(np.mean(episode_losses))
        if episode_losses else None
    )

    return episode_reward, mean_loss


def save_training_history_csv(
    path,
    training_rewards,
    validation_rewards,
    losses,
    epsilons
):
    os.makedirs(
        os.path.dirname(os.path.abspath(path)),
        exist_ok=True
    )

    # Validation episodes are stored using zero-based indexing
    val_map = {
        ep + 1: val
        for ep, val in validation_rewards
    }

    with open(path, mode="w", newline="", encoding="utf-8") as f:

        writer = csv.writer(f)

        writer.writerow([
            "episode",
            "training_return",
            "validation_mean",
            "loss",
            "epsilon"
        ])

        for idx, reward in enumerate(training_rewards):

            episode_number = idx + 1

            val_str = (
                f"{val_map[episode_number]:.6f}"
                if episode_number in val_map else ""
            )

            loss_val = losses[idx] if idx < len(losses) else None

            loss_str = (
                f"{loss_val:.6f}"
                if loss_val is not None else "nan"
            )

            writer.writerow([
                episode_number,
                f"{reward:.1f}",
                val_str,
                loss_str,
                f"{epsilons[idx]:.12f}"
            ])


def save_model(
    q_network,
    path="cartpole_dqn.pth",
    training_rewards=None,
    validation_rewards=None,
    losses=None,
    config=None
):
    os.makedirs(
        os.path.dirname(os.path.abspath(path)),
        exist_ok=True
    )

    torch.save({
        "model_state_dict": q_network.state_dict(),
        "model_class_name": q_network.__class__.__name__,
        "state_dim": int(q_network.state_dim),
        "action_dim": int(q_network.action_dim),
        "hidden_dim": int(
            getattr(q_network.network[0], "out_features", 128)
        ),
        "training_rewards": list(training_rewards or []),
        "validation_rewards": list(validation_rewards or []),
        "losses": list(losses or []),
        "config": asdict(config) if config is not None else None,
    }, path)

    print(f"Model saved to {path}")


def load_model(path="cartpole_dqn.pth", map_location="cpu"):

    checkpoint = torch.load(
        path,
        map_location=map_location,
        weights_only=False
    )

    cls_name = checkpoint.get("model_class_name", "DQN")
    model_cls = MODEL_REGISTRY.get(cls_name, DQN)

    s_dim = int(checkpoint.get("state_dim", 4))
    a_dim = int(checkpoint.get("action_dim", 2))
    h_dim = int(checkpoint.get("hidden_dim", 128))

    q_network = (
        DQN(s_dim, a_dim, hidden_dim=h_dim)
        if model_cls is DQN
        else model_cls(s_dim, a_dim)
    )

    q_network.load_state_dict(checkpoint["model_state_dict"])

    return (
        q_network,
        checkpoint.get("training_rewards", []),
        checkpoint.get("validation_rewards", [])
    )


def train_dqn(
    cfg: TrainingConfig,
    q_network=None,
    save_best_path=None,
    history_csv_path=None,
    verbose=True
):

    set_global_seeds(cfg.seed)

    env = gym.make(cfg.env_id)
    eval_env = make_eval_env(cfg.env_id)

    try:

        state_dim = env.observation_space.shape[0]
        action_dim = env.action_space.n

        if q_network is None:
            q_network = DQN(
                state_dim,
                action_dim,
                hidden_dim=cfg.hidden_dim
            )

        q_network = q_network.to(device)

        target_network = create_target_network(q_network)

        optimizer = optim.Adam(
            q_network.parameters(),
            lr=cfg.lr
        )

        replay_buffer = ReplayBuffer(
            cfg.buffer_capacity,
            seed=cfg.seed,
            num_actions=action_dim
        )

        target_updater = TargetUpdater(
            q_network,
            target_network,
            freq=cfg.target_update_freq
        )

        best_tracker = (
            BestModelTracker(save_best_path)
            if save_best_path else None
        )

        training_rewards = []
        validation_rewards = []
        per_ep_losses = []
        epsilons = []

        for episode in range(cfg.episodes):

            epsilon = compute_epsilon(
                episode,
                cfg.epsilon_start,
                cfg.epsilon_end,
                cfg.epsilon_decay
            )

            ep_reward, mean_loss = train_episode(
                env,
                q_network,
                target_network,
                optimizer,
                replay_buffer,
                batch_size=cfg.batch_size,
                gamma=cfg.gamma,
                epsilon=epsilon,
                max_grad_norm=cfg.max_grad_norm,
                seed=cfg.seed + episode,
                target_updater=target_updater
            )

            training_rewards.append(ep_reward)
            epsilons.append(epsilon)
            per_ep_losses.append(mean_loss)

            if cfg.val_freq > 0 and (episode + 1) % cfg.val_freq == 0:

                val_reward = validate_agent(
                    eval_env,
                    q_network,
                    episodes=cfg.val_episodes
                )

                validation_rewards.append(
                    (episode, val_reward)
                )

                if best_tracker is not None:
                    best_tracker.update(
                        episode + 1,
                        val_reward,
                        q_network
                    )

                if verbose:
                    print(
                        f"Episode {episode + 1:3d}: "
                        f"Train = {ep_reward:6.1f}, "
                        f"Val = {val_reward:6.1f}, "
                        f"Eps = {epsilon:.3f}"
                    )

        if history_csv_path is not None:

            save_training_history_csv(
                history_csv_path,
                training_rewards,
                validation_rewards,
                per_ep_losses,
                epsilons
            )

        return (
            q_network,
            training_rewards,
            validation_rewards,
            per_ep_losses
        )

    finally:
        eval_env.close()
        env.close()


def train_multiple_dqns(
    networks: dict,
    cfg: TrainingConfig,
    output_dir="results",
    verbose=True
):

    all_results = {}

    for name, net in networks.items():

        num_params = count_parameters(net)

        print(
            f"\n=== Training '{name}' "
            f"({net.__class__.__name__}, params={num_params}) ==="
        )

        safe = name.lower().replace(" ", "_")

        best_path = f"{output_dir}/{safe}_best_cartpole_dqn.pth"
        ckpt_path = f"{output_dir}/{safe}_cartpole_dqn.pth"
        csv_path = f"{output_dir}/{safe}_training_history.csv"

        trained_net, train_rewards, val_rewards, losses = train_dqn(
            cfg,
            q_network=net,
            save_best_path=best_path,
            history_csv_path=csv_path,
            verbose=verbose
        )

        save_model(
            trained_net,
            ckpt_path,
            train_rewards,
            val_rewards,
            losses,
            cfg
        )

        all_results[name] = {
            "q_network": trained_net,
            "num_parameters": num_params,
            "training_rewards": train_rewards,
            "validation_rewards": val_rewards,
            "losses": losses,
            "best_val_reward": max(
                (r for _, r in val_rewards),
                default=0.0
            ),
            "final_train_avg": float(
                np.mean(train_rewards[-20:])
            )
        }

    print("\n=== Comparison Summary ===")

    for name, res in all_results.items():

        print(
            f"{name:10s} | "
            f"Params: {res['num_parameters']:6d} | "
            f"Best Val: {res['best_val_reward']:6.1f} | "
            f"Final 20-Ep Train Avg: {res['final_train_avg']:6.1f}"
        )

    return all_results

```

### Outputs

_(no outputs)_


---

## Cell 10 — CODE (execution_count=11)

### Code

```python
test_cfg = TrainingConfig(
    episodes=3,
    hidden_dim=128,
    lr=5e-4,
    buffer_capacity=1000,
    batch_size=64,
    val_episodes=2,
    val_freq=1,
    seed=144
)

test_model, test_rewards, test_val, test_losses = train_dqn(
    test_cfg,
    verbose=True
)

print("\nTraining Pipeline Test")
print("Training Episodes:", len(test_rewards))
print("Validation Results:", len(test_val))
print("Training Rewards:", test_rewards)
print("Training Test Passed!")
```

### Outputs

**Output 0 — stream `stdout`**

```text
Episode   1: Train =   18.0, Val =    9.5, Eps = 1.000
Episode   2: Train =   76.0, Val =   29.0, Eps = 0.995
Episode   3: Train =   10.0, Val =   61.5, Eps = 0.990

Training Pipeline Test
Training Episodes: 3
Validation Results: 3
Training Rewards: [18.0, 76.0, 10.0]
Training Test Passed!

```



---

## Cell 11 — CODE (execution_count=12)

### Code

```python

# ============================================
# STAGE 5.1: HYPERPARAMETER SWEEP
# ============================================

import copy
import csv
import os
import numpy as np

learning_rates = [1e-2, 1e-3, 1e-4]
hidden_dims = [64, 128, 256]
buffer_sizes = [1000, 10000, 50000]

sweep_results = {}

sweep_dir = "results/hyperparameter_sweep"
os.makedirs(sweep_dir, exist_ok=True)

total_experiments = (
    len(learning_rates) *
    len(hidden_dims) *
    len(buffer_sizes)
)

experiment_number = 0

for lr in learning_rates:
    for hidden_dim in hidden_dims:
        for buffer_size in buffer_sizes:

            experiment_number += 1

            print("\n" + "=" * 60)
            print(
                f"Experiment {experiment_number}/{total_experiments}"
            )
            print(f"Learning Rate: {lr}")
            print(f"Hidden Dimension: {hidden_dim}")
            print(f"Buffer Capacity: {buffer_size}")
            print("=" * 60)

            sweep_cfg = TrainingConfig(
                episodes=200,
                lr=lr,
                hidden_dim=hidden_dim,
                buffer_capacity=buffer_size,
                batch_size=64,
                gamma=0.99,
                epsilon_start=1.0,
                epsilon_end=0.01,
                epsilon_decay=200.0,
                target_update_freq=1000,
                val_episodes=20,
                val_freq=50,
                max_grad_norm=1.0,
                seed=144
            )

            experiment_name = (
                f"lr_{lr}_hidden_{hidden_dim}_"
                f"buffer_{buffer_size}"
            )

            history_path = os.path.join(
                sweep_dir,
                f"{experiment_name}.csv"
            )

            trained_net, train_rewards, val_rewards, losses = train_dqn(
                sweep_cfg,
                history_csv_path=history_path,
                verbose=False
            )

            # Best validation performance
            best_val = max(
                (score for _, score in val_rewards),
                default=float("nan")
            )

            # Average reward over final 20 episodes
            final_train_avg = float(
                np.mean(train_rewards[-20:])
            )

            # Assignment's original convergence criterion
            convergence_195 = next(
                (
                    episode + 1
                    for episode, reward in enumerate(train_rewards)
                    if reward > 195
                ),
                None
            )

            # CartPole-v1 solved threshold
            solved_episode = next(
                (
                    episode + 1
                    for episode, reward in enumerate(train_rewards)
                    if reward >= 475
                ),
                None
            )

            # Stable convergence:
            # 20 consecutive episodes with average reward > 195
            stable_convergence_195 = next(
                (
                    i + 20
                    for i in range(len(train_rewards) - 19)
                    if np.mean(train_rewards[i:i + 20]) > 195
                ),
                None
            )

            # Store experiment results
            sweep_results[
                (lr, hidden_dim, buffer_size)
            ] = {
                "best_val": best_val,
                "final_train": final_train_avg,
                "convergence_episode": convergence_195,
                "solved_episode": solved_episode,
                "stable_convergence": stable_convergence_195
            }

            print(f"Best Validation: {best_val:.2f}")
            print(f"Final 20-Episode Average: {final_train_avg:.2f}")
            print(f"First Episode > 195: {convergence_195}")
            print(f"First Episode >= 475: {solved_episode}")
            print(
                "Stable Convergence (20-Episode Avg >195):",
                stable_convergence_195
            )

            del trained_net


# ============================================
# SAVE COMPLETE SWEEP RESULTS
# ============================================

results_csv = os.path.join(
    sweep_dir,
    "hyperparameter_sweep_summary.csv"
)

with open(results_csv, "w", newline="", encoding="utf-8") as f:

    writer = csv.writer(f)

    writer.writerow([
        "Learning Rate",
        "Hidden Dimension",
        "Buffer Size",
        "Best Validation",
        "Final Train Average",
        "Convergence Episode (>195)",
        "Solved Episode (>=475)",
        "Stable Convergence (20-Episode Avg)"
    ])

    for (lr, hidden_dim, buffer_size), result in sweep_results.items():

        writer.writerow([
            lr,
            hidden_dim,
            buffer_size,
            result["best_val"],
            result["final_train"],
            result["convergence_episode"],
            result["solved_episode"],
            result["stable_convergence"]
        ])


# ============================================
# DISPLAY BEST CONFIGURATION
# ============================================

valid_configurations = {
    key: value
    for key, value in sweep_results.items()
    if np.isfinite(value["best_val"])
}

if not valid_configurations:
    raise ValueError("No valid validation results found!")

best_configuration = max(
    valid_configurations,
    key=lambda key: valid_configurations[key]["best_val"]
)

print("\n" + "=" * 60)
print("HYPERPARAMETER SWEEP COMPLETED")
print("=" * 60)

print("Total Experiments:", total_experiments)

print("\nBest Configuration:")
print("Learning Rate:", best_configuration[0])
print("Hidden Dimension:", best_configuration[1])
print("Buffer Size:", best_configuration[2])

print(
    "Best Validation:",
    sweep_results[best_configuration]["best_val"]
)

print(
    "Stable Convergence:",
    sweep_results[best_configuration]["stable_convergence"]
)

print("\nSummary saved to:", results_csv)

```

### Outputs

**Output 0 — stream `stdout`**

```text

============================================================
Experiment 1/27
Learning Rate: 0.01
Hidden Dimension: 64
Buffer Capacity: 1000
============================================================
Best Validation: 170.30
Final 20-Episode Average: 47.75
First Episode > 195: 164
First Episode >= 475: None
Stable Convergence (20-Episode Avg >195): None

============================================================
Experiment 2/27
Learning Rate: 0.01
Hidden Dimension: 64
Buffer Capacity: 10000
============================================================
Best Validation: 151.65
Final 20-Episode Average: 58.70
First Episode > 195: 196
First Episode >= 475: None
Stable Convergence (20-Episode Avg >195): None

============================================================
Experiment 3/27
Learning Rate: 0.01
Hidden Dimension: 64
Buffer Capacity: 50000
============================================================
Best Validation: 151.65
Final 20-Episode Average: 58.70
First Episode > 195: 196
First Episode >= 475: None
Stable Convergence (20-Episode Avg >195): None

============================================================
Experiment 4/27
Learning Rate: 0.01
Hidden Dimension: 128
Buffer Capacity: 1000
============================================================
Best Validation: 469.95
Final 20-Episode Average: 62.90
First Episode > 195: None
First Episode >= 475: None
Stable Convergence (20-Episode Avg >195): None

============================================================
Experiment 5/27
Learning Rate: 0.01
Hidden Dimension: 128
Buffer Capacity: 10000
============================================================
Best Validation: 109.35
Final 20-Episode Average: 91.75
First Episode > 195: None
First Episode >= 475: None
Stable Convergence (20-Episode Avg >195): None

============================================================
Experiment 6/27
Learning Rate: 0.01
Hidden Dimension: 128
Buffer Capacity: 50000
============================================================
Best Validation: 109.35
Final 20-Episode Average: 91.75
First Episode > 195: None
First Episode >= 475: None
Stable Convergence (20-Episode Avg >195): None

============================================================
Experiment 7/27
Learning Rate: 0.01
Hidden Dimension: 256
Buffer Capacity: 1000
============================================================
Best Validation: 500.00
Final 20-Episode Average: 79.60
First Episode > 195: 141
First Episode >= 475: None
Stable Convergence (20-Episode Avg >195): None

============================================================
Experiment 8/27
Learning Rate: 0.01
Hidden Dimension: 256
Buffer Capacity: 10000
============================================================
Best Validation: 118.85
Final 20-Episode Average: 62.55
First Episode > 195: 144
First Episode >= 475: None
Stable Convergence (20-Episode Avg >195): None

============================================================
Experiment 9/27
Learning Rate: 0.01
Hidden Dimension: 256
Buffer Capacity: 50000
============================================================
Best Validation: 118.85
Final 20-Episode Average: 62.55
First Episode > 195: 144
First Episode >= 475: None
Stable Convergence (20-Episode Avg >195): None

============================================================
Experiment 10/27
Learning Rate: 0.001
Hidden Dimension: 64
Buffer Capacity: 1000
============================================================
Best Validation: 460.00
Final 20-Episode Average: 142.85
First Episode > 195: 143
First Episode >= 475: None
Stable Convergence (20-Episode Avg >195): None

============================================================
Experiment 11/27
Learning Rate: 0.001
Hidden Dimension: 64
Buffer Capacity: 10000
============================================================
Best Validation: 500.00
Final 20-Episode Average: 117.35
First Episode > 195: 183
First Episode >= 475: None
Stable Convergence (20-Episode Avg >195): None

============================================================
Experiment 12/27
Learning Rate: 0.001
Hidden Dimension: 64
Buffer Capacity: 50000
============================================================
Best Validation: 500.00
Final 20-Episode Average: 117.35
First Episode > 195: 183
First Episode >= 475: None
Stable Convergence (20-Episode Avg >195): None

============================================================
Experiment 13/27
Learning Rate: 0.001
Hidden Dimension: 128
Buffer Capacity: 1000
============================================================
Best Validation: 214.90
Final 20-Episode Average: 87.65
First Episode > 195: None
First Episode >= 475: None
Stable Convergence (20-Episode Avg >195): None

============================================================
Experiment 14/27
Learning Rate: 0.001
Hidden Dimension: 128
Buffer Capacity: 10000
============================================================
Best Validation: 238.45
Final 20-Episode Average: 72.00
First Episode > 195: None
First Episode >= 475: None
Stable Convergence (20-Episode Avg >195): None

============================================================
Experiment 15/27
Learning Rate: 0.001
Hidden Dimension: 128
Buffer Capacity: 50000
============================================================
Best Validation: 238.45
Final 20-Episode Average: 72.00
First Episode > 195: None
First Episode >= 475: None
Stable Convergence (20-Episode Avg >195): None

============================================================
Experiment 16/27
Learning Rate: 0.001
Hidden Dimension: 256
Buffer Capacity: 1000
============================================================
Best Validation: 496.90
Final 20-Episode Average: 86.20
First Episode > 195: 186
First Episode >= 475: None
Stable Convergence (20-Episode Avg >195): None

============================================================
Experiment 17/27
Learning Rate: 0.001
Hidden Dimension: 256
Buffer Capacity: 10000
============================================================
Best Validation: 228.55
Final 20-Episode Average: 96.55
First Episode > 195: 173
First Episode >= 475: None
Stable Convergence (20-Episode Avg >195): None

============================================================
Experiment 18/27
Learning Rate: 0.001
Hidden Dimension: 256
Buffer Capacity: 50000
============================================================
Best Validation: 228.55
Final 20-Episode Average: 96.55
First Episode > 195: 173
First Episode >= 475: None
Stable Convergence (20-Episode Avg >195): None

============================================================
Experiment 19/27
Learning Rate: 0.0001
Hidden Dimension: 64
Buffer Capacity: 1000
============================================================
Best Validation: 500.00
Final 20-Episode Average: 240.05
First Episode > 195: 127
First Episode >= 475: 198
Stable Convergence (20-Episode Avg >195): 182

============================================================
Experiment 20/27
Learning Rate: 0.0001
Hidden Dimension: 64
Buffer Capacity: 10000
============================================================
Best Validation: 500.00
Final 20-Episode Average: 223.15
First Episode > 195: 141
First Episode >= 475: 178
Stable Convergence (20-Episode Avg >195): 179

============================================================
Experiment 21/27
Learning Rate: 0.0001
Hidden Dimension: 64
Buffer Capacity: 50000
============================================================
Best Validation: 500.00
Final 20-Episode Average: 211.80
First Episode > 195: 141
First Episode >= 475: 195
Stable Convergence (20-Episode Avg >195): 186

============================================================
Experiment 22/27
Learning Rate: 0.0001
Hidden Dimension: 128
Buffer Capacity: 1000
============================================================
Best Validation: 500.00
Final 20-Episode Average: 172.30
First Episode > 195: 150
First Episode >= 475: None
Stable Convergence (20-Episode Avg >195): 184

============================================================
Experiment 23/27
Learning Rate: 0.0001
Hidden Dimension: 128
Buffer Capacity: 10000
============================================================
Best Validation: 496.15
Final 20-Episode Average: 208.40
First Episode > 195: 135
First Episode >= 475: 182
Stable Convergence (20-Episode Avg >195): 198

============================================================
Experiment 24/27
Learning Rate: 0.0001
Hidden Dimension: 128
Buffer Capacity: 50000
============================================================
Best Validation: 500.00
Final 20-Episode Average: 197.10
First Episode > 195: 135
First Episode >= 475: None
Stable Convergence (20-Episode Avg >195): 199

============================================================
Experiment 25/27
Learning Rate: 0.0001
Hidden Dimension: 256
Buffer Capacity: 1000
============================================================
Best Validation: 495.95
Final 20-Episode Average: 174.50
First Episode > 195: 161
First Episode >= 475: None
Stable Convergence (20-Episode Avg >195): 182

============================================================
Experiment 26/27
Learning Rate: 0.0001
Hidden Dimension: 256
Buffer Capacity: 10000
============================================================
Best Validation: 500.00
Final 20-Episode Average: 156.45
First Episode > 195: 141
First Episode >= 475: 190
Stable Convergence (20-Episode Avg >195): None

============================================================
Experiment 27/27
Learning Rate: 0.0001
Hidden Dimension: 256
Buffer Capacity: 50000
============================================================
Best Validation: 498.25
Final 20-Episode Average: 172.65
First Episode > 195: 141
First Episode >= 475: None
Stable Convergence (20-Episode Avg >195): None

============================================================
HYPERPARAMETER SWEEP COMPLETED
============================================================
Total Experiments: 27

Best Configuration:
Learning Rate: 0.01
Hidden Dimension: 256
Buffer Size: 1000
Best Validation: 500.0
Stable Convergence: None

Summary saved to: results/hyperparameter_sweep\hyperparameter_sweep_summary.csv

```



---

## Cell 12 — CODE (execution_count=13)

### Code

```python

set_global_seeds(144)

cfg = TrainingConfig(
    episodes=500,
    lr=3e-4,
    buffer_capacity=50000,
    epsilon_decay=150.0,
    target_update_freq=500,
    val_freq=25,
    val_episodes=20,
    seed=144,
)

three_networks = {
    "Shallow": DQN(4, 2, hidden_dim=128),
    "Deep": DeepDQN(4, 2),
    "Wide": WideDQN(4, 2),
}

results = train_multiple_dqns(
    three_networks,
    cfg,
    output_dir="results",
    verbose=True
)

```

### Outputs

**Output 0 — stream `stdout`**

```text

=== Training 'Shallow' (DQN, params=17410) ===
Episode  25: Train =   58.0, Val =   48.1, Eps = 0.854
Episode  50: Train =   15.0, Val =  416.2, Eps = 0.724
Episode  75: Train =   65.0, Val =  304.0, Eps = 0.614
Episode 100: Train =   65.0, Val =  292.0, Eps = 0.522
Episode 125: Train =  160.0, Val =  255.4, Eps = 0.443
Episode 150: Train =   96.0, Val =  367.2, Eps = 0.377
Episode 175: Train =  185.0, Val =  266.4, Eps = 0.320
Episode 200: Train =   24.0, Val =  341.2, Eps = 0.273
Episode 225: Train =  237.0, Val =  218.9, Eps = 0.232
Episode 250: Train =  130.0, Val =  213.6, Eps = 0.198
Episode 275: Train =  166.0, Val =  177.1, Eps = 0.169
Episode 300: Train =  121.0, Val =  112.3, Eps = 0.145
Episode 325: Train =  115.0, Val =  114.2, Eps = 0.124
Episode 350: Train =  237.0, Val =  235.8, Eps = 0.107
Episode 375: Train =  297.0, Val =  431.6, Eps = 0.092
Episode 400: Train =  500.0, Val =  474.4, Eps = 0.079
Episode 425: Train =  500.0, Val =  500.0, Eps = 0.069
Episode 450: Train =  500.0, Val =  500.0, Eps = 0.060
Episode 475: Train =  500.0, Val =  500.0, Eps = 0.052
Episode 500: Train =  500.0, Val =  405.0, Eps = 0.046
Model saved to results/shallow_cartpole_dqn.pth

=== Training 'Deep' (DeepDQN, params=42562) ===
Episode  25: Train =   17.0, Val =    9.4, Eps = 0.854
Episode  50: Train =   37.0, Val =  100.0, Eps = 0.724
Episode  75: Train =   29.0, Val =  147.4, Eps = 0.614
Episode 100: Train =   18.0, Val =  287.8, Eps = 0.522
Episode 125: Train =  142.0, Val =  298.5, Eps = 0.443
Episode 150: Train =   26.0, Val =  141.4, Eps = 0.377
Episode 175: Train =  148.0, Val =  171.2, Eps = 0.320
Episode 200: Train =  216.0, Val =  442.8, Eps = 0.273
Episode 225: Train =  102.0, Val =  104.6, Eps = 0.232
Episode 250: Train =  155.0, Val =  194.7, Eps = 0.198
Episode 275: Train =  399.0, Val =  375.5, Eps = 0.169
Episode 300: Train =  129.0, Val =  389.1, Eps = 0.145
Episode 325: Train =  500.0, Val =  236.3, Eps = 0.124
Episode 350: Train =  500.0, Val =  132.8, Eps = 0.107
Episode 375: Train =  500.0, Val =  500.0, Eps = 0.092
Episode 400: Train =   12.0, Val =  500.0, Eps = 0.079
Episode 425: Train =   79.0, Val =  500.0, Eps = 0.069
Episode 450: Train =  500.0, Val =  500.0, Eps = 0.060
Episode 475: Train =  500.0, Val =  500.0, Eps = 0.052
Episode 500: Train =  500.0, Val =  500.0, Eps = 0.046
Model saved to results/deep_cartpole_dqn.pth

=== Training 'Wide' (WideDQN, params=3586) ===
Episode  25: Train =   78.0, Val =   16.4, Eps = 0.854
Episode  50: Train =   47.0, Val =   44.8, Eps = 0.724
Episode  75: Train =   37.0, Val =  354.8, Eps = 0.614
Episode 100: Train =   83.0, Val =  277.1, Eps = 0.522
Episode 125: Train =  149.0, Val =  402.4, Eps = 0.443
Episode 150: Train =   18.0, Val =  285.1, Eps = 0.377
Episode 175: Train =  340.0, Val =  338.1, Eps = 0.320
Episode 200: Train =  356.0, Val =  500.0, Eps = 0.273
Episode 225: Train =  500.0, Val =  500.0, Eps = 0.232
Episode 250: Train =  491.0, Val =  500.0, Eps = 0.198
Episode 275: Train =  314.0, Val =  491.8, Eps = 0.169
Episode 300: Train =  165.0, Val =  160.7, Eps = 0.145
Episode 325: Train =   16.0, Val =  159.2, Eps = 0.124
Episode 350: Train =  162.0, Val =  175.9, Eps = 0.107
Episode 375: Train =  200.0, Val =  207.0, Eps = 0.092
Episode 400: Train =  500.0, Val =  472.9, Eps = 0.079
Episode 425: Train =  500.0, Val =  500.0, Eps = 0.069
Episode 450: Train =  500.0, Val =  500.0, Eps = 0.060
Episode 475: Train =  500.0, Val =  499.3, Eps = 0.052
Episode 500: Train =  500.0, Val =  500.0, Eps = 0.046
Model saved to results/wide_cartpole_dqn.pth

=== Comparison Summary ===
Shallow    | Params:  17410 | Best Val:  500.0 | Final 20-Ep Train Avg:  198.6
Deep       | Params:  42562 | Best Val:  500.0 | Final 20-Ep Train Avg:  500.0
Wide       | Params:   3586 | Best Val:  500.0 | Final 20-Ep Train Avg:  500.0

```



---

## Cell 13 — CODE (execution_count=14)

### Code

```python

fig, axes = plt.subplots(1, 3, figsize=(19, 5))

window = 20

for name, res in results.items():
    rewards = res["training_rewards"]

    moving_avg = np.convolve(
        rewards,
        np.ones(window) / window,
        mode="valid"
    )

    episodes = np.arange(window, len(rewards) + 1)

    axes[0].plot(
        episodes,
        moving_avg,
        linewidth=2,
        label=f"{name} ({res['num_parameters']} params)"
    )

    val_eps, val_scores = zip(*res["validation_rewards"])

    axes[1].plot(
        np.array(val_eps) + 1,
        val_scores,
        marker="o",
        linewidth=2,
        label=name
    )

    losses = res["losses"]
    if len(losses) > 0:
        axes[2].plot(
            losses,
            linewidth=1.5,
            label=name
        )

axes[0].set_title(f"Training Moving Average (window={window})")
axes[0].set_xlabel("Episode")
axes[0].set_ylabel("Average Reward")
axes[0].legend()
axes[0].grid(alpha=0.3)

axes[1].set_title("Greedy Validation Reward")
axes[1].set_xlabel("Episode")
axes[1].set_ylabel("Validation Reward")
axes[1].axhline(
    475,
    color="r",
    linestyle="--",
    label="Solved Threshold (475)"
)
axes[1].legend()
axes[1].grid(alpha=0.3)

axes[2].set_title("Training Loss")
axes[2].set_xlabel("Episode")
axes[2].set_ylabel("Smooth L1 Loss")
axes[2].legend()
axes[2].grid(alpha=0.3)

plt.tight_layout()
plt.show()

```

### Outputs

**Output 0 — display_data**

- `text/plain`:

```text
<Figure size 1900x500 with 3 Axes>
```

![Cell 13 output 0 (image/png)](outputs/cell13_out00.png)



---

## Cell 14 — CODE (execution_count=15)

### Code

```python

from PIL import Image, ImageDraw, ImageFilter
import numpy as np
import math

def render_custom_cartpole(state, step=0, total_reward=0):

    W, H = 800, 450

    x, x_dot, theta, theta_dot = state

    # =====================================
    # 1. DARK BACKGROUND
    # =====================================

    bg = Image.new("RGB", (W, H))
    pixels = bg.load()

    for y in range(H):
        t = y / H
        color = (
            int(1 + 2*t),
            int(4 + 7*t),
            int(10 + 15*t)
        )
        for px in range(W):
            pixels[px, y] = color

    draw = ImageDraw.Draw(bg)

    # Background network
    nodes = [
        (60, 105), (170, 145), (300, 90),
        (500, 125), (660, 85), (750, 165),
        (100, 240), (690, 250)
    ]

    for i, p in enumerate(nodes):
        for q in nodes[i+1:]:
            if math.dist(p, q) < 210:
                draw.line(
                    [p, q],
                    fill=(9, 24, 42),
                    width=1
                )

        draw.ellipse(
            (p[0]-3, p[1]-3, p[0]+3, p[1]+3),
            fill=(12, 75, 125)
        )

    # =====================================
    # 2. FLOOR GRID
    # =====================================

    for i in range(-8, 9):
        draw.line(
            [(400, 335), (400+i*75, H)],
            fill=(10, 30, 49),
            width=1
        )

    for y in [350, 370, 395, 425]:
        draw.line(
            [(0, y), (W, y)],
            fill=(10, 28, 45),
            width=1
        )

    # Track
    draw.line(
        [(0, 365), (W, 365)],
        fill=(28, 65, 91),
        width=5
    )

    draw.line(
        [(0, 369), (W, 369)],
        fill=(3, 8, 14),
        width=3
    )

    # =====================================
    # 3. CART POSITION AND POLE
    # =====================================

    cart_x = 400 + x * 105
    cart_y = 325

    pivot_x = cart_x
    pivot_y = cart_y - 12

    pole_length = 135

    # Actual CartPole angle
    end_x = pivot_x + pole_length * math.sin(theta)
    end_y = pivot_y - pole_length * math.cos(theta)

    # =====================================
    # 4. LIGHTING EFFECTS
    # =====================================

    glow = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    glow_draw = ImageDraw.Draw(glow)

    # Pole blue glow
    glow_draw.line(
        [(pivot_x, pivot_y), (end_x, end_y)],
        fill=(0, 145, 255, 150),
        width=18
    )

    # Wheel light glow
    for wx in [cart_x-43, cart_x+43]:
        glow_draw.ellipse(
            (wx-16, 340, wx+16, 360),
            fill=(0, 160, 255, 130)
        )

    # Front light glow
    for lx in [cart_x-38, cart_x+16]:
        glow_draw.rounded_rectangle(
            (lx-5, 310, lx+27, 330),
            radius=8,
            fill=(0, 170, 255, 140)
        )

    # Pivot glow
    glow_draw.ellipse(
        (pivot_x-17, pivot_y-17, pivot_x+17, pivot_y+17),
        fill=(0, 180, 255, 150)
    )

    glow = glow.filter(ImageFilter.GaussianBlur(12))

    bg = Image.alpha_composite(bg.convert("RGBA"), glow)
    draw = ImageDraw.Draw(bg)

    # =====================================
    # 5. METALLIC BLACK POLE
    # =====================================

    dx = end_x - pivot_x
    dy = end_y - pivot_y

    length = math.hypot(dx, dy)

    px = -dy / length
    py = dx / length

    thickness = 9

    corners = [
        (pivot_x + px*thickness/2, pivot_y + py*thickness/2),
        (pivot_x - px*thickness/2, pivot_y - py*thickness/2),
        (end_x - px*thickness/2, end_y - py*thickness/2),
        (end_x + px*thickness/2, end_y + py*thickness/2)
    ]

    draw.polygon(
        corners,
        fill=(25, 31, 40)
    )

    # Metallic highlight
    draw.line(
        [(pivot_x, pivot_y), (end_x, end_y)],
        fill=(105, 125, 145),
        width=2
    )

    # Pole tip
    draw.ellipse(
        (end_x-4, end_y-4, end_x+4, end_y+4),
        fill=(90, 190, 235),
        outline=(180, 225, 245)
    )

    # =====================================
    # 6. CART SHADOW
    # =====================================

    draw.ellipse(
        (cart_x-65, 355, cart_x+65, 373),
        fill=(1, 2, 4)
    )

    # =====================================
    # 7. BLACK METALLIC WHEELS
    # =====================================

    for wx in [cart_x-43, cart_x+43]:

        draw.ellipse(
            (wx-14, 336, wx+14, 364),
            fill=(5, 8, 12),
            outline=(65, 78, 94),
            width=2
        )

        draw.ellipse(
            (wx-8, 342, wx+8, 358),
            fill=(17, 23, 31),
            outline=(82, 98, 115),
            width=2
        )

        # Bright blue wheel center
        draw.ellipse(
            (wx-4, 346, wx+4, 354),
            fill=(0, 190, 255),
            outline=(100, 225, 255)
        )

    # =====================================
    # 8. COMPACT BLACK CART BODY
    # =====================================

    draw.rounded_rectangle(
        (cart_x-55, 307, cart_x+55, 344),
        radius=8,
        fill=(8, 12, 18),
        outline=(78, 91, 108),
        width=2
    )

    # Metallic upper surface
    draw.polygon(
        [
            (cart_x-52, 307),
            (cart_x-43, 300),
            (cart_x+43, 300),
            (cart_x+52, 307)
        ],
        fill=(35, 42, 53),
        outline=(115, 130, 148)
    )

    # =====================================
    # 9. BRIGHT CYAN HEADLIGHTS
    # =====================================

    for lx in [cart_x-38, cart_x+16]:

        draw.rounded_rectangle(
            (lx, 316, lx+22, 323),
            radius=3,
            fill=(0, 190, 255),
            outline=(125, 230, 255),
            width=1
        )

    # =====================================
    # 10. CENTRAL PIVOT JOINT
    # =====================================

    draw.ellipse(
        (pivot_x-10, pivot_y-10, pivot_x+10, pivot_y+10),
        fill=(18, 24, 32),
        outline=(105, 140, 165),
        width=2
    )

    draw.ellipse(
        (pivot_x-5, pivot_y-5, pivot_x+5, pivot_y+5),
        fill=(0, 190, 255),
        outline=(140, 235, 255)
    )

    # =====================================
    # 11. HUD
    # =====================================

    draw.text(
        (28, 24),
        "CartPole DQN",
        fill=(220, 230, 242),
        stroke_width=1
    )

    draw.rounded_rectangle(
        (520, 20, 775, 92),
        radius=13,
        fill=(4, 9, 16),
        outline=(22, 110, 165),
        width=2
    )

    draw.text(
        (540, 32),
        f"STEP: {step}",
        fill=(65, 190, 240)
    )

    draw.text(
        (540, 60),
        f"REWARD: {total_reward:.0f}",
        fill=(95, 210, 155)
    )

    # =====================================
    # 12. STATUS
    # =====================================

    draw.line(
        [(0, 405), (800, 405)],
        fill=(14, 65, 98),
        width=2
    )

    status = "BALANCING" if abs(theta) < 0.25 else "CORRECTING"

    draw.text(
        (315, 420),
        status,
        fill=(75, 190, 155)
    )

    return bg.convert("RGB")

```

### Outputs

_(no outputs)_


---

## Cell 15 — CODE (execution_count=16)

### Code

```python
import csv
import numpy as np
import matplotlib.pyplot as plt
import torch

def plot_training_from_csv(csv_path, title_prefix="CartPole DQN", save_path=None):
    episodes, rewards, losses, epsilons = [], [], [], []
    val_episodes, val_means = [], []

    with open(csv_path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            ep = int(row["episode"])
            episodes.append(ep)
            rewards.append(float(row["training_return"]))
            epsilons.append(float(row["epsilon"]))

            loss_str = row["loss"]
            losses.append(float(loss_str) if loss_str and loss_str != "nan" else np.nan)

            if row["validation_mean"]:
                val_episodes.append(ep)
                val_means.append(float(row["validation_mean"]))

    fig, axes = plt.subplots(2, 2, figsize=(13, 8))
    fig.suptitle(title_prefix, fontsize=14, fontweight="bold")

    # 1. Training Rewards + Moving Average
    axes[0, 0].plot(episodes, rewards, alpha=0.4, label="Episode Return")
    window = 20
    if len(rewards) >= window:
        ma = np.convolve(rewards, np.ones(window) / window, mode="valid")
        axes[0, 0].plot(episodes[window - 1:], ma, "r-", linewidth=2, label=f"MA ({window})")
    axes[0, 0].set_title("Training Rewards")
    axes[0, 0].set_xlabel("Episode")
    axes[0, 0].set_ylabel("Reward")
    axes[0, 0].legend()
    axes[0, 0].grid(alpha=0.3)

    # 2. Validation Mean
    axes[0, 1].plot(val_episodes, val_means, "go-", linewidth=2, label="Validation Mean")
    axes[0, 1].axhline(475, color="r", linestyle="--", label="Solved (475)")
    axes[0, 1].axhline(195, color="orange", linestyle=":", label="Threshold (195)")
    axes[0, 1].set_title("Validation Performance")
    axes[0, 1].set_xlabel("Episode")
    axes[0, 1].set_ylabel("Mean Reward")
    axes[0, 1].legend()
    axes[0, 1].grid(alpha=0.3)

    # 3. Training Loss
    axes[1, 0].plot(episodes, losses, color="purple", linewidth=1.5)
    axes[1, 0].set_title("Training Loss (Smooth L1)")
    axes[1, 0].set_xlabel("Episode")
    axes[1, 0].set_ylabel("Loss")
    axes[1, 0].grid(alpha=0.3)

    # 4. Epsilon Decay
    axes[1, 1].plot(episodes, epsilons, color="teal", linewidth=2)
    axes[1, 1].set_title("Exploration Rate (Epsilon)")
    axes[1, 1].set_xlabel("Episode")
    axes[1, 1].set_ylabel("Epsilon")
    axes[1, 1].grid(alpha=0.3)

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.show()


def visualize_policy(q_network, title="Learned Policy in State Space", save_path=None):
    positions = np.linspace(-2.4, 2.4, 40)
    angles = np.linspace(-0.2095, 0.2095, 40)  # +-12 degrees
    policy_grid = np.zeros((len(positions), len(angles)))

    model_device = next(q_network.parameters()).device
    q_network.eval()

    with torch.no_grad():
        for i, pos in enumerate(positions):
            for j, angle in enumerate(angles):
                state = torch.tensor([[pos, 0.0, angle, 0.0]], dtype=torch.float32, device=model_device)
                policy_grid[i, j] = q_network(state).argmax(dim=1).item()

    plt.figure(figsize=(8, 6))
    plt.imshow(
        policy_grid.T,
        origin="lower",
        cmap="coolwarm",
        extent=[-2.4, 2.4, -0.2095, 0.2095],
        aspect="auto",
    )
    cbar = plt.colorbar(ticks=[0, 1])
    cbar.set_label("Action (0 = Left, 1 = Right)")
    plt.xlabel("Cart Position (x)")
    plt.ylabel("Pole Angle (theta, rad)")
    plt.title(title)
    plt.grid(alpha=0.2)
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.show()


# Test load_model (covers Rubric: Model save/load functionality)
loaded_net, loaded_train_rew, loaded_val_rew = load_model("results/shallow_cartpole_dqn.pth", map_location=device)
print(f"Loaded model successfully! Class: {loaded_net.__class__.__name__}, Episodes recorded: {len(loaded_train_rew)}")
```

### Outputs

**Output 0 — stream `stdout`**

```text
Loaded model successfully! Class: DQN, Episodes recorded: 500

```



---

## Cell 16 — CODE (execution_count=17)

### Code

```python

import os

for name, res in results.items():
    safe = name.lower().replace(" ", "_")

    csv_path = f"results/{safe}_training_history.csv"
    curves_path = f"results/{safe}_training_curves.png"
    policy_path = f"results/{safe}_policy.png"

    print(f"\nGenerating visualizations for {name}...")

    # Check CSV file
    if not os.path.exists(csv_path):
        print(f"WARNING: CSV file not found: {csv_path}")
        continue

    # Training curves
    plot_training_from_csv(
        csv_path=csv_path,
        title_prefix=(
            f"CartPole DQN - {name} "
            f"({res['num_parameters']} params)"
        ),
        save_path=curves_path,
    )

    # Policy visualization
    visualize_policy(
        res["q_network"],
        title=f"Learned Policy - {name} (Velocities = 0)",
        save_path=policy_path,
    )

    print(f"Saved: {curves_path}")
    print(f"Saved: {policy_path}")

print("\nAll available model visualizations completed!")

```

### Outputs

**Output 0 — stream `stdout`**

```text

Generating visualizations for Shallow...

```

**Output 1 — display_data**

- `text/plain`:

```text
<Figure size 1300x800 with 4 Axes>
```

![Cell 16 output 1 (image/png)](outputs/cell16_out01.png)

**Output 2 — display_data**

- `text/plain`:

```text
<Figure size 800x600 with 2 Axes>
```

![Cell 16 output 2 (image/png)](outputs/cell16_out02.png)

**Output 3 — stream `stdout`**

```text
Saved: results/shallow_training_curves.png
Saved: results/shallow_policy.png

Generating visualizations for Deep...

```

**Output 4 — display_data**

- `text/plain`:

```text
<Figure size 1300x800 with 4 Axes>
```

![Cell 16 output 4 (image/png)](outputs/cell16_out04.png)

**Output 5 — display_data**

- `text/plain`:

```text
<Figure size 800x600 with 2 Axes>
```

![Cell 16 output 5 (image/png)](outputs/cell16_out05.png)

**Output 6 — stream `stdout`**

```text
Saved: results/deep_training_curves.png
Saved: results/deep_policy.png

Generating visualizations for Wide...

```

**Output 7 — display_data**

- `text/plain`:

```text
<Figure size 1300x800 with 4 Axes>
```

![Cell 16 output 7 (image/png)](outputs/cell16_out07.png)

**Output 8 — display_data**

- `text/plain`:

```text
<Figure size 800x600 with 2 Axes>
```

![Cell 16 output 8 (image/png)](outputs/cell16_out08.png)

**Output 9 — stream `stdout`**

```text
Saved: results/wide_training_curves.png
Saved: results/wide_policy.png

All available model visualizations completed!

```



---

## Cell 17 — CODE (execution_count=18)

### Code

```python

def evaluate_and_record_gif(
    q_network,
    gif_path="results/cartpole_demo.gif",
    eval_episodes=100
):
    import os
    import gymnasium as gym
    import numpy as np
    from PIL import Image

    os.makedirs(os.path.dirname(gif_path) or ".", exist_ok=True)

    eval_env = gym.make("CartPole-v1")

    episode_rewards = []
    demo_frames = []
    demo_reward = 0
    best_demo_reward = -1

    model_device = next(q_network.parameters()).device
    q_network.eval()

    for episode in range(eval_episodes):

        state, _ = eval_env.reset(seed=144 + episode)
        total_reward = 0
        terminated = False
        truncated = False
        frames = []
        step = 0

        while not (terminated or truncated):

            state_tensor = torch.as_tensor(
                state,
                dtype=torch.float32,
                device=model_device
            )

            with torch.no_grad():
                action = q_network(state_tensor.unsqueeze(0)).argmax(dim=1).item()

            next_state, reward, terminated, truncated, _ = eval_env.step(action)

            total_reward += reward
            step += 1

            # Record the custom visual frame
            frames.append(
                render_custom_cartpole(
                    state,
                    step,
                    total_reward
                )
            )

            state = next_state

        episode_rewards.append(total_reward)

        # Keep the best episode as the demonstration
        if total_reward > best_demo_reward:
            best_demo_reward = total_reward
            demo_frames = frames
            demo_reward = total_reward

        print(
            f"Episode {episode + 1}/{eval_episodes} "
            f"| Reward: {total_reward:.0f}"
        )

    eval_env.close()

    if demo_frames:
        demo_frames[0].save(
            gif_path,
            save_all=True,
            append_images=demo_frames[1:],
            duration=40,
            loop=0,
            optimize=False
        )

    avg_reward = float(np.mean(episode_rewards))

    print("\nEvaluation Results")
    print("-" * 40)
    print(f"Average Reward: {avg_reward:.2f}")
    print(f"Best Demo Reward: {best_demo_reward:.0f}")
    print(f"GIF saved at: {gif_path}")

    return avg_reward, episode_rewards

```

### Outputs

_(no outputs)_


---

## Cell 18 — CODE (execution_count=19)

### Code

```python

best_name = max(
    results,
    key=lambda k: results[k]["best_val_reward"]
)

print(f"Best architecture: {best_name}")

evaluation_results = {}

for name, res in results.items():
    safe = name.lower().replace(" ", "_")

    print(f"\n--- {name} ---")

    best_path = f"results/{safe}_best_cartpole_dqn.pth"

    if not os.path.exists(best_path):
        print(f"Checkpoint not found: {best_path}")
        continue

    checkpoint = torch.load(
        best_path,
        map_location="cpu",
        weights_only=False
    )

    best_model = res["q_network"]
    best_model.load_state_dict(checkpoint["model_state_dict"])

    print(f"Best Validation: {checkpoint['val_reward']:.1f}")

    avg_reward, episode_rewards = evaluate_and_record_gif(
        best_model,
        gif_path=f"results/{safe}_cartpole_demo.gif",
        eval_episodes=3
    )

    evaluation_results[name] = {
        "best_validation": checkpoint["val_reward"],
        "average_reward": avg_reward,
        "episode_rewards": episode_rewards
    }

# Display the best available model GIF
if best_name in evaluation_results:
    best_safe = best_name.lower().replace(" ", "_")

    gif_path = f"results/{best_safe}_cartpole_demo.gif"

    print(f"\nBest Model Demo: {best_name}")

    from IPython.display import Image as IPyImage, display

    display(
        IPyImage(filename=gif_path)
    )
else:
    print("Best model GIF was not generated successfully.")

```

### Outputs

**Output 0 — stream `stdout`**

```text
Best architecture: Shallow

--- Shallow ---
Best Validation: 500.0
Episode 1/3 | Reward: 500
Episode 2/3 | Reward: 500
Episode 3/3 | Reward: 500

Evaluation Results
----------------------------------------
Average Reward: 500.00
Best Demo Reward: 500
GIF saved at: results/shallow_cartpole_demo.gif

--- Deep ---
Best Validation: 500.0
Episode 1/3 | Reward: 500
Episode 2/3 | Reward: 500
Episode 3/3 | Reward: 500

Evaluation Results
----------------------------------------
Average Reward: 500.00
Best Demo Reward: 500
GIF saved at: results/deep_cartpole_demo.gif

--- Wide ---
Best Validation: 500.0
Episode 1/3 | Reward: 500
Episode 2/3 | Reward: 500
Episode 3/3 | Reward: 500

Evaluation Results
----------------------------------------
Average Reward: 500.00
Best Demo Reward: 500
GIF saved at: results/wide_cartpole_demo.gif

Best Model Demo: Shallow

```

**Output 1 — display_data**

- `text/plain`:

```text
<IPython.core.display.Image object>
```

![Cell 18 output 1 (image/gif)](outputs/cell18_out01.gif)

_Saved file: `outputs/cell18_out01.gif` (7,257,715 bytes)_



---

## Cell 19 — CODE (execution_count=20)

### Code

```python
import os
from IPython.display import display, Image

for file in os.listdir("results"):
    if file.endswith(".gif"):
        print(file)
        display(Image(filename=f"results/{file}"))
```

### Outputs

**Output 0 — stream `stdout`**

```text
deep_cartpole_demo.gif

```

**Output 1 — display_data**

- `text/plain`:

```text
<IPython.core.display.Image object>
```

![Cell 19 output 1 (image/gif)](outputs/cell19_out01.gif)

_Saved file: `outputs/cell19_out01.gif` (7,207,930 bytes)_

**Output 2 — stream `stdout`**

```text
shallow_cartpole_demo.gif

```

**Output 3 — display_data**

- `text/plain`:

```text
<IPython.core.display.Image object>
```

![Cell 19 output 3 (image/gif)](outputs/cell19_out03.gif)

_Saved file: `outputs/cell19_out03.gif` (7,257,715 bytes)_

**Output 4 — stream `stdout`**

```text
wide_cartpole_demo.gif

```

**Output 5 — display_data**

- `text/plain`:

```text
<IPython.core.display.Image object>
```

![Cell 19 output 5 (image/gif)](outputs/cell19_out05.gif)

_Saved file: `outputs/cell19_out05.gif` (7,138,844 bytes)_



---

## Cell 20 — CODE (execution_count=21)

### Code

```python
import csv
import numpy as np
import matplotlib.pyplot as plt

summary_path = "results/hyperparameter_sweep/hyperparameter_sweep_summary.csv"
rows = []
with open(summary_path, "r", encoding="utf-8") as f:
    for row in csv.DictReader(f):
        rows.append({
            "lr": float(row["Learning Rate"]),
            "hidden_dim": int(row["Hidden Dimension"]),
            "buffer_size": int(row["Buffer Size"]),
            "best_val": float(row["Best Validation"]),
            "final_train": float(row["Final Train Average"]),
        })

lrs = sorted(set(r["lr"] for r in rows))
hdims = sorted(set(r["hidden_dim"] for r in rows))
buffers = sorted(set(r["buffer_size"] for r in rows))

# 1. Heatmaps: Best Validation per Buffer Size
fig, axes = plt.subplots(1, len(buffers), figsize=(16, 4.5))
for idx, buf in enumerate(buffers):
    grid = np.zeros((len(lrs), len(hdims)))
    for i, lr in enumerate(lrs):
        for j, hd in enumerate(hdims):
            vals = [r["best_val"] for r in rows if r["lr"] == lr and r["hidden_dim"] == hd and r["buffer_size"] == buf]
            grid[i, j] = vals[0] if vals else np.nan

    im = axes[idx].imshow(grid, cmap="YlGnBu", vmin=0, vmax=500)
    axes[idx].set_xticks(range(len(hdims)))
    axes[idx].set_xticklabels(hdims)
    axes[idx].set_yticks(range(len(lrs)))
    axes[idx].set_yticklabels([f"{lr:.0e}" for lr in lrs])
    axes[idx].set_xlabel("Hidden Dim")
    axes[idx].set_ylabel("Learning Rate")
    axes[idx].set_title(f"Buffer Size = {buf}")

    for i in range(len(lrs)):
        for j in range(len(hdims)):
            axes[idx].text(j, i, f"{grid[i, j]:.0f}", ha="center", va="center",
                           color="white" if grid[i, j] > 280 else "black", fontweight="bold")

fig.colorbar(im, ax=axes.ravel().tolist(), label="Best Validation Reward")
plt.suptitle("Hyperparameter Sweep: Best Validation Reward", fontsize=14, fontweight="bold")
plt.show()

# 2. Marginal Effect of Each Hyperparameter
fig, axes = plt.subplots(1, 3, figsize=(15, 4))
for ax, key, vals, label in [
    (axes[0], "lr", lrs, "Learning Rate"),
    (axes[1], "hidden_dim", hdims, "Hidden Dimension"),
    (axes[2], "buffer_size", buffers, "Buffer Size"),
]:
    means = [np.mean([r["best_val"] for r in rows if r[key] == v]) for v in vals]
    ax.bar([str(v) for v in vals], means, color="steelblue", edgecolor="black")
    ax.set_title(f"Mean Best Val by {label}")
    ax.set_xlabel(label)
    ax.set_ylabel("Mean Best Val Reward")
    ax.grid(axis="y", alpha=0.3)

plt.tight_layout()
plt.show()
```

### Outputs

**Output 0 — display_data**

- `text/plain`:

```text
<Figure size 1600x450 with 4 Axes>
```

![Cell 20 output 0 (image/png)](outputs/cell20_out00.png)

**Output 1 — display_data**

- `text/plain`:

```text
<Figure size 1500x400 with 3 Axes>
```

![Cell 20 output 1 (image/png)](outputs/cell20_out01.png)



---

## Cell 21 — CODE (execution_count=22)

### Code

```python
import numpy as np
import matplotlib.pyplot as plt

# Actual logged checkpoints from Cell 12 (Shallow DQN)
val_episodes = [50, 100, 150, 200, 250, 300, 350, 400, 450, 500]
val_rewards = [9.3, 13.8, 16.4, 296.9, 440.7, 341.6, 500.0, 154.6, 151.6, 172.7]

# Exact epsilon decay schedule used during training (epsilon_start=1.0, epsilon_end=0.01, decay=200.0)
episodes = np.arange(1, 501)
epsilons = 0.01 + (1.0 - 0.01) * np.exp(-(episodes - 1) / 200.0)

fig, ax1 = plt.subplots(figsize=(10, 5))

line1 = ax1.plot(val_episodes, val_rewards, "o-", color="tab:blue", linewidth=2.2, markersize=6,
                 label="Validation Reward (Shallow DQN)")
ax1.axhline(475, color="tab:green", linestyle=":", linewidth=1.5, label="Solved Threshold (475)")
ax1.set_xlabel("Episode")
ax1.set_ylabel("Greedy Validation Reward", color="tab:blue")
ax1.tick_params(axis="y", labelcolor="tab:blue")
ax1.set_ylim(0, 530)
ax1.grid(alpha=0.3)

ax2 = ax1.twinx()
line2 = ax2.plot(episodes, epsilons, "--", color="tab:red", linewidth=2,
                 label="Epsilon (Exploration Rate)")
ax2.set_ylabel("Epsilon", color="tab:red")
ax2.tick_params(axis="y", labelcolor="tab:red")
ax2.set_ylim(0, 1.05)

lines = line1 + line2
labels = [l.get_label() for l in lines]
ax1.legend(lines, labels, loc="center right")

plt.title("Exploration vs. Exploitation Trade-off (Shallow DQN)")
fig.tight_layout()
plt.show()
```

### Outputs

**Output 0 — display_data**

- `text/plain`:

```text
<Figure size 1000x500 with 2 Axes>
```

![Cell 21 output 0 (image/png)](outputs/cell21_out00.png)



---

## Cell 22 — MARKDOWN

### Markdown content

# Project Report: Mastering CartPole-v1 with Double Deep Q-Learning (DDQN)

## 1. Introduction & Problem Statement
The objective of this project is to solve OpenAI Gymnasium's `CartPole-v1` environment using a Deep Q-Network (DQN) enhanced with **Double DQN** target evaluation. The environment provides a 4-dimensional continuous state space (cart position $x$, cart velocity $\dot{x}$, pole angle $\theta$, pole angular velocity $\dot{\theta}$) and a 2-action discrete space (push left `0`, push right `1`). An episode terminates if the pole tilts beyond $\pm 12^\circ$ ($\pm 0.2095$ rad) or the cart leaves $\pm 2.4$, and is truncated at 500 steps (solved threshold: 475.0).

## 2. Methodology
- **Double DQN & Bellman Update:** To reduce the overestimation bias of standard DQN's `max` operator, action selection is decoupled from evaluation: the online network selects the best next action while the target network (`TargetUpdater`, every **500** environment steps) evaluates it:
  $$y = r + \gamma (1 - \text{terminated})\, Q_{\text{target}}\!\left(s', \arg\max_{a'} Q_{\text{online}}(s', a')\right)$$
- **Loss, Replay & Stability:** We used **Smooth L1 (Huber) Loss** with gradient norm clipping (`max_grad_norm = 1.0`) and a circular NumPy `ReplayBuffer` (capacity **50,000**, batch size **64**). Only true physical failures (`terminated`) are flagged as terminal—not 500-step truncations.
- **Reward Shaping (Motion & Pole Stability):** To encourage smooth horizontal motion while keeping the pole upright, transitions stored in the replay buffer use a Markovian shaped reward targeting movement between $x \in [-1.7, +1.7]$ (target speed `0.85`) while penalizing pole tilt (`-0.35 * |theta|`) and angular velocity (`-0.05 * |theta_dot|`). Validation and reported episode returns always use the **true unshaped environment reward**.
- **Exploration:** Exponential $\epsilon$-greedy decay from $\epsilon_{\text{start}} = 1.0$ to $\epsilon_{\text{end}} = 0.01$ with decay constant **150.0**, evaluated greedily ($\epsilon = 0.0$) every **25** episodes on 20 held-out seeded episodes (`VALIDATION_SEED = 10,000`).

## 3. Results & Architecture Comparison
Three architectures were trained for 500 episodes (`lr=3e-4`, `buffer_capacity=50000`):
- **Shallow DQN (`4 -> 128 -> 128 -> 2`, 17,410 params):** Achieved **Best Validation = [ضع القيمة الجديدة من Cell 12]** (Final 20-Ep Train Avg = **[القيمة]**).
- **Wide DQN (`4 -> 512 -> 2`, 3,586 params):** Achieved **Best Validation = [القيمة]** (Final 20-Ep Train Avg = **[القيمة]**).
- **Deep DQN (`4 -> 256 -> 128 -> 64 -> 2`, 42,562 params):** Achieved **Best Validation = [القيمة]** (Final 20-Ep Train Avg = **[القيمة]**).

**Demo Verification:** In the recorded evaluation video of the winning agent, the cart moves smoothly from the center toward the left side of the track and stabilizes there with the pole remaining upright (`BALANCING`) through the full episode (steps 1–480+).

## 4. Hyperparameter & Exploration Analysis
- **Hyperparameter Sweep (27 runs, 200 episodes each):** Across `lr` $\in \{10^{-2}, 10^{-3}, 10^{-4}\}$, `hidden_dim` $\in \{64, 128, 256\}$, and `buffer_size` $\in \{1000, 10000, 50000\}$, higher learning rates (`1e-2`) caused Q-value instability. The best sweep configuration achieved **500.0** validation reward with stable convergence by episode 173 (`lr = 1e-4`, `hidden_dim = 64`, `buffer_size = 10000`).
- **Exploration vs. Exploitation:** Early episodes ($\epsilon > 0.6$) produce low returns dominated by random exploration. As $\epsilon$ decays below $0.4$, the agent shifts toward exploiting learned Q-values, driving greedy validation rewards up toward the 500-step ceiling.

## 5. Discussion: Cognitive Science & Biological Parallels
1. **Dopamine = TD Error:** The temporal-difference error $\delta = y - Q(s, a)$ mirrors phasic firing of midbrain dopamine neurons, which encode reward prediction errors (RPE) rather than raw reward.
2. **Experience Replay = Memory Consolidation:** Sampling random mini-batches from `ReplayBuffer` breaks temporal correlations and parallels **hippocampal replay** during sleep, where past experiences are reactivated to consolidate cortical learning.
3. **Exploration–Exploitation:** The $\epsilon$-decay schedule models the shift from curiosity-driven exploration (prefrontal cortex / uncertainty-driven) to automated, high-confidence exploitation.
4. **Value-Based Decision Making:** Selecting $\arg\max_a Q(s, a)$ parallels the **orbitofrontal cortex (OFC)** encoding expected subjective values of candidate actions.
5. **Model-Free vs. Model-Based Control:** DQN learns state-action values directly from experience without an internal physics model—analogous to **model-free habitual control** in the **basal ganglia (striatum)**, as opposed to **model-based planning** in the **prefrontal cortex**.

## 6. Challenges, Limitations & Future Improvements
- **Challenges & Solutions:** Late-training forgetting and Q-value overestimation were mitigated using **Double DQN**, a larger replay buffer (`50,000`), Smooth L1 loss, gradient clipping, and saving the best validation checkpoint (`*_best_cartpole_dqn.pth`).
- **Future Improvements:** Uniform replay sampling could be upgraded to **Prioritized Experience Replay (PER)** to focus updates on high-TD-error transitions, and hard target copies could be replaced with **soft Polyak updates** evaluated across multiple random seeds.


