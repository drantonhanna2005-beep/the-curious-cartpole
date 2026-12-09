# The Curious CartPole - Verified Project Run

Generated: 2026-12-09 16:30:45

## Stage 1 - Environment & random baseline

- Observation space: `Box([-4.8               -inf -0.41887903        -inf], [4.8               inf 0.41887903        inf], (4,), float32)`
- Action space: `Discrete(2)` (2 actions)
- Max episode steps: 500
- Random agent (20 episodes): mean **20.85**, std 11.01, range [10, 55]

## Stage 2 - Module smoke checks

- DQN: `4 -> 128 -> ReLU -> 128 -> ReLU -> 2` = **17,410 parameters**
- Sample shapes: {'states': [64, 4], 'actions': [64], 'rewards': [64], 'next_states': [64, 4], 'dones': [64]}
- Sample dtypes: {'states': 'float32', 'actions': 'int64', 'rewards': 'float32', 'next_states': 'float32', 'dones': 'float32'}

## Stage 3 - DQN training

- Config: episodes=500, seed=42, lr=0.01, hidden=128, gamma=0.99, batch=64, buffer=10000, target update every 10 episodes, epsilon decay=200
- Best validation episode: 250 (mean return **500.0**)
- Training time: 86.8 s
- Final 20-episode training mean: 121.5
- Internal held-out test (20 seeds 20000+): mean **500.00** ± 0.00, solved=True

## Stage 4 - Visualization & final evaluation

- 30 held-out episodes (seeds 30000-30029): mean **500.00** ± 0.00, range [500, 500], perfect **30/30**
- Recorded demo (seed 900): return **500** in 500 steps, 250 frames
- Save/load: weights=True, outputs exact=True, returns identical=True, hidden_dim=128

## Stage 5.1 - Hyperparameter sweep (60 episodes/config)

| lr | hidden | train MA20 | best val | test mean | conv ep | time (s) |
|---:|---:|---:|---:|---:|---:|---:|
| 0.01 | 64 | 24.7 | 32.8 | 32.3 | - | 8.9 |
| 0.01 | 128 | 25.4 | 112.8 | 99.5 | - | 8.6 |
| 0.01 | 256 | 26.6 | 111.0 | 122.2 | - | 10.6 |
| 0.001 | 64 | 31.6 | 129.4 | 170.0 | - | 9.0 |
| 0.001 | 128 | 25.6 | 232.2 | 219.5 | - | 10.1 |
| 0.001 | 256 | 36.6 | 287.2 | 248.2 | - | 13.9 |
| 0.0001 | 64 | 17.9 | 9.2 | 9.2 | - | 6.6 |
| 0.0001 | 128 | 19.4 | 9.6 | 9.4 | - | 6.8 |
| 0.0001 | 256 | 37.9 | 324.2 | 380.6 | - | 12.9 |

Best config: lr=0.0001, hidden=256 (test mean 380.6).

## Stage 5.2 - Architecture artifacts verification

| Architecture | CSV params | CSV final eval | Verified mean | Perfect |
|---|---:|---:|---:|---:|
| Shallow | 17,410 | 309.15 | 500.00 | 10/10 |
| Deep | 42,562 | 499.78 | 500.00 | 10/10 |
| Wide | 3,586 | 372.10 | 500.00 | 10/10 |

## Reproducibility notes

- `numpy`, `torch`, the replay buffer, and every environment reset are seeded.
- Greedy validation (`epsilon = 0`) draws **no** random numbers, so changing the validation interval cannot change the training trajectory.
- CPU BLAS is pinned to one thread (`torch.set_num_threads(1)`) for bit-for-bit repeatability of the published run.
- Validation uses seeds 10000+, and the final test uses unseen seeds 20000+ and 30000+, so model selection never sees test data.

## Artifacts

- `training_curves.png` - rewards, validation, loss, epsilon
- `policy_map.png` - greedy action over cart position x pole angle
- `cartpole_demo.gif` - recorded greedy rollout
- `heldout_evaluation.csv` - 30 test episode returns
- `metrics.json`, `metrics.npz` - full training curves
- `cartpole_dqn.pth` - weights + history + config
- `best_validation.pth` - best validation checkpoint
- `stage5_hyperparameter_sweep.csv`, `stage5_hyperparameter_heatmap.png`
