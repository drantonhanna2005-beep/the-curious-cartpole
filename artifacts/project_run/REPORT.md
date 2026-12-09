# The Curious CartPole - Verified Project Run

Generated: 2026-12-09 14:43:41

## Stage 1 - Environment & random baseline

- Observation space: `Box([-4.8               -inf -0.41887903        -inf], [4.8               inf 0.41887903        inf], (4,), float32)`
- Action space: `Discrete(2)` (2 actions)
- Max episode steps: 500
- Random agent (20 episodes): mean **24.80**, std 12.01, range [11, 60]

## Stage 2 - Module smoke checks

- DQN: `4 -> 128 -> ReLU -> 128 -> ReLU -> 2` = **17,410 parameters**
- Sample shapes: {'states': [64, 4], 'actions': [64], 'rewards': [64], 'next_states': [64, 4], 'dones': [64]}
- Sample dtypes: {'states': 'float32', 'actions': 'int64', 'rewards': 'float32', 'next_states': 'float32', 'dones': 'float32'}

## Stage 3 - DQN training

- Episodes: 500, seed: 42
- Best validation episode: 50 (mean return **286.9**)
- Training time: 103.8 s
- Final 20-episode training mean: 94.3
- Internal held-out test (20 seeds 20000+): mean **220.60** ± 105.68, solved=False

## Stage 4 - Visualization & final evaluation

- 30 held-out episodes (seeds 30000-30029): mean **201.33** ± 108.19, range [53, 428], perfect **0/30**
- Recorded demo (seed 900): return **95** in 95 steps, 48 frames
- Save/load: weights=True, outputs exact=True, returns identical=True, hidden_dim=128

## Stage 5.1 - Hyperparameter sweep (150 episodes/config)

| lr | hidden | train MA20 | best val | test mean | conv ep | time (s) |
|---:|---:|---:|---:|---:|---:|---:|
| 0.01 | 64 | 63.1 | 184.0 | 183.4 | None | 13.2 |
| 0.01 | 128 | 44.6 | 500.0 | 500.0 | None | 13.2 |
| 0.01 | 256 | 47.3 | 465.8 | 416.6 | 128 | 19.3 |
| 0.001 | 64 | 94.5 | 168.6 | 182.4 | 117 | 17.3 |
| 0.001 | 128 | 92.8 | 236.8 | 216.0 | 96 | 22.5 |
| 0.001 | 256 | 92.3 | 174.2 | 170.1 | 132 | 21.5 |
| 0.0001 | 64 | 74.2 | 126.4 | 104.4 | None | 11.7 |
| 0.0001 | 128 | 111.3 | 341.2 | 344.4 | 90 | 23.0 |
| 0.0001 | 256 | 93.9 | 230.2 | 230.7 | 135 | 27.3 |

Best config: lr=0.01, hidden=128 (test mean 500.0).

## Stage 5.2 - Architecture artifacts verification

| Architecture | CSV params | CSV final eval | Verified mean | Perfect |
|---|---:|---:|---:|---:|
| Shallow | 17,410 | 307.72 | 383.60 | 1/10 |
| Deep | 42,562 | 472.23 | 500.00 | 10/10 |
| Wide | 3,586 | 309.23 | 500.00 | 10/10 |

## Artifacts

- `training_curves.png` - rewards, validation, loss, epsilon
- `policy_map.png` - greedy action over cart position x pole angle
- `cartpole_demo.gif` - recorded greedy rollout
- `heldout_evaluation.csv` - 30 test episode returns
- `metrics.json`, `metrics.npz` - full training curves
- `cartpole_dqn.pth` - weights + history + config
- `best_validation.pth` - best validation checkpoint
- `stage5_hyperparameter_sweep.csv`, `stage5_hyperparameter_heatmap.png`
