# The Curious CartPole - Verified Project Run

Generated: 2026-12-09 14:32:37

## Stage 1 - Environment & random baseline

- Observation space: `Box([-4.8               -inf -0.41887903        -inf], [4.8               inf 0.41887903        inf], (4,), float32)`
- Action space: `Discrete(2)` (2 actions)
- Max episode steps: 500
- Random agent (20 episodes): mean **25.85**, std 16.29, range [10, 74]

## Stage 2 - Module smoke checks

- DQN: `4 -> 128 -> ReLU -> 128 -> ReLU -> 2` = **17,410 parameters**
- Sample shapes: {'states': [64, 4], 'actions': [64], 'rewards': [64], 'next_states': [64, 4], 'dones': [64]}
- Sample dtypes: {'states': 'float32', 'actions': 'int64', 'rewards': 'float32', 'next_states': 'float32', 'dones': 'float32'}

## Stage 3 - DQN training

- Episodes: 100, seed: 42
- Best validation episode: 50 (mean return **286.9**)
- Training time: 7.7 s
- Final 20-episode training mean: 54.0
- Internal held-out test (20 seeds 20000+): mean **220.60** ± 105.68, solved=False

## Stage 4 - Visualization & final evaluation

- 30 held-out episodes (seeds 30000-30029): mean **201.33** ± 108.19, range [53, 428], perfect **0/30**
- Save/load: weights=True, outputs exact=True, returns identical=True, hidden_dim=128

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
