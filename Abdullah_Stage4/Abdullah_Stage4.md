# Stage 4 · Visualization and Policy Analysis

**Team member:** Abdullah  
**Project:** The Curious CartPole · Computational Cognitive Science

## Training and validation

The four-panel figure shows training return per episode, its trailing 20-episode mean, greedy validation, Huber loss, and epsilon at the end of each episode. Validation used ten reset seeds and set epsilon to zero. Training returns include exploratory actions, so the two curves measure different performance conditions.

The selected checkpoint came from training seed **144**, episode **80**. Its mean validation return was **500.0**. The same training run continued to episode 300, where its final mean validation return was **100.9**. The checkpoint at episode 80 is the model used for the map, GIF, and held-out test.

![Training curves for seed 144](artifacts/training_curves.png)

## What the agent chooses

The heatmap shows the greedy action over cart position and pole angle while cart velocity and pole angular velocity are both zero. The network estimates a value for each action and picks the one with the larger Q-value.

| Cart position | Pole angle | Greedy action |
|---|---:|---|
| 0 m | −0.10 rad | Push left |
| 0 m | 0.00 rad | Push left |
| 0 m | +0.10 rad | Push right |

The side pushes at −0.10 and +0.10 rad follow the direction of the tilt at these probes. At 0 rad the policy assigns a slightly higher Q-value to a left push. During a real episode, the next action can change when either velocity changes. The map represents one slice of the four-dimensional policy.

![Greedy policy at zero velocities](artifacts/policy.png)

## Final evaluation and demonstration

| Measurement | Result |
|---|---:|
| Mean return on 30 held-out episodes | 490.6 / 500 |
| Held-out episodes lasting 500 steps | 29 / 30 |
| Return in the recorded demonstration (reset seed 900) | 500 / 500 |

The held-out set used reset seeds 30000–30029. The demonstration is a single rollout. The mean and the success count summarize repeated evaluations of the same saved checkpoint. [View GIF](artifacts/cartpole_demo.gif) · [Episode returns](artifacts/evaluation.csv).

## Presentation summary

The training figure shows when the agent first consistently balanced across the validation starts and how performance changed afterward. The policy map shows which push it prefers for specific cart positions and pole angles. The full-length GIF provides a visual example, and the 30 held-out episodes quantify how often the saved policy reached the time limit.
