# The Curious CartPole: Mastering Balance with Double Deep Q-Learning (DDQN)

**Computational Cognitive Science · Fall 2026 · Prof. Alaa E. Abdel-Hakim**
**Environment:** Gymnasium `CartPole-v1` · **Framework:** PyTorch · **Canonical seed:** 144

> **Source of truth.** Every number in this report is taken from the recorded
> outputs of `Project_Cognetive.ipynb` (Cells 1, 5, 11, 12, 18 and 20).  The
> report merges the structure and background of the attached PDF draft with the
> latest notebook results; where the draft cited an earlier run, the notebook
> values below supersede it.

## Abstract

This project studies how a model-free reinforcement-learning agent acquires a
continuous sensorimotor skill: keeping an inverted pendulum upright on a moving
cart.  Gymnasium's `CartPole-v1` is formulated as a Markov decision process and
solved with a **Double Deep Q-Network (DDQN)** in PyTorch, combining experience
replay, a periodically synchronised target network and a **Markovian
reward-shaping** term that rewards smooth horizontal motion while penalising
pole tilt and angular velocity.  A random-policy baseline reaches a mean return
of **25.90** over ten seeded episodes (min 11.0, max 67.0, std 16.81).  Three
architectures are then trained for 500 episodes with 20-episode greedy
validation checkpoints every 25 episodes: **Shallow DQN** (17,410 parameters),
**Deep DQN** (42,562 parameters) and **Wide DQN** (3,586 parameters).  All three
attain the maximum validation reward of **500.0**; their best-checkpoint greedy
evaluation averages are **500.00** each (three episodes, rewards 500, 500, 500).
The final 20-episode training averages are 198.6 (Shallow), 500.0 (Deep) and
500.0 (Wide).  The notebook's `max` selection rule returns **Shallow** because
the three candidates tie at 500.0 and Shallow appears first.  A 27-configuration
hyperparameter sweep shows that the learning rate dominates performance, that
`lr = 1e-4` is the only learning rate with stable convergence in the 200-episode
budget, and that a 64-unit hidden layer converges fastest among the `1e-4` runs.
The final section maps each algorithmic component onto a mechanism studied in
computational cognitive neuroscience.

## 1. Introduction and Problem Statement

Reinforcement learning (RL) studies how an autonomous agent learns optimal
sequential decision making through trial-and-error interaction with its
environment.  The agent observes a state, acts, receives a scalar reward, and
adjusts its behaviour to increase the return accumulated over an episode.  When
the state space is continuous, the action-value function cannot be enumerated in
a table and must be approximated by a parametric model.  This report applies that
approach to CartPole-v1, a continuous-state, discrete-action control benchmark,
using a Deep Q-Network whose targets are computed with the Double Q-learning
rule.

The objective is to balance an inverted pendulum attached to a cart that moves
along a frictionless track.  At every timestep the agent observes a
four-dimensional continuous state vector and chooses between two discrete
forces, pushing the cart left or right.  Each step for which the pole remains
upright returns +1, so the return of an episode equals its length.  An episode
terminates when the pole tilts beyond ±12° (±0.2095 rad) or the cart leaves
±2.4 units from the centre, and is truncated at 500 steps.  The official solved
threshold for the benchmark is a mean return of 475.0.  Table 1 states the
formulation in full.

A purely random agent was evaluated over ten episodes with seed 144.  It achieved
a mean return of **25.90** (min 11.0, max 67.0, standard deviation 16.81),
confirming that unguided actions fail rapidly under gravitational instability:
the pole falls long before the cart approaches the track limits (Figure 1).

| MDP component | Specification | Physical range and termination |
|---|---|---|
| Cart position (x) | Continuous state dim 0 | Bounds [−4.8, 4.8]; terminates if abs(x) > 2.4 |
| Cart velocity (ẋ) | Continuous state dim 1 | Unbounded (−∞, +∞) |
| Pole angle (θ) | Continuous state dim 2 | Bounds [−0.4189, 0.4189] rad; terminates if abs(θ) > 0.2095 rad |
| Pole angular velocity (θ̇) | Continuous state dim 3 | Unbounded (−∞, +∞) |
| Action space | Discrete(2) | 0: push cart left; 1: push cart right |

![Figure 1. Random-agent baseline over ten episodes (mean = 25.90, max = 67.0).](../../docs/assets/img/random_baseline.png)

## 2. Background

Q-learning estimates the expected discounted return of taking action `a` in
state `s` and acting greedily thereafter, refining the estimate by bootstrapping
from its own successor values.  A Deep Q-Network replaces the table with a
parametric model `Q(s, a; θ)` and stabilises the regression in two ways:
transitions are stored and resampled from a replay memory, and the target is
computed by a separate network whose weights are refreshed only periodically.
Standard Q-learning still overestimates action values, because the same `max`
operator both selects and evaluates the greedy action, so any positive
estimation noise is propagated into the target.  Double Q-learning removes that
coupling by letting one network propose the greedy action and a second network
score it.

Reward shaping changes the learning signal rather than the estimator.  Shaping
by a potential function leaves the optimal policy unchanged, while shaping that
is not potential-based can alter it.  Section 3.4 returns to this point, because
the shaping term adopted here is deliberately of the second kind.  Prioritising
transitions by their temporal-difference error and averaging target weights
softly rather than copying them are the two standard refinements of the
procedure above; both are revisited in Section 6.3.

## 3. Methodology

### 3.1 The Double DQN target (Cell 6)

Because the state space is continuous, tabular Q-learning is infeasible and the
action-value function `Q(s, a; θ)` is approximated by a neural network with
parameters θ.  In Double DQN the online network selects the greedy action in the
next state and the target network evaluates it, so the regression target is

`y = r_shaped + γ · (1 − d_terminated) · Q_target(s′ , arg max_a′ Q_online(s′ , a′))`

Only true physical failures are masked as terminal: the indicator `d_terminated`
deliberately ignores the 500-step truncation limit, so the agent continues to
bootstrap future value at truncation rather than treating the time limit as a
terminal state.  Optimisation uses Adam with discount factor γ = 0.99 and
learning rate 3 × 10⁻⁴, a Smooth L1 (Huber) loss, and gradient-norm clipping at
`max_grad_norm = 1.0`.  The implementation is the notebook's `train_batch`
(Cell 6), where `q_network(next_states)` supplies the `argmax` action indices and
`target_network(next_states)` supplies the evaluated Q-values.

### 3.2 Replay buffer and target network

Transitions `(s, a, r_shaped, s′, d)` are written to a circular NumPy buffer and
sampled uniformly in mini-batches of 64, which breaks the temporal correlation
between successive updates.  The canonical Cell 12 run uses a buffer of
**50,000** transitions; the sweep in Section 5.1 additionally tests 10,000 and
1,000.  A frozen copy `Q_target` computes the targets in the equation above and
is hard-updated every **500 environment steps** (`TargetUpdater.on_step()` is
called inside the episode loop).  Periodic freezing, rather than the soft
averaging common in continuous control, keeps the regression target stationary
between refreshes.

### 3.3 Network architectures (Cells 4 and 5)

Three fully connected architectures are compared, all mapping the four state
variables through ReLU hidden layers to two action values.  Parameter counts are
computed from the layer widths and include bias terms.

| Architecture | Layer stack | Parameters |
|---|---|---:|
| Shallow DQN (`DQN`) | 4 → 128 → ReLU → 128 → ReLU → 2 (two hidden layers) | 17,410 |
| Deep DQN (`DeepDQN`) | 4 → 256 → ReLU → 128 → ReLU → 64 → ReLU → 2 (three-layer funnel) | 42,562 |
| Wide DQN (`WideDQN`) | 4 → 512 → ReLU → 2 (single wide hidden layer) | 3,586 |

### 3.4 Markovian reward shaping (Cell 9)

In standard CartPole-v1 every surviving step awards +1, with no preference for
cart trajectory or pole steadiness.  The transitions written to the replay
buffer therefore carry a Markovian shaped reward that encourages smooth motion
across `x ∈ [−1.7, +1.7]` at target velocity `v_target = 0.85 · d`, which
reverses direction near the track limits, and that penalises pole tilt and
angular velocity:

`r_shaped = r − 0.12·|ẋ − v_target| − 0.35·|θ| − 0.05·|θ̇|`

where `x`, `ẋ`, `θ` and `θ̇` are components of the **next state** `s′` returned by
`env.step(action)`, the desired direction is `d = −1` if `x > 1.7`, `d = +1` if
`x < −1.7`, and otherwise `d = +1` if `ẋ ≥ 0` else `−1`.  The shaping term is a
function of the next state rather than a potential difference, so it is not
potential-based and it does change the optimal policy of the underlying MDP.
That change is intended: the objective is smooth, upright balancing rather than
bare survival for 500 steps.  For that reason, every reported training return,
validation reward and final evaluation is computed on the true, unshaped
environment reward, which keeps the figures comparable with the benchmark and
with the baseline above.  Cell 9's `TrainingConfig` class stores default values
(`lr = 5e-4`, `buffer_capacity = 10000`, `epsilon_decay = 200.0`,
`target_update_freq = 1000`, `val_freq = 50`); the canonical run overrides them
in Cell 12 through the explicit `TrainingConfig(...)` call.

### 3.5 Exploration schedule and validation protocol (Cell 12)

Exploration follows an exponential schedule from ε_start = 1.0 to ε_end = 0.01
with decay constant 150.0, so that at episode number `k` (1-indexed):

`ε_k = 0.01 + 0.99 · exp(−(k − 1) / 150)`

Every 25 episodes the agent is evaluated greedily, with ε = 0, `eval()` and
`torch.no_grad()`, across 20 held-out seeded episodes drawn with
`VALIDATION_SEED = 10,000` (seeds 10000–10019).  The same held-out set is reused
at every checkpoint, so validation rewards are comparable across the run and
across architectures.  The canonical configuration is: 500 episodes,
`lr = 3e-4`, `buffer_capacity = 50000`, `epsilon_decay = 150.0`,
`target_update_freq = 500`, `val_freq = 25`, `val_episodes = 20`, seed 144.
The best validation checkpoint for each architecture is stored as
`*_best_cartpole_dqn.pth` and reloaded before the final evaluation.

## 4. Results

### 4.1 Learning curves and final performance

Figure 2 and Table 3 report the 500-episode run logs captured in the notebook
for the Shallow, Deep and Wide architectures, each validated with 20-episode
greedy checkpoints.  All three architectures reach the maximum validation
reward of **500.0** at one or more checkpoints.  Their final 20-episode training
averages differ: Shallow ends at 198.6, while Deep and Wide both end at 500.0.
The best-checkpoint 3-episode greedy evaluation is **500.00** for every
architecture (each episode returns 500).  The notebook selects **Shallow** as
the best architecture because the three validation scores tie at 500.0 and
Python's `max` returns the first encountered key; this is a deterministic
tie-break, not evidence that Shallow dominates the other two architectures.

| Architecture | Class | Layer stack | Params | Best val. | Best-val checkpoints at 500 | Final 20-ep train avg. | 3-ep greedy eval |
|---|---|---|---:|---:|---|---:|---|
| **Shallow DQN** | `DQN` | 4 → 128 → ReLU → 128 → ReLU → 2 | 17,410 | 500.0 | 425, 450, 475 | 198.6 | 500.00 (500, 500, 500) |
| **Deep DQN** | `DeepDQN` | 4 → 256 → ReLU → 128 → ReLU → 64 → ReLU → 2 | 42,562 | 500.0 | 375, 400, 425, 450, 475, 500 | 500.0 | 500.00 (500, 500, 500) |
| **Wide DQN** | `WideDQN` | 4 → 512 → ReLU → 2 | 3,586 | 500.0 | 200, 225, 250, 425, 450, 500 | 500.0 | 500.00 (500, 500, 500) |

![Figure 2. 500-episode comparison of Shallow, Deep and Wide DQN (training moving average, greedy validation reward, and Smooth L1 loss).](../../docs/assets/img/comparison_curves.png)

![Figure 3. Best validation vs final 20-episode training average (left) and trainable parameter count (right).](../../docs/assets/img/results_summary.png)

### 4.2 Training diagnostics

Figure 4 separates the Shallow DQN run into four panels: episode return with a
20-episode moving average, the greedy validation trajectory against the 475.0
threshold, the mean Smooth L1 loss, and the ε schedule.  The validation panel
shows strong fluctuations while exploration is still active: Shallow first
crosses 400 at episode 50 (416.2), dips, then climbs from 431.6 at episode 375
to 500.0 at episodes 425, 450 and 475 before falling to 405.0 at episode 500.
Deep DQN stays at 500.0 from episode 375 through episode 500 (six consecutive
checkpoints), while Wide DQN reaches 500.0 at episodes 200, 225 and 250, dips,
and returns to 500.0 at episodes 425, 450 and 500.  This late-training
fluctuation — sometimes called catastrophic forgetting — is the reason the
pipeline saves and restores the best validation checkpoint instead of using the
final episode weights.

![Figure 4. Four-panel training diagnostics for Shallow DQN (episode return, validation trajectory, Smooth L1 loss and ε decay).](../../docs/assets/img/shallow_curves.png)

### 4.3 Policy visualisation and evaluation rollout

Policy maps visualise the greedy action `arg max_a Q(s, a)` across cart position
`x ∈ [−2.4, 2.4]` against pole angle `θ ∈ [−0.2095, 0.2095]` rad, with both
velocities fixed at zero.  Because velocities are held at zero, each map is one
slice of the four-dimensional policy; during a real episode the cart velocity
and pole angular velocity also influence the chosen action.  The three maps
(Figure 5) show distinct decision surfaces learned by the three architectures.

![Figure 5. Learned greedy policy maps with zero velocities: Shallow (left), Deep (middle), Wide (right).](../../docs/assets/img/shallow_policy.png)

In the recorded evaluation videos (Cell 18, 3 greedy evaluation episodes per
architecture, seeds 144–146) every episode returns 500.  The custom renderer
records 500 frames at 40 ms per frame (800×450).  Measuring the cart's cyan
headlight centroid across the 500 frames shows the qualitative behaviour
induced by the shaping term: Shallow starts centred (≈403 px at step 1), moves
smoothly to the left side of the track (≈171 px by step 500, about −2.2 units
from centre — inside the ±2.4 termination limit) and holds there with the pole
upright (`BALANCING`) through the end of the episode.  It thus settles beyond
the shaping's ±1.7 reversal point, showing that the shaping biases the learned
policy without strictly confining it to the target band; reporting the true
environment reward keeps the evaluation honest.  Deep moves to the right and
settles around ≈508 px (≈ +1.0 units); Wide stays close to the centre, ending
at ≈387 px (≈ −0.1 units).  The separate H.264 MP4 (600×400, 50 fps, 10 s)
shows a 500-step greedy rollout in the standard Gymnasium renderer from the
earlier verified checkpoint.  The two primary demos (the MP4 and the Shallow
GIF) are on the live showcase alongside the Deep and Wide GIFs; for fast page
opening the showcase plays lightweight H.264 previews of the GIFs on demand
while linking the byte-identical original GIF files for download.

| Step | Shallow x (px) | Deep x (px) | Wide x (px) |
|---:|---:|---:|---:|
| 1 | 403.0 | 403.0 | 403.0 |
| 26 | 392.0 | 398.0 | 397.0 |
| 51 | 358.8 | 444.0 | 398.8 |
| 101 | 283.0 | 502.8 | 390.8 |
| 151 | 242.8 | 513.0 | 388.0 |
| 201 | 222.8 | 508.8 | 385.8 |
| 251 | 207.0 | 505.0 | 390.0 |
| 301 | 197.8 | 506.8 | 384.8 |
| 351 | 189.0 | 509.0 | 383.8 |
| 401 | 182.8 | 507.8 | 389.0 |
| 451 | 176.8 | 507.0 | 389.0 |
| 500 | 171.0 | 508.0 | 386.8 |

## 5. Analysis

### 5.1 Hyperparameter effects (Cell 11 and Cell 20)

A systematic sweep of 27 configurations was run for 200 episodes each, varying
the learning rate over {1e-2, 1e-3, 1e-4}, the hidden dimension over
{64, 128, 256} and the replay buffer capacity over {1,000, 10,000, 50,000}.
The sweep used its own configuration (200 episodes, `epsilon_decay = 200.0`,
`target_update_freq = 1000`, `val_freq = 50`, seed 144) and is separate from the
500-episode canonical Cell 12 run.  Figures 6 and 7 show the best validation
reward as a surface over learning rate and hidden dimension for each buffer
capacity, and as marginal effects along each axis.  Table 4 lists the full
sweep; Table 5 aggregates the runs.

| Learning rate | Runs | Mean best val. | Mean final avg. | Runs at 500 | Stable runs | Stable episode(s) |
|---|---:|---:|---:|---:|---:|---|
| 1e-4 | 9 | 498.93 | 195.16 | 6 | 7 | 182, 179, 186, 184, 198, 199, 182 |
| 0.001 | 9 | 345.09 | 98.72 | 2 | 0 | — |
| 0.01 | 9 | 211.11 | 68.47 | 1 | 0 | — |

| Hidden dimension | Runs | Mean best val. | Mean final avg. | Runs at 500 | Stable runs | Stable episode(s) |
|---|---:|---:|---:|---:|---:|---|
| 64 | 9 | 381.51 | 135.30 | 5 | 3 | 182, 179, 186 |
| 128 | 9 | 319.62 | 117.32 | 2 | 3 | 184, 198, 199 |
| 256 | 9 | 353.99 | 109.73 | 2 | 1 | 182 |

| Buffer capacity | Runs | Mean best val. | Mean final avg. | Runs at 500 | Stable runs | Stable episode(s) |
|---|---:|---:|---:|---:|---:|---|
| 1,000 | 9 | 423.11 | 121.53 | 3 | 3 | 182, 184, 182 |
| 10,000 | 9 | 315.89 | 120.77 | 3 | 2 | 179, 198 |
| 50,000 | 9 | 316.12 | 120.05 | 3 | 2 | 186, 199 |

**Learning-rate dominance.**  Mean best validation rises from 211.11 at
`lr = 1e-2` to 345.09 at `1e-3` and 498.93 at `1e-4`.  All seven runs that meet
the stable-convergence criterion (20 consecutive episodes with a mean return
above 195) use `lr = 1e-4`.  At `lr = 1e-2` only one of nine runs (Experiment 7,
hidden 256, buffer 1,000) reaches a single 500.0 validation checkpoint; it never
converges stably and ends with a final 20-episode average of 79.60.

**Ties and the automatic arg-max.**  Nine runs reach a best validation reward of
500.0: Experiments 7, 11, 12, 19, 20, 21, 22, 24 and 26.  The notebook's
`best_configuration = max(..., key=best_val)` returns Experiment 7
(`lr = 1e-2`, `hidden = 256`, `buffer = 1000`) because it is the first of those
ties.  That automatic pick is a tie-break artefact, not a robust
recommendation: Experiment 7 has no stable convergence.  Among the runs that do
pass the stable-convergence criterion, **Experiment 20** (`lr = 1e-4`,
`hidden = 64`, `buffer = 10,000`, best validation 500.0, final average 223.15)
converges fastest, reaching stability at episode **179**.  **Experiment 19**
(`lr = 1e-4`, `hidden = 64`, `buffer = 1,000`) has the highest final 20-episode
average in the sweep (240.05, stable at episode 182).

**Network size.**  Within `lr = 1e-4`, the 64-unit networks pass the
stable-convergence test fastest (episodes 179, 182 and 186), while 128-unit
networks reach stability at episodes 184, 198 and 199, and the 256-unit
networks reach it only once (episode 182, Experiment 25).  Across all learning
rates, mean best validation by hidden size is 381.51 (64), 319.62 (128) and
353.99 (256).  Larger hidden layers are not automatically better on a
four-dimensional state; they must be paid for in additional samples.

**Buffer capacity.**  The 10,000 and 50,000 buffers produce identical results
for all six `lr = 1e-2` and `lr = 1e-3` configurations (6/9
pairs), because those runs collect fewer than 10,000 transitions before the
200-episode budget ends, so the larger buffer never evicts anything the smaller
buffer would have lost.  The two capacities diverge for the three `lr = 1e-4`
configurations, which survive long enough to exceed 10,000 stored transitions.
Mean best validation by buffer is 423.11 (1,000), 315.89 (10,000) and 316.12
(50,000); the high 1,000-buffer mean is driven by the three `lr = 1e-4` runs,
and the canonical long run uses 50,000 to keep early experiences available.

![Figure 6. Best validation reward heatmaps across learning rate and hidden dimension for each buffer capacity.](../../docs/assets/img/sweep_heatmaps.png)

![Figure 7. Marginal effects of learning rate, hidden dimension and buffer capacity on best validation reward.](../../docs/assets/img/sweep_marginals.png)

### 5.2 Architecture comparison and the exploration trade-off

For a four-dimensional continuous state space, all three architectures reach
the 500-step ceiling at their best validation checkpoint, so the validation
criterion alone does not separate them.  The notebook's deterministic selection
returns Shallow (17,410 parameters) because it is first among three tied
candidates.  Looking at the rest of the evidence gives a more complete picture:
Deep (42,562 parameters) is the only architecture whose final 20-episode
training average reaches 500.0 with the best validation held at 500.0 across the
last six checkpoints; Wide is by far the smallest (3,586 parameters) and reaches
500.0 at six checkpoints despite a mid-training dip; Shallow reaches 500.0 at
three checkpoints and finishes at a final 20-episode average of 198.6 after its
validation dips to 405.0 at episode 500.  The saved best checkpoints, not the
final weights, are what achieve the 500.00 evaluation mean for all three.

Figure 8 overlays the exponential decay of ε (decay constant 150) against
Shallow DQN's logged validation reward.  Early episodes, while ε is still high
(ε ≈ 0.72 at episode 50 and ≈ 0.52 at episode 100), collect diverse transitions.
As ε falls below roughly 0.2 around episode 250, the validation reward becomes
increasingly capable of reaching the ceiling, hitting 500.0 at episodes 425,
450 and 475.  The final checkpoint at episode 500 (ε ≈ 0.046) falls to 405.0,
illustrating late-training drift when almost no exploration remains.  This is
the failure mode that best-checkpoint selection, the Double DQN target rule
and the 50,000-transition buffer are designed to counter.

![Figure 8. Shallow DQN greedy validation reward against the exponential ε schedule (Cell 12 log, decay 150).](../../docs/assets/img/exploration_vs_validation.png)

## 6. Discussion

### 6.1 Challenges and solutions

**Catastrophic forgetting in late training.**  Both Shallow DQN and Wide DQN
solved the task mid-training and later degraded (Shallow's validation fell to
405.0 at episode 500; Wide dipped to 159.2 at episode 325).  Best-checkpoint
saving (`*_best_cartpole_dqn.pth`), the Double DQN target decoupling, and the
50,000-transition buffer address this instability in complementary ways: the
checkpoint preserves the best policy, the decoupled target slows the propagation
of overestimated values, and the larger buffer keeps old states available for
resampling.

**Unconstrained cart drift.**  Without reward shaping, standard CartPole-v1
permits policies that drift slowly towards ±2.4 and finish 500 steps near the
edge of the track.  The Markovian velocity and angle terms bias the learned
policy toward smooth horizontal control while keeping the pole upright, which
is visible in the recorded rollouts: Shallow transits once to the left and holds
there (ending near −2.2 units — beyond the shaping's ±1.7 reversal point but
inside the ±2.4 termination limit), Deep settles on the right, and Wide stays
near the centre, with no oscillation across the centre.

**Truncation versus termination.**  Masking only physical `terminated` flags
prevents the agent from zeroing the future bootstrapped value at the 500-step
time limit.  The distinction is small in code but material in effect: the time
limit is an artefact of the harness, not a property of the task.

**Hyperparameter sensitivity.**  The sweep shows that the learning rate decides
whether the agent learns at all, while buffer capacity only matters once a run
lasts long enough to fill it.  The canonical Cell 12 run resolves the sweep's
instabilities by choosing `lr = 3e-4`, a 50,000 buffer, slower ε decay (150) and
more frequent validation (every 25 episodes).

### 6.2 Cognitive and neural parallels

The components of the algorithm map onto mechanisms studied in computational
cognitive neuroscience (Table 6).  Taken together, the rows describe a single
loop: a dopaminergic prediction error trains cached action values, those values
are replayed offline to consolidate them, and prefrontal and orbitofrontal
circuits compare and commit to them before the behaviour becomes habitual.

| DQN mechanism | Cognitive / neural parallel | Mechanistic correspondence |
|---|---|---|
| 1. TD error δ = y − Q(s, a) | Midbrain dopamine firing | Phasic firing of VTA/SNc dopamine neurons encodes reward prediction errors rather than raw reward magnitude, with bursts for unexpected rewards and dips for omitted ones. |
| 2. Experience replay | Hippocampal replay and consolidation | Random mini-batch sampling from the replay buffer breaks temporal correlations and mirrors hippocampal sharp-wave ripple reactivation of waking experience during sleep, including reverse replay of behaviour sequences in the awake state. |
| 3. ε-greedy decay | Prefrontal curiosity versus habit formation | A high initial ε models prefrontal-driven curiosity and uncertainty exploration; the decaying schedule mirrors the shift towards confident, automated exploitation as control passes to the dorsal striatum. |
| 4. arg max_a Q(s, a) | Orbitofrontal cortex (OFC) | Evaluating and comparing expected action values parallels OFC neurons that encode the expected subjective value of the available options before a choice is executed. |
| 5. Model-free Q-learning | Basal ganglia versus prefrontal cortex | The agent learns state-action values directly from experience, without an internal physics model, analogous to model-free habitual control in the dorsal striatum as opposed to model-based forward planning in the prefrontal cortex. |

### 6.3 Limitations and future work

Three extensions follow from the results.  Sampling proportional to the absolute
TD error, as in prioritised experience replay, would focus learning on
surprising, high-error transitions and preserve rare recovery states that
uniform sampling visits too seldom.  Soft Polyak averaging, blending the target
weights as θ⁻ ← τθ + (1 − τ)θ⁻ at every step, can reduce the variance that
periodic hard copies every 500 steps introduce.  Finally, every canonical
result in this report derives from a single training seed (144, with a fixed
validation seed 10,000 and a 3-episode final evaluation); evaluating all three
architectures across five or more random seeds, and on a larger held-out test
set, would separate true architectural gains from single-seed variance and would
put confidence intervals on the differences that Table 3 currently reports as
point estimates.  A direct comparison of potential-based shaping (which
preserves the optimal policy) against the Markovian motion shaping used here
would also clarify how much of the smooth transit behaviour comes from the
shaping term itself.

## 7. Conclusion

This project solves CartPole-v1 with a PyTorch Double DQN pipeline built from a
50,000-transition circular replay buffer, a Smooth L1 loss, gradient clipping,
Markovian reward shaping for smooth cart motion and upright pole stability, and
a strict 20-episode greedy validation split.  Shallow DQN (17,410 parameters),
Deep DQN (42,562 parameters) and Wide DQN (3,586 parameters) all reached a best
validation reward of 500.0 and a 500.00 best-checkpoint evaluation average;
the notebook selects Shallow by tie-break.  The saved agents hold the pole
upright across the full 500-step horizon, and the recorded GIFs show the
smooth, shaped transit behaviour.  The sweep adds a second, more general result:
for a task this small, the learning rate decides whether the agent learns at
all, network size beyond what the task requires provides no automatic benefit,
and replay memory saturates below the largest buffer tested for shorter runs.

The work is reproducible from a single notebook, `Project_Cognetive.ipynb`,
which holds the Double DQN agent, the Markovian shaping, the tuned
`TrainingConfig` (seed 144, validation seed 10,000) and all recorded outputs.
When executed, the notebook writes the best checkpoints and final weights
(`results/shallow_best_cartpole_dqn.pth`, `results/wide_best_cartpole_dqn.pth`,
`results/deep_best_cartpole_dqn.pth` and the matching `*_cartpole_dqn.pth`
files), the per-run logs (`results/*_training_history.csv`) and the sweep
summary (`results/hyperparameter_sweep/hyperparameter_sweep_summary.csv`) under
`results/`.  Those runtime files are not part of this repository snapshot; the
committed mirrors under `artifacts/latest/` and `docs/assets/` contain the
recorded plots, policy heatmaps, rendered demo GIFs, parsed results JSON and
this report, and the full notebook with all 16 image outputs is committed
unchanged.

## Appendix A. Full hyperparameter sweep (27 runs, 200 episodes each)

| Exp | LR | Hidden | Buffer | Best val. | Final 20-ep avg. | First >195 | First ≥475 | Stable >195 |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 0.01 | 64 | 1,000 | 170.30 | 47.75 | 164 | None | None |
| 2 | 0.01 | 64 | 10,000 | 151.65 | 58.70 | 196 | None | None |
| 3 | 0.01 | 64 | 50,000 | 151.65 | 58.70 | 196 | None | None |
| 4 | 0.01 | 128 | 1,000 | 469.95 | 62.90 | None | None | None |
| 5 | 0.01 | 128 | 10,000 | 109.35 | 91.75 | None | None | None |
| 6 | 0.01 | 128 | 50,000 | 109.35 | 91.75 | None | None | None |
| 7 | 0.01 | 256 | 1,000 | 500.00 | 79.60 | 141 | None | None |
| 8 | 0.01 | 256 | 10,000 | 118.85 | 62.55 | 144 | None | None |
| 9 | 0.01 | 256 | 50,000 | 118.85 | 62.55 | 144 | None | None |
| 10 | 0.001 | 64 | 1,000 | 460.00 | 142.85 | 143 | None | None |
| 11 | 0.001 | 64 | 10,000 | 500.00 | 117.35 | 183 | None | None |
| 12 | 0.001 | 64 | 50,000 | 500.00 | 117.35 | 183 | None | None |
| 13 | 0.001 | 128 | 1,000 | 214.90 | 87.65 | None | None | None |
| 14 | 0.001 | 128 | 10,000 | 238.45 | 72.00 | None | None | None |
| 15 | 0.001 | 128 | 50,000 | 238.45 | 72.00 | None | None | None |
| 16 | 0.001 | 256 | 1,000 | 496.90 | 86.20 | 186 | None | None |
| 17 | 0.001 | 256 | 10,000 | 228.55 | 96.55 | 173 | None | None |
| 18 | 0.001 | 256 | 50,000 | 228.55 | 96.55 | 173 | None | None |
| 19 | 1e-4 | 64 | 1,000 | 500.00 | 240.05 | 127 | 198 | 182 |
| 20 | 1e-4 | 64 | 10,000 | 500.00 | 223.15 | 141 | 178 | 179 |
| 21 | 1e-4 | 64 | 50,000 | 500.00 | 211.80 | 141 | 195 | 186 |
| 22 | 1e-4 | 128 | 1,000 | 500.00 | 172.30 | 150 | None | 184 |
| 23 | 1e-4 | 128 | 10,000 | 496.15 | 208.40 | 135 | 182 | 198 |
| 24 | 1e-4 | 128 | 50,000 | 500.00 | 197.10 | 135 | None | 199 |
| 25 | 1e-4 | 256 | 1,000 | 495.95 | 174.50 | 161 | None | 182 |
| 26 | 1e-4 | 256 | 10,000 | 500.00 | 156.45 | 141 | 190 | None |
| 27 | 1e-4 | 256 | 50,000 | 498.25 | 172.65 | 141 | None | None |

## Appendix B. Recorded demo trajectories (cart x position, pixels)

Screen centre = 400 px; 105 px = 1 cart-position unit.  The custom renderer is
800×450 with 500 frames at 40 ms each.

| Step | Shallow x (px) | Deep x (px) | Wide x (px) |
|---:|---:|---:|---:|
| 1 | 403.0 | 403.0 | 403.0 |
| 26 | 392.0 | 398.0 | 397.0 |
| 51 | 358.8 | 444.0 | 398.8 |
| 101 | 283.0 | 502.8 | 390.8 |
| 151 | 242.8 | 513.0 | 388.0 |
| 201 | 222.8 | 508.8 | 385.8 |
| 251 | 207.0 | 505.0 | 390.0 |
| 301 | 197.8 | 506.8 | 384.8 |
| 351 | 189.0 | 509.0 | 383.8 |
| 401 | 182.8 | 507.8 | 389.0 |
| 451 | 176.8 | 507.0 | 389.0 |
| 500 | 171.0 | 508.0 | 386.8 |

## Appendix C. Accuracy notes relative to the earlier draft

1. The attached PDF draft cited numbers from an earlier run (e.g. Wide 479.1,
   Deep 251.4, different final averages and sweep table).  This report uses the
   recorded outputs of `Project_Cognetive.ipynb` (Cells 11, 12 and 18).
2. The draft claimed that `1e-2` runs had best validation rewards between 12.65
   and 93.90 and that 64-unit networks converged at episodes 170–173.  The
   recorded sweep shows `1e-2` best validation rewards of 109.35–500.0 and the
   fastest stable convergence at episode 179 (Experiment 20, `lr = 1e-4`,
   `hidden = 64`, `buffer = 10,000`).
3. The cell 22 markdown in the notebook still contains placeholders for the
   Cell 12 results and states stable convergence "by episode 173" for
   `lr = 1e-4, hidden = 64, buffer = 10,000`; the recorded value for that run is
   episode 179.  The placeholders are filled here with 500.0 / 198.6 (Shallow),
   500.0 / 500.0 (Wide), 500.0 / 500.0 (Deep), and the selection tie-break is
   explained explicitly.
4. The notebook's Cell 21 figure hard-codes an earlier validation sequence and
   uses ε decay 200; Figure 8 replaces it with a plot generated directly from
   the Cell 12 Shallow log and the actual decay constant 150.
