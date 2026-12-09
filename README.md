<div align="center">

# 🕹️ The Curious CartPole

### A complete, verified Deep Q-Network that masters **CartPole-v1**

[![tests](https://github.com/drantonhanna2005-beep/the-curious-cartpole/actions/workflows/tests.yml/badge.svg)](https://github.com/drantonhanna2005-beep/the-curious-cartpole/actions/workflows/tests.yml)
[![Python](https://img.shields.io/badge/Python-3.13-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.x-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![Gymnasium](https://img.shields.io/badge/Gymnasium-CartPole--v1-0B6E4F)](https://gymnasium.farama.org/)
[![Tests](https://img.shields.io/badge/tests-86%2F86%20passed-brightgreen)](#-verification)
[![Held-out](https://img.shields.io/badge/held--out%20return-500.0%20%C2%B1%200.0-059669)](#-results)
[![License](https://img.shields.io/badge/license-MIT-blue)](LICENSE)

**Computational Cognitive Science · Fall 2026 · Prof. Alaa E. Abdel-Hakim**

[🔴 Live showcase](https://drantonhanna2005-beep.github.io/the-curious-cartpole/) · [📊 Final report](artifacts/final_verified/REPORT.md) · [🧪 Tests](#-verification) · [🚀 Quickstart](#-quickstart)

</div>

---

<div align="center">

![The trained agent balancing the pole for a full 500 steps](artifacts/final_verified/cartpole_demo.gif)

*Greedy rollout from reset seed 900 — the agent balances the pole for the full 500-step horizon.*

▶ **[Higher-quality MP4](artifacts/final_verified/cartpole_demo.mp4)** · 🎬 [Watch it embedded on the live showcase](https://drantonhanna2005-beep.github.io/the-curious-cartpole/)

</div>

---

## 📌 Results at a glance

| Metric | Value |
|---|---|
| **Held-out return (30 unseen episodes)** | **500.0 ± 0.0** |
| **Perfect episodes (500/500)** | **30 / 30** |
| Internal test (20 unseen seeds) | **500.0 ± 0.0**, 20/20 perfect |
| Best validation (greedy, episode 250) | **500.0** |
| Network | `4 → 128 → ReLU → 128 → ReLU → 2` (17,410 params) |
| Random-agent baseline | ≈ 20.9 |
| Training time (CPU) | ≈ 87 s |
| Test status | ✅ **Solved** (threshold = 475) |

> A random policy dies after ~21 steps. The published agent survives the full 500-step cap on **every** held-out episode, with zero variance across seeds.

---

## 🎨 Live showcase (browser / GitHub Pages)

The whole project is rendered as a single, self-contained interactive page:

**[➡️ Open the live showcase](https://drantonhanna2005-beep.github.io/the-curious-cartpole/)**  
(source: [`docs/index.html`](docs/index.html))

It contains the animated hero, KPI cards, training curves, policy map, live GIF,
hyperparameter heatmap, architecture comparison, verification panel and a
cognitive-science section — all images embedded, so it works offline and on
GitHub Pages with **no build step**.

Enable Pages: **Settings → Pages → Source: `main` / folder `/docs`** →
the site goes live at `https://<username>.github.io/<repo>/`.

---

## 🧠 What is this?

CartPole-v1 is the classic inverted-pendulum control task:

- **State (4 continuous values):** cart position, cart velocity, pole angle, pole angular velocity
- **Actions:** `0` = push left, `1` = push right
- **Reward:** `+1` per step the pole stays upright
- **Episode end:** pole falls, cart leaves the track, or the **500-step** time limit (truncation)

The agent is a **model-free Deep Q-Network** trained with:

- 🧪 **Experience replay** (capacity 10,000)
- 🎯 **Frozen target network** (hard update every 10 episodes)
- 📐 **Bellman TD target** `y = r + γ·maxₐ' Q_target(s',a')·(1 − done)`
- 🌫️ **ε-greedy exploration** annealed 1.0 → 0.01
- ✂️ **Gradient clipping** + Adam

### Critical correctness detail: truncation ≠ termination

The replay buffer stores `done = terminated` **only**. The 500-step time-limit
truncation is *not* a terminal state, so the value bootstrap is preserved across
the cap. This is enforced in `train_dqn.py` and covered by a regression test.

```mermaid
flowchart LR
    E[Environment<br/>CartPole-v1] --> B[Replay Buffer<br/>10,000 transitions]
    B --> S[Sample batch<br/>64 transitions]
    S --> Q[Online Q-network<br/>4→128→128→2]
    S --> T[Frozen target Q-network]
    Q --> L[Bellman TD loss]
    T --> L
    L --> O[Adam + grad clipping]
    O --> Q
    T -. hard update every 10 eps .-> Q
```

---

## 🗂️ Repository layout

```
.
├── run_project.py              # End-to-end Stages 1–5 (train, evaluate, plots, report)
├── train_dqn.py                # Training loop + save/load (integrates team modules)
├── dqn.py                      # Q-network + ε-greedy action selection
├── replay_buffer.py            # Circular experience replay buffer
├── train_batch.py              # Bellman target + one optimization step
├── target_validation.py        # Target networks, greedy validation, model selection
├── build_site.py               # Builds the self-contained docs/index.html showcase
├── seed_search.py              # Deterministic seed/config search utility
├── stage5_sweep_fast.py        # Fast hyperparameter sweep + heatmap
├── test_*.py                   # 59 unit / integration tests
├── requirements.txt
├── docs/
│   └── index.html              # GitHub-Pages-ready interactive showcase
├── artifacts/
│   └── final_verified/         # ⭐ canonical solved run (model, plots, GIF, report)
├── Abdullah_Stage4/            # Stage 4 package (visualization, executed notebook)
└── Anton_Architecture_Comparison/  # Stage 5 package (3 architectures, notebook, tests)
```

---

## 🚀 Quickstart

```bash
git clone https://github.com/<your-username>/the-curious-cartpole.git
cd the-curious-cartpole

python -m venv .venv
# Windows:  .venv\Scripts\activate
# Linux/macOS: source .venv/bin/activate

python -m pip install -r requirements.txt
```

### Reproduce the published solved run

```bash
python run_project.py \
  --episodes 500 --seed 42 --lr 0.01 --hidden-dim 128 \
  --epsilon-decay 200 --val-interval 50 \
  --out artifacts/final_verified --skip-sweep
```

This writes the model, training curves, policy map, demo GIF, held-out CSV,
`summary.json` and `REPORT.md` into `artifacts/final_verified/`.

### Run the full Stage 1–5 pipeline (including the hyperparameter sweep)

```bash
python run_project.py --out artifacts/project_run
```

### Rebuild the browser showcase

```bash
python build_site.py        # writes docs/index.html
```

---

## 🧪 Verification

```bash
# Core modules: replay buffer, DQN, Bellman step, target/validation, integration
python -m pytest test_replay_buffer.py test_dqn.py test_train_batch.py \
                 test_target_validation.py test_integration.py -q

# Architecture comparison package
python -m pytest Anton_Architecture_Comparison/test_architectures.py -q
```

| Suite | Owner | Tests | Result |
|---|---|---:|---|
| Replay buffer | Tarek | 25 | ✅ PASS |
| DQN network & ε-greedy | Mina | 12 | ✅ PASS |
| Bellman target & optimization | Miran | 4 | ✅ PASS |
| Target network & validation | Ali | 13 | ✅ PASS |
| End-to-end integration | this build | 5 | ✅ PASS |
| Architecture comparison | Anton | 27 | ✅ PASS |
| **Total** | | **86** | ✅ **ALL PASS** |

Both notebooks (`Abdullah_Stage4`, `Anton_Stage5_Architecture`) execute with
**0 errors** under `nbclient`, and the saved checkpoints were independently
re-evaluated on unseen seeds.

### Audit findings fixed in this build

- **Missing `target_validation.py`** — implemented; 13 tests now pass.
- **RNG leak in greedy evaluation** — `DQN.act(ε=0)` no longer draws random numbers, so validation cannot perturb the training trajectory.
- **Stray checkpoint when `checkpoint_path=None`** — best weights stay in memory instead of writing a stale `best_cartpole_dqn.pth`.
- **Truncation treated as termination** — the pipeline stores `done = terminated` only.
- **Validation/test leakage** — validation uses seeds `10000+`, test uses unseen `20000+` / `30000+`.

---

## 📊 Results

### Training dynamics

![Training curves: reward, greedy validation, TD loss, epsilon schedule](artifacts/final_verified/training_curves.png)

- Training reward stays noisy because ε is still ≈ 0.11 at the end — that is expected.
- **Greedy validation** (ε = 0, fixed seeds) spikes to **500** at episode 250 and again at 499.
- TD loss is stable on a log scale; the target network keeps bootstrapping bounded.

### Greedy policy slice

![Policy map over cart position × pole angle](artifacts/final_verified/policy_map.png)

Cart position × pole angle with both velocities fixed at zero. The decision
boundary is a diagonal: the agent pushes in the direction that will bring the
pole back toward vertical.

### Stage 5.1 — hyperparameter sweep

![Hyperparameter heatmap](artifacts/final_verified/stage5_hyperparameter_heatmap.png)

Fast verification sweep (60 episodes per point, seed 43). It shows the expected
shape: too-small learning rates barely learn, and capacity helps once the
learning rate is sane. The **final agent is the separate 500-episode run** above.

### Stage 5.2 — architecture comparison

![Architecture learning curves](Anton_Architecture_Comparison/artifacts/architecture_learning_curves.png)

![Architecture summary comparison](Anton_Architecture_Comparison/artifacts/architecture_summary_comparison.png)

| Architecture | Layers | Params | Final eval (Seed Mean ± Std) | Best val |
|---|---|---:|---:|---:|
| Shallow | 4 → 128 → 128 → 2 | 17,410 | 309.15 ± 139.43 | 302.07 |
| **Deep** | 4 → 256 → 128 → 64 → 2 | 42,562 | **499.78 ± 0.31** | **500.00** |
| Wide | 4 → 512 → 2 | 3,586 | 372.10 ± 122.50 | 402.17 |

Deep wins on final performance and cross-seed stability; Wide is cheapest but less consistent across seeds.
Independent re-evaluation of the validation-selected checkpoints on **10 unseen episodes (seeds 30000–30009)**:
Deep (seed 42) **500.0 (10/10)**, Wide (seed 123) **500.0 (10/10)**, Shallow (seed 123) **500.0 (10/10)**.

### Stage 4 — Abdullah's visualization package

![Abdullah training curves](Abdullah_Stage4/artifacts/training_curves.png)

![Abdullah policy](Abdullah_Stage4/artifacts/policy.png)

Reproduced exactly: **490.6 / 500** mean over 30 episodes, **29/30** perfect, demo GIF **500/500**.

---

## 🔬 Cognitive-science connections

| DQN mechanism | Cognitive analogue |
|---|---|
| TD error `δ = y − Q(s,a)` | Phasic dopamine prediction error (basal ganglia) |
| Experience replay | Hippocampal replay / memory consolidation during rest |
| ε-greedy annealing | Curiosity-driven exploration vs. habitual exploitation |
| Q-values | Expected outcome value represented in orbitofrontal cortex |
| Model-free control | Cached habitual policy (dorsal striatum) |
| Deeper hierarchy | Compositional, abstract state features (prefrontal cortex) |

---

## 🧾 Reproducibility notes

- `numpy`, `torch`, the replay buffer and every environment reset are seeded.
- Greedy validation (`ε = 0`) draws **no** random numbers.
- CPU BLAS is pinned to one thread (`torch.set_num_threads(1)`) for bit-for-bit repeatability.
- Save/load round-trip is **bit-exact**: same weights, same outputs, same held-out returns.
- Model selection never sees test data.

---

## 👥 Team

| Member | Contribution |
|---|---|
| **Mina Amjad** | DQN network & ε-greedy action selection |
| **Tarek** | Experience replay buffer |
| **Miran Nageh** | Bellman target & optimization step |
| **Ali** | Target network & greedy validation |
| **Abdullah** | Visualization & policy analysis (Stage 4) |
| **Anton Hanna** | Architecture comparison (Stage 5), integration, verification |

---

## 🌍 نظرة سريعة بالعربية

> **The Curious CartPole** مشروع شبكة عصبية عميقة (DQN) تتعلّم موازنة العمود
> في بيئة `CartPole-v1`. النموذج المُسلَّم يحقّق **500/500** على **30 حلقة اختبار
> غير مرئية** بدون أي انحراف، واجتازت **86/86** اختبارًا. الصفحة التفاعلية
> `docs/index.html` تعرض كل الرسوم والـ GIF والتقارير في المتصفح مباشرة.

---

## 📜 License

Released under the [MIT License](LICENSE) © 2026 Anton Hanna.
