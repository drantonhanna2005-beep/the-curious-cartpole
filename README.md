<div align="center">

# 🕹️ The Curious CartPole

### Double Deep Q-Network + Markovian reward shaping that masters **CartPole-v1**

[![tests](https://github.com/drantonhanna2005-beep/the-curious-cartpole/actions/workflows/tests.yml/badge.svg)](https://github.com/drantonhanna2005-beep/the-curious-cartpole/actions/workflows/tests.yml)
[![Python](https://img.shields.io/badge/Python-3.13-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.x-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![Gymnasium](https://img.shields.io/badge/Gymnasium-CartPole--v1-0B6E4F)](https://gymnasium.farama.org/)
[![Tests](https://img.shields.io/badge/tests-86%2F86%20passed-brightgreen)](#-verification)
[![Best validation](https://img.shields.io/badge/best%20validation-500.0%20%C2%B7%20all%203-059669)](#-latest-canonical-results-notebook)
[![Evaluation](https://img.shields.io/badge/best--checkpoint%20eval-500.00-2563eb)](#-latest-canonical-results-notebook)
[![Notebook outputs](https://img.shields.io/badge/notebook%20outputs-16%2F16%20verified-4f46e5)](#-verification)
[![License](https://img.shields.io/badge/license-MIT-blue)](LICENSE)

**Computational Cognitive Science · Fall 2026 · Prof. Alaa E. Abdel-Hakim**

[🔴 Live showcase](https://drantonhanna2005-beep.github.io/the-curious-cartpole/) · [📄 Corrected report (PDF)](docs/assets/CartPole_DDQN_Report.pdf) · [📓 Notebook](Project_Cognetive.ipynb) · [🧪 Tests](#-verification) · [🚀 Quickstart](#-quickstart)

</div>

---

## 🆕 Latest update — Double DQN + Reward Shaping (canonical notebook run)

The latest version of the project lives in [`Project_Cognetive.ipynb`](Project_Cognetive.ipynb) (23 cells: 22 code + 1 Markdown report cell, 16 embedded image/GIF outputs). The notebook is preserved unchanged; its raw outputs were extracted to [`Project_Cognetive_extracted/`](Project_Cognetive_extracted/) and hash-verified 16/16 against the notebook.

### The two required demos

<div align="center">

**Demo 1 — H.264 MP4** · 600×400 · 50 fps · 10 s · 500-step greedy rollout

[![MP4 demo — poster frame at step 250](artifacts/latest/mp4_demo_poster.png)](docs/assets/video/cartpole_demo.mp4)

**[▶ Watch the MP4](docs/assets/video/cartpole_demo.mp4)** · standalone file: `docs/assets/video/cartpole_demo.mp4` (103,183 bytes) · also `artifacts/latest/cartpole_demo.mp4` and `artifacts/final_verified/cartpole_demo.mp4`

**Demo 2 — Shallow DQN evaluation GIF** · 800×450 · 500 frames × 40 ms · `BALANCING` through step 500

![Shallow DQN evaluation GIF](docs/assets/video/shallow_cartpole_demo.gif)

</div>

Both required demos are directly available on `docs/index.html`, alongside the Deep and Wide demos. To keep the page fast to open, the heavy recorded GIFs (7.1–7.3 MB each) are played as lightweight 1:1 H.264 previews (≈135–148 KB, same 500 frames at 25 fps / 800×450 / 20 s, generated at build time) that load only when visible, while the byte-identical original files stay committed under `docs/assets/video/` and `artifacts/latest/` and are linked for download.

**Offline single-file copy:** [`docs/The_Curious_CartPole_Offline.html`](docs/The_Curious_CartPole_Offline.html) (≈5.7 MB) is one self-contained HTML file — download it, double-click it, and every page, chart, table, code cell, demo video and the corrected PDF report works with **no internet connection**. The live web page also has a **Download offline HTML** button in the header.

### What changed

| Cell | Change | Details |
|---|---|---|
| **Cell 6** — `train_batch` | Vanilla DQN → **Double DQN** | Online network selects `best_actions = q_network(next_states).argmax(dim=1, keepdim=True)`; target network evaluates `target_network(next_states).gather(1, best_actions)`. Smooth L1 loss, Adam, gradient clipping at 1.0. |
| **Cell 9** — `train_episode` | **Markovian reward shaping** | Shaped reward from the **next state** `s′`: `r_shaped = r − 0.12·|ẋ − v_target| − 0.35·|θ| − 0.05·|θ̇|`, `v_target = 0.85·d`, with `d = −1` if `x > 1.7`, `+1` if `x < −1.7`, else `+1` if `ẋ ≥ 0` else `−1`. The shaped reward is stored in the replay buffer; every reported training, validation and evaluation return uses the **true unshaped environment reward**. `TrainingConfig` defaults in Cell 9 remain `lr=5e-4, buffer_capacity=10000, epsilon_decay=200.0, target_update_freq=1000, val_freq=50`. |
| **Cell 12** — canonical config | **New tuned configuration** | `episodes=500`, `lr 1e-4 → 3e-4`, `buffer_capacity 10,000 → 50,000`, `epsilon_decay 200.0 → 150.0`, `target_update_freq 1000 → 500` (environment steps), `val_freq 50 → 25`, `val_episodes=20`, `seed=144`, validation seeds 10000–10019. |

### Latest canonical results (notebook)

| Architecture | Class & layers | Params | Best validation | Checkpoints at 500 | Final 20-ep train avg | Best-checkpoint 3-ep greedy eval |
|---|---|---:|---:|---|---:|---|
| **Shallow** | `DQN` · 4 → 128 → ReLU → 128 → ReLU → 2 | 17,410 | **500.0** | 425, 450, 475 | **198.6** | **500.00** (500, 500, 500) |
| **Deep** | `DeepDQN` · 4 → 256 → ReLU → 128 → ReLU → 64 → ReLU → 2 | 42,562 | **500.0** | 375, 400, 425, 450, 475, 500 | **500.0** | **500.00** (500, 500, 500) |
| **Wide** | `WideDQN` · 4 → 512 → ReLU → 2 | 3,586 | **500.0** | 200, 225, 250, 425, 450, 500 | **500.0** | **500.00** (500, 500, 500) |

> **Selection rule.** Cell 18 computes `best_name = max(results, key=lambda k: results[k]["best_val_reward"])`. All three architectures tie at **500.0**, so Python returns the first key — **Shallow**. This is a deterministic tie-break, not architectural dominance. All three saved best checkpoints score **500.00** on the 3-episode greedy evaluation (seeds 144–146).

- **Random baseline (Cell 1, 10 seeded episodes, seed 144):** mean **25.90**, max 67.0, min 11.0, std 16.81.
- **Recorded GIF trajectories** (cyan cart-headlight x-position in pixels; centre 400 px, 105 px = 1 unit):
  - **Shallow:** 403 px → 171 px (≈ −2.18 units, left side) — smooth transit, then holds station. It settles beyond the shaping's ±1.7 reversal point but stays inside the ±2.4 termination limit.
  - **Deep:** 403 px → 508 px (≈ +1.03 units, right side), settling after step ≈100.
  - **Wide:** 403 px → 387 px (≈ −0.13 units), staying near the centre.
  - All three GIFs show `BALANCING` through step 500.

### Hyperparameter sweep (Cell 11 / Cell 20)

27 configurations × 200 episodes each: `lr ∈ {1e-2, 1e-3, 1e-4}` × `hidden ∈ {64, 128, 256}` × `buffer ∈ {1,000, 10,000, 50,000}`, seed 144, ε decay 200, target update 1000, validation every 50 episodes (20 episodes).

- **Learning rate dominates.** Mean best validation: `1e-2` → **211.11**, `1e-3` → **345.09**, `1e-4` → **498.93**. All **7** stable-convergence runs (20 consecutive episodes with mean > 195) use `lr = 1e-4`. At `1e-2` only 1 of 9 runs reaches a single 500.0 checkpoint.
- **Ties and automatic arg-max.** Nine runs reach best validation 500.0: Experiments **7, 11, 12, 19, 20, 21, 22, 24, 26**. `max(..., key=best_val)` returns **Experiment 7** (`lr=0.01, hidden=256, buffer=1000`) purely as the first tie; that run has no stable convergence and ends at a final average of 79.60.
- **Fastest stable convergence.** **Experiment 20** (`lr=1e-4, hidden=64, buffer=10,000`, best val 500.0, final avg 223.15) becomes stable at episode **179**. **Experiment 19** (`lr=1e-4, hidden=64, buffer=1,000`) has the highest final 20-episode average in the sweep (**240.05**, stable at episode 182).
- **Hidden size.** Within `lr=1e-4`, 64-unit networks pass the stability test at episodes 179, 182 and 186; 128-unit at 184, 198 and 199; 256-unit only once (182, Experiment 25). Mean best validation across all runs: 64 → **381.51**, 128 → **319.62**, 256 → **353.99**.
- **Buffer saturation.** 10,000 and 50,000 buffers give identical results for all six `1e-2`/`1e-3` configurations (6/9 pairs) because those runs collect fewer than 10,000 transitions in 200 episodes; they diverge only for the three `1e-4` runs. Mean best validation: 1,000 → **423.11**, 10,000 → **315.89**, 50,000 → **316.12**.

---

## 🎨 Live showcase (browser / GitHub Pages)

The whole project is rendered as a single lightweight interactive page (~125 KB HTML, down from 12.1 MB; every image, video and the PDF preview load lazily on demand):

**[➡️ Open the live showcase](https://drantonhanna2005-beep.github.io/the-curious-cartpole/)**  
(source: [`docs/index.html`](docs/index.html))

Tabs: **Overview · Training · Demo · Architectures · Sweep & Analysis · Code · Report · Verification · Cognitive Science · Reproduce**.

- The **MP4** plays directly; the three recorded **GIFs** are played as fast on-page H.264 previews (lazy, auto-paused off-screen) with the original GIFs linked for download from `docs/assets/video/`. Images use native lazy loading + async decoding with fixed dimensions (no layout shift), and the 1.1 MB PDF preview loads only after clicking **Load PDF preview**.
- **Offline download:** the header button **Download offline HTML** saves [`docs/The_Curious_CartPole_Offline.html`](docs/The_Curious_CartPole_Offline.html), a single self-contained file with all images, videos, posters, Markdown/JSON downloads and the corrected PDF embedded — it opens and plays with no network connection.
- Every number, table and code cell on the page is generated by [`build_site.py`](build_site.py) directly from the recorded outputs of `Project_Cognetive.ipynb` at build time.
- The **Report** tab previews and downloads the corrected A4 report (`docs/assets/CartPole_DDQN_Report.pdf`, 13 pages, 1.1 MB) and its Markdown source (`docs/assets/REPORT.md`). The original attached draft is preserved as `docs/assets/original_draft_superseded.pdf`.
- Enable Pages: **Settings → Pages → Source: `main` / folder `/docs`**.

---

## 🧾 Corrected report & accuracy notes

The attached draft PDF (`1_4978743617284737232_261217_001859.pdf`) supplied the structure and qualitative background (introduction, background, methodology, analysis, limitations, cognitive-neuroscience mapping), but its result tables came from an earlier run. The generated report **merges that structure with the latest notebook numbers and supersedes where they differ**:

| Item | Old draft / notebook leftover | Corrected value (recorded notebook outputs) |
|---|---|---|
| Cell 22 Shallow result placeholders | `[ضع القيمة الجديدة من Cell 12]`, `[القيمة]` | **500.0** best validation / **198.6** final 20-ep train avg |
| Cell 22 Wide placeholders | placeholders | **500.0** / **500.0** |
| Cell 22 Deep placeholders | placeholders | **500.0** / **500.0** |
| Draft architecture table | Wide 479.1, Deep 251.4, Deep eval 278.33 | All three **500.0** best val · **500.00** eval (500, 500, 500) |
| Draft sweep statement | 64-unit networks converged at episodes 170–173; `1e-2` best val 12.65–93.90 | Fastest stable convergence is **episode 179** (Experiment 20: `lr=1e-4, hidden=64, buffer=10,000`); `1e-2` best val ranges 109.35–500.0 |
| Cell 22 demo sentence | steps 1–480+ | Measured GIF frames: 500 frames, `BALANCING` through step **500**; Shallow ends ≈171 px (−2.18 units) |
| Cell 21 exploration plot | Hard-coded earlier validation list + ε decay 200 | Replaced by a plot generated from the Cell 12 Shallow log with decay **150**; legacy Cell 21 figure kept for provenance only |

The original notebook Markdown cell **Cell 22 is not edited** — the notebook file stays byte-for-byte as recorded. The corrections live in the generated report and site.

The original PDF is preserved unchanged at [`1_4978743617284737232_261217_001859.pdf`](1_4978743617284737232_261217_001859.pdf) and on the site as [`docs/assets/original_draft_superseded.pdf`](docs/assets/original_draft_superseded.pdf).

**Downloads:** [📄 Corrected PDF report](docs/assets/CartPole_DDQN_Report.pdf) · [📝 Corrected Markdown report](docs/assets/REPORT.md) · [🧮 Parsed notebook results JSON](docs/assets/notebook_results.json)

---

## 🧠 What is this?

CartPole-v1 is the classic inverted-pendulum control task:

- **State (4 continuous values):** cart position `x`, cart velocity `ẋ`, pole angle `θ`, pole angular velocity `θ̇`
- **Actions:** `0` = push left, `1` = push right
- **Reward:** `+1` per step the pole stays upright
- **Episode end:** pole falls beyond ±12° (±0.2095 rad), cart leaves ±2.4, or the **500-step** time limit (truncation); solved threshold 475.0

The canonical agent is a **model-free Double Deep Q-Network** trained with:

- 🧪 **Experience replay** — 50,000-transition circular NumPy buffer, batch 64
- 🎯 **Frozen target network** — hard update every **500 environment steps**
- 📐 **Double DQN target** — `y = r_shaped + γ·(1 − terminated)·Q_target(s′, arg max_{a′} Q_online(s′, a′))`, γ = 0.99
- 🧭 **Markovian reward shaping** — smooth horizontal motion + pole stability terms (Cell 9); true reward reported everywhere
- 🌫️ **ε-greedy exploration** — 1.0 → 0.01, exponential decay 150.0
- 🎓 **Adam (lr 3e-4) + Smooth L1 loss + gradient clipping (1.0)**
- ✅ **Greedy validation every 25 episodes** on 20 held-out seeds 10000–10019; best checkpoint saved and reloaded for evaluation

### Critical correctness detail: truncation ≠ termination

The replay buffer stores `done = terminated` **only**. The 500-step time-limit
truncation is *not* a terminal state, so value bootstrapping survives the cap.
This is enforced in the notebook's Cells 6 and 9 and in the tested repository modules (`train_dqn.py`), with regression tests.

```mermaid
flowchart LR
    E[Environment<br/>CartPole-v1] --> RS[Reward shaping<br/>Cell 9 · next state s′]
    RS --> B[Replay buffer<br/>50,000 transitions]
    B --> S[Sample batch<br/>64 transitions]
    S --> Q[Online Q-network<br/>arg max a′]
    S --> T[Target Q-network<br/>hard update / 500 env steps]
    Q --> D[Double DQN target<br/>Smooth L1 loss]
    T --> D
    D --> O[Adam + grad clipping]
    O --> Q
```

---

## 🗂️ Repository layout

```
.
├── Project_Cognetive.ipynb          # ⭐ canonical latest notebook (23 cells, all outputs embedded)
├── Project_Cognetive_extracted/     # Full Markdown/TXT extraction + outputs/ (16 hash-verified images/GIFs)
├── build_site.py                    # Builds artifacts/latest, corrected report PDF and docs/index.html from the notebook
├── docs/
│   ├── index.html                   # GitHub-Pages-ready fast showcase (~125 KB; lazy external assets, on-demand media/PDF)
│   ├── The_Curious_CartPole_Offline.html  # Single-file offline copy (~5.7 MB; all images/videos/PDF embedded, no internet)
│   └── assets/
│       ├── img/                     # Notebook figures, generated charts + video poster frames
│       ├── video/                   # cartpole_demo.mp4 + original shallow/deep/wide GIFs + H.264 previews
│       ├── CartPole_DDQN_Report.pdf # Corrected report
│       ├── REPORT.md                # Corrected report source
│       ├── notebook_results.json    # Every parsed number from the notebook
│       └── original_draft_superseded.pdf
├── artifacts/
│   ├── latest/                      # Latest plots, GIFs, MP4, JSON, REPORT.md, report.html, corrected PDF
│   └── final_verified/              # 🗄️ archive: earlier verified Vanilla-DQN run (source of the MP4 demo)
├── 1_4978743617284737232_261217_001859.pdf  # Original attached draft PDF (preserved unchanged)
├── run_project.py                   # Legacy Stages 1–5 pipeline (tested)
├── train_dqn.py · dqn.py · replay_buffer.py · train_batch.py · target_validation.py
├── test_*.py                        # 59 unit / integration tests
├── seed_search.py · stage5_sweep_fast.py
├── Abdullah_Stage4/                 # 🗄️ archive: Stage 4 visualization package
└── Anton_Architecture_Comparison/   # 🗄️ archive: Stage 5.2 architecture package (27 tests)
```

---

## 🚀 Quickstart

```bash
git clone https://github.com/drantonhanna2005-beep/the-curious-cartpole.git
cd the-curious-cartpole

python -m venv .venv
# Windows:  .venv\Scripts\activate
# Linux/macOS: source .venv/bin/activate

python -m pip install -r requirements.txt
```

### Open the canonical notebook

```bash
jupyter lab Project_Cognetive.ipynb
```

The notebook contains the full pipeline: environment & random baseline (Cell 1), replay buffer (Cell 2), architectures (Cells 4–5), Double DQN `train_batch` (Cell 6), target/validation utilities (Cell 8), reward shaping + training loop (Cell 9), sweep (Cell 11), canonical three-architecture training (Cell 12), comparison curves (Cell 13), custom renderer (Cell 14), plotting & policy maps (Cells 15–16), evaluation/GIF recording (Cells 17–19), sweep heatmaps (Cell 20), exploration figure (Cell 21) and report markdown (Cell 22).

### Rebuild the showcase, latest artifacts and corrected report

```bash
python build_site.py
```

This verifies 16/16 extracted outputs against the notebook, copies assets to `artifacts/latest/` and `docs/assets/`, generates the summary/exploration charts, transcodes the three recorded GIFs to lightweight H.264 previews + poster frames (original GIFs untouched), writes the corrected `REPORT.md` / `report.html` / `CartPole_DDQN_Report.pdf` (PDF via headless Chrome/Edge), writes the fast ~125 KB `docs/index.html` with lazy images, on-demand video players and a click-to-load PDF preview, and writes `docs/The_Curious_CartPole_Offline.html`, the single-file offline copy with all assets and the PDF embedded.

### Run the repository test suites

```bash
python -m pytest test_replay_buffer.py test_dqn.py test_train_batch.py ^
  test_target_validation.py test_integration.py ^
  Anton_Architecture_Comparison/test_architectures.py -q
```

### Reproduce the earlier verified Vanilla-DQN run (archive)

```bash
python run_project.py --episodes 500 --seed 42 --lr 0.01 --hidden-dim 128 ^
  --epsilon-decay 200 --val-interval 50 --out artifacts/repro_legacy --skip-sweep
```

---

## 🧪 Verification

| Suite | Owner | Tests | Result |
|---|---|---:|---|
| Replay buffer | Tarek | 25 | ✅ PASS |
| DQN network & ε-greedy | Mina | 12 | ✅ PASS |
| Bellman target & optimization | Miran | 4 | ✅ PASS |
| Target network & validation | Ali | 13 | ✅ PASS |
| End-to-end integration | this build | 5 | ✅ PASS |
| Architecture comparison package | Anton | 27 | ✅ PASS |
| **Total** | | **86** | ✅ **ALL PASS** |

Additional checks performed for the latest update:

- **16/16 notebook image outputs** (12 PNG + 4 GIF) extracted to `Project_Cognetive_extracted/outputs/` and SHA-256–matched against the base64 outputs inside `Project_Cognetive.ipynb`.
- **Stream outputs parsed** at build time: Cell 1 random baseline, Cell 5 parameter counts, all 27 Cell 11 sweep experiments, all 20 validation checkpoints × 3 architectures in Cell 12, Cell 18 evaluation results.
- **Both required videos** available on `docs/index.html` (original MP4 + original GIFs linked, fast H.264 previews playing on demand) and committed as standalone files under `docs/assets/video/` and `artifacts/latest/`.
- **Shallow GIF duplicate** confirmed byte-identical between notebook Cell 18 (`cell18_out01.gif`) and Cell 19 (`cell19_out03.gif`), 7,257,715 bytes each.
- **PDF report** built at A4, 13 pages, with all figures and tables.

The earlier audit fixes remain in place (missing `target_validation.py` implemented, greedy evaluation draws no RNG, no stray checkpoint when `checkpoint_path=None`, truncation stored as non-terminal, validation/test seed separation).

---

## 🗄️ Archive — earlier verified work preserved

These packages are kept unchanged for provenance. Their numbers belong to earlier setups and are **not** the canonical latest results above.

### Earlier verified Vanilla-DQN run (`artifacts/final_verified/`)

- 500-episode run, seed 42, lr 0.01, hidden 128, buffer 10,000, target update every 10 episodes, ε decay 200.
- Best validation **500.0** at episode 250; held-out return **500.0 ± 0.0** on **30/30** unseen episodes; internal test 20/20 perfect; random baseline ≈ 20.9; CPU training time ≈ 87 s.
- Source of the preserved H.264 MP4 demo (`cartpole_demo.mp4`, 600×400, 50 fps, 10 s).

### Stage 5.1 — earlier fast hyperparameter sweep

![Legacy hyperparameter heatmap](artifacts/final_verified/stage5_hyperparameter_heatmap.png)

Fast verification sweep (60 episodes per point, seed 43) from the earlier pipeline. It is superseded by the 27-run × 200-episode Cell 11 sweep in the notebook.

### Stage 5.2 — earlier architecture comparison (`Anton_Architecture_Comparison/`)

3 seeds × 350 episodes under the earlier configuration (27 tests):

| Architecture | Layers | Params | Final eval (seed mean ± std) | Best val |
|---|---|---:|---:|---:|
| Shallow | 4 → 128 → 128 → 2 | 17,410 | 309.15 ± 139.43 | 302.07 |
| **Deep** | 4 → 256 → 128 → 64 → 2 | 42,562 | **499.78 ± 0.31** | **500.00** |
| Wide | 4 → 512 → 2 | 3,586 | 372.10 ± 122.50 | 402.17 |

Under that earlier setup Deep was the most stable architecture; under the latest Cell 12 Double DQN + reward-shaping configuration all three reach 500.0 best validation and 500.00 evaluation, and Shallow is selected only by the `max` tie-break.

### Stage 4 — visualization package (`Abdullah_Stage4/`)

Reproduced **490.6 / 500** mean over 30 episodes, **29/30** perfect, demo GIF **500/500**.

---

## 🔬 Cognitive-science connections

| DQN mechanism | Cognitive / neural parallel |
|---|---|
| TD error `δ = y − Q(s,a)` | Phasic dopamine reward-prediction error (VTA/SNc) — bursts for unexpected rewards, dips for omitted ones |
| Experience replay | Hippocampal replay and consolidation (sharp-wave ripples, including reverse replay) |
| ε-greedy annealing | Prefrontal curiosity/uncertainty exploration shifting toward dorsal-striatum habit |
| `arg max_a Q(s,a)` | Orbitofrontal cortex expected-value comparison before choice |
| Model-free Q-learning | Habitual control in the basal ganglia vs. model-based prefrontal planning |
| Reward shaping (Cell 9) | Motivational prior / goal specification: changes what the agent is motivated to do (smooth motion, upright pole), while true environment reward remains the yardstick |

---

## 🧾 Reproducibility notes

- `numpy`, `torch`, the replay buffer and every environment reset are seeded (`seed=144`); each training episode resets with `seed = 144 + episode`; validation uses fixed seeds 10000–10019; final evaluation uses seeds 144–146.
- Greedy validation (`ε = 0`) draws **no** random numbers.
- CPU BLAS is pinned to one thread (`torch.set_num_threads(1)`) for bit-for-bit repeatability in the tested modules.
- Save/load round-trip is **bit-exact** in the tested modules.
- Model selection uses validation only; reported final evaluation uses the reloaded best validation checkpoint.
- Every number on the site, in `notebook_results.json` and in the corrected report is parsed from the recorded notebook outputs at build time.

---

## 👥 Team

| Member | Contribution |
|---|---|
| **Mina Amjad** | DQN network & ε-greedy action selection |
| **Tarek** | Experience replay buffer |
| **Miran Nageh** | Bellman target & optimization step |
| **Ali** | Target network & greedy validation |
| **Abdullah** | Visualization & policy analysis (Stage 4) |
| **Anton Hanna** | Architecture comparison (Stage 5), integration, verification, final notebook update (Double DQN, reward shaping, tuned Cell 12), corrected report & showcase |

---

## 🌍 نظرة سريعة بالعربية

> **The Curious CartPole** مشروع تعلّم معزّز عميق (Double DQN) مع **تشكيل مكافآت (Reward Shaping)** يوازن العمود في بيئة `CartPole-v1`. النسخة النهائية في `Project_Cognetive.ipynb`:
> - **Cell 6:** هدف Double DQN (الشبكة Online تختار الإجراء والشبكة الهدف تُقيّمه).
> - **Cell 9:** تشكيل المكافأة لتشجيع الحركة الأفقية السلسة وثبات العمود، مع الإبقاء على المكافأة الحقيقية لكل النتائج المُعلنة.
> - **Cell 12:** الإعدادات الجديدة `lr=3e-4`، `buffer=50,000`، `epsilon_decay=150`، `target_update_freq=500`، `val_freq=25`.
>
> **النتائج:** Shallow (17,410 معامل) وDeep (42,562) وWide (3,586) حققوا جميعًا أفضل تحقق **500.0** وتقييم **500.00** (500، 500، 500)؛ ويُختار Shallow بقاعدة `max` عند التعادل. متوسط التدريب النهائي لآخر 20 حلقة: **198.6** لـShallow و**500.0** لكل من Deep وWide. أفضل تحويل مستقر في المسح (27 تجربة) عند الحلقة **179** للتجربة 20 (`lr=1e-4, hidden=64, buffer=10,000`).
>
> **الفيديوهان:** فيديو MP4 وفيديو Shallow GIF (وكذلك Deep وWide) معروضة داخل `docs/index.html` مباشرةً عبر مشغّلات سريعة تُحمّل عند الظهور فقط؛ تُستخدم معاينات H.264 خفيفة للـGIF (بحجم ~140 كيلوبايت بدل ~7 ميجابايت) لفتح الصفحة فورًا، مع بقاء الملفات الأصلية للتنزيل في `docs/assets/video/`. تقرير PDF المصحّح في `docs/assets/CartPole_DDQN_Report.pdf`. الصفحة التفاعلية: <https://drantonhanna2005-beep.github.io/the-curious-cartpole/>. اجتاز المشروع **86/86** اختبارًا.
>
> **نسخة أوفلاين بملف واحد:** `docs/The_Curious_CartPole_Offline.html` (حوالي 5.7 ميجابايت) — نزّلها وافتحها في أي وقت بدون إنترنت: كل الصور والرسوم والفيديوهات والتقرير PDF مدمجة داخلها، وزر **Download offline HTML** موجود في أعلى الموقع الحي.

---

## 📜 License

Released under the [MIT License](LICENSE) © 2026 Anton Hanna.
