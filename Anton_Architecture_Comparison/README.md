# Anton · Neural Network Architecture Comparison (Stage 5, Task 5.2)

This package contains Anton's complete deliverables for **Task 5.2 (Neural Network Architecture Comparison)** in *The Curious CartPole* project.

## Files Included
- `architectures.py` — `ShallowDQN`, `DeepDQN`, `WideDQN`, `ARCHITECTURES` registry, and `count_parameters()` / `summarize_architecture()`.
- `architecture_comparison.py` — Controlled multi-seed training & evaluation pipeline (`compare_architectures()`), with validation-only checkpoint selection (`select_best_run_by_validation()`) and explicit disjoint seed-split validation (`validate_disjoint_seed_ranges()`).
- `test_architectures.py` — 27 unit, regression, and end-to-end smoke tests (all passing).
- `Anton_Stage5_Architecture.ipynb` / `Anton_Stage5_Architecture_executed.ipynb` — Executed Jupyter notebook with summary tables, embedded charts, and independent checkpoint verification.
- `Anton_Architecture_Report.md` — Full technical report with seed-split documentation, statistical definitions (`ddof=0`), per-seed breakdown, analysis, and conceptual cognitive science analogies.
- `requirements.txt` — Python dependencies.
- `artifacts/architecture_learning_curves.png` — 4-panel learning curves (Training MA20, Greedy Validation, MSE TD Loss, Pooled Final Eval Boxplot).
- `artifacts/architecture_summary_comparison.png` — Parameter count, Final Evaluation Reward (Seed Mean ± Seed Std), and Training Time comparison.
- `artifacts/architecture_summary.csv` — Aggregated architecture summary (seed-level and pooled episode-level metrics, plus selected checkpoint seed).
- `artifacts/per_seed_results.csv` — Per-seed breakdown across all 9 runs (`3 architectures × 3 seeds`).
- `artifacts/final_eval_episodes.csv` — Individual final evaluation episode returns (`180 rows = 3 architectures × 3 seeds × 20 fixed test seeds 20000–20019`).
- `artifacts/learning_curves.csv` — Episode-level training reward and TD loss curves.
- `artifacts/checkpoints/` — Validation-selected PyTorch checkpoints (`shallow_best.pth`, `deep_best.pth`, `wide_best.pth`) with full selection & provenance metadata.

## Seed Split Protocol
- **Training resets:** `seed * 1000 + episode` (`42000–42349`, `123000–123349`, `456000–456349`)
- **Validation resets:** `10000–10009` (10 greedy episodes; used exclusively for per-run and cross-seed checkpoint selection)
- **Held-out final test resets:** `20000–20019` (20 greedy episodes shared across architectures for paired comparison)
- **External verification resets:** `30000–30009` (10 independent greedy episodes for verifying saved `.pth` checkpoints)

## Quick Start
```bash
pip install -r requirements.txt

# 1. Run all unit, regression, and smoke tests
pytest test_architectures.py -v

# 2. Reproduce full multi-seed architecture comparison
python architecture_comparison.py --episodes 350 --seeds 42 123 456 --output artifacts
```
