# Anton · Neural Network Architecture Comparison (Stage 5, Task 5.2)

This package contains Anton's complete deliverables for **Task 5.2 (Neural Network Architecture Comparison)** in *The Curious CartPole* project.

## Files Included
- `architectures.py` — `ShallowDQN`, `DeepDQN`, `WideDQN`, `ARCHITECTURES` registry, and `count_parameters()` / `summarize_architecture()`.
- `architecture_comparison.py` — Controlled multi-seed training & evaluation pipeline (`compare_architectures()`).
- `test_architectures.py` — 15 unit & integration tests (all passing).
- `Anton_Stage5_Architecture.ipynb` — Executed Jupyter notebook with summary tables, embedded charts, and saved-checkpoint verification.
- `Anton_Architecture_Report.md` — Full technical report with tables, analysis, best-architecture justification, and cognitive science connections.
- `requirements.txt` — Python dependencies.
- `artifacts/architecture_learning_curves.png` — 4-panel learning curves (Training MA20, Greedy Validation, MSE TD Loss, Final Eval Boxplot).
- `artifacts/architecture_summary_comparison.png` — Parameter count, Final Evaluation Reward, and Training Time comparison.
- `artifacts/architecture_summary.csv` & `artifacts/learning_curves.csv` — Complete experimental metrics.
- `artifacts/checkpoints/` — Best saved PyTorch checkpoints (`shallow_best.pth`, `deep_best.pth`, `wide_best.pth`).

## Quick Start
```bash
pip install -r requirements.txt

# 1. Run all unit and integration tests
pytest test_architectures.py -v

# 2. Reproduce full multi-seed architecture comparison
python architecture_comparison.py --episodes 350 --seeds 42 123 456 --output artifacts
```
