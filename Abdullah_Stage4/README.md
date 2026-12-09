# Abdullah · Visualization and Policy Analysis

This package contains Abdullah's Stage 4 deliverables for the Curious CartPole project. The figures, GIF and evaluation CSV are ready to open in `artifacts/`. The executed notebook summarizes the same evidence and the report explains the agent's decisions.

- [Stage 4 report](Abdullah_Stage4.md)
- [Executed Stage 4 notebook](Abdullah_Stage4.ipynb)
- [Training curves](artifacts/training_curves.png) and [policy map](artifacts/policy.png)
- [CartPole demonstration](artifacts/cartpole_demo.gif) and [test episode returns](artifacts/evaluation.csv)

## Reproduce the figures and evaluation

On Windows, open PowerShell in the extracted folder. With Python 3.14 installed, run:

```powershell
py -3.14 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe abdullah_visualization.py --output reproduced
```

The package contains the training history for seed 144 and the NumPy weights exported from the project's episode-80 checkpoint. The script reads those inputs and runs greedy evaluation. The model was trained in the main project. The included notebook displays the delivered artifacts and can be rerun with Jupyter.
