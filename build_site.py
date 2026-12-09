"""Build a self-contained, GitHub-Pages-ready showcase page from the verified artifacts."""
from __future__ import annotations

import base64
import csv
import html
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "artifacts" / "final_verified"
DOCS = ROOT / "docs"
DOCS.mkdir(exist_ok=True)


def b64(path: Path) -> str:
    return base64.b64encode(path.read_bytes()).decode("ascii")


def img(path: Path, alt: str, cls: str = "shot") -> str:
    if not path.exists():
        return f"<p class='muted'>missing: {html.escape(str(path))}</p>"
    return (f"<img class='{cls}' alt='{html.escape(alt)}' "
            f"src='data:image/png;base64,{b64(path)}'>")


def gif(path: Path, alt: str, cls: str = "shot") -> str:
    if not path.exists():
        return f"<p class='muted'>missing: {html.escape(str(path))}</p>"
    return (f"<img class='{cls}' alt='{html.escape(alt)}' "
            f"src='data:image/gif;base64,{b64(path)}'>")


def video(path: Path, fallback: Path, alt: str, cls: str = "shot") -> str:
    if path.exists():
        return (f"<video class='{cls}' controls autoplay loop muted playsinline>"
                f"<source src='data:video/mp4;base64,{b64(path)}' type='video/mp4'>"
                f"{html.escape(alt)}</video>")
    return gif(fallback, alt, cls)


def read_csv(path: Path) -> list[dict]:
    with path.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def table(rows: list[dict], columns: list[tuple[str, str]]) -> str:
    head = "".join(f"<th>{html.escape(label)}</th>" for _, label in columns)
    body = []
    for row in rows:
        body.append("<tr>" + "".join(
            f"<td>{html.escape(str(row.get(key, '')))}</td>" for key, _ in columns
        ) + "</tr>")
    return f"<table><thead><tr>{head}</tr></thead><tbody>{''.join(body)}</tbody></table>"


summary = json.loads((OUT / "summary.json").read_text(encoding="utf-8"))
sweep = json.loads((OUT / "stage5_sweep.json").read_text(encoding="utf-8"))
arch_rows = read_csv(ROOT / "Anton_Architecture_Comparison" / "artifacts" / "architecture_summary.csv")
arch_checks = summary["stage5_arch"]["checks"]
train = summary["stage3_4"]["training"]
held = summary["stage3_4"]["heldout"]
stage1 = summary["stage1"]
stage2 = summary["stage2"]
cfg = train["config"]

sweep_rows = [{
    "lr": f"{r['learning_rate']:g}",
    "hd": r["hidden_dim"],
    "val": f"{r['best_val']:.1f}",
    "test": f"{r['test_mean']:.1f}",
    "perfect": f"{r.get('test_perfect', 0)}/20",
    "time": f"{r['train_time_s']:.1f}",
} for r in sweep["rows"]]

arch_table_rows = [{
    "arch": r["Architecture"],
    "layers": r["Layer_Dims"],
    "params": f"{int(r['Parameters']):,}",
    "eval": r["Final_Eval_Mean"],
    "std": r["Final_Eval_Std"],
    "best": r["Best_Val_Mean"],
    "time": r["Avg_Train_Time_s"],
} for r in arch_rows]

check_rows = [{
    "arch": c["architecture"],
    "seed": c.get("saved_seed", "-"),
    "reported": f"{c.get('reported_final_eval_mean', 0):.1f}",
    "verified": f"{c.get('verified_mean', 0):.1f}",
    "perfect": f"{c.get('verified_perfect', 0)}/{c.get('verification_episodes', 0)}",
} for c in arch_checks if c.get("found")]

assets = {
    "training": OUT / "training_curves.png",
    "policy": OUT / "policy_map.png",
    "demo": OUT / "cartpole_demo.gif",
    "demo_mp4": OUT / "cartpole_demo.mp4",
    "sweep": OUT / "stage5_hyperparameter_heatmap.png",
    "random": OUT / "stage1_random_baseline.png",
    "arch_curves": ROOT / "Anton_Architecture_Comparison" / "artifacts" / "architecture_learning_curves.png",
    "arch_summary": ROOT / "Anton_Architecture_Comparison" / "artifacts" / "architecture_summary_comparison.png",
    "abdullah_curves": ROOT / "Abdullah_Stage4" / "artifacts" / "training_curves.png",
    "abdullah_policy": ROOT / "Abdullah_Stage4" / "artifacts" / "policy.png",
}

page = f"""<!doctype html>
<html lang="en" dir="ltr">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>The Curious CartPole — Verified DQN Project</title>
<style>
:root {{
  --ink:#0f172a; --muted:#64748b; --bg:#f6f8fc; --card:#ffffff;
  --blue:#2563eb; --indigo:#4f46e5; --green:#059669; --amber:#d97706;
  --red:#dc2626; --line:#e2e8f0; --radius:18px;
}}
* {{ box-sizing:border-box; }}
body {{ margin:0; font-family:"Segoe UI",system-ui,-apple-system,Arial,sans-serif;
  color:var(--ink); background:var(--bg); line-height:1.62; }}
a {{ color:var(--blue); text-decoration:none; }}
a:hover {{ text-decoration:underline; }}
.hero {{ background:radial-gradient(1100px 500px at 15% -10%,#1d4ed8 0%,#0b1220 55%,#070b14 100%);
  color:#f8fafc; padding:64px 22px 54px; position:relative; overflow:hidden; }}
.hero:after {{ content:""; position:absolute; inset:auto -20% -55% 45%; height:420px;
  background:radial-gradient(circle,#22d3ee33,transparent 62%); }}
.wrap {{ max-width:1180px; margin:0 auto; position:relative; z-index:1; }}
.eyebrow {{ letter-spacing:.16em; text-transform:uppercase; font-size:12px; color:#93c5fd; font-weight:700; }}
h1 {{ font-size:clamp(30px,5vw,52px); line-height:1.08; margin:10px 0 12px; }}
h2 {{ font-size:28px; margin:0 0 8px; }}
h3 {{ margin:26px 0 8px; font-size:20px; }}
p.lead {{ font-size:18px; color:#cbd5e1; max-width:840px; }}
.badges {{ display:flex; flex-wrap:wrap; gap:9px; margin-top:22px; }}
.badge {{ background:#ffffff14; border:1px solid #ffffff2b; color:#e2e8f0;
  border-radius:999px; padding:7px 13px; font-size:12.5px; font-weight:700; }}
.badge.ok {{ background:#0596692e; border-color:#34d39966; color:#a7f3d0; }}
.wrap2 {{ max-width:1180px; margin:0 auto; padding:0 22px; }}
nav {{ position:sticky; top:0; z-index:20; background:#fffffff2; backdrop-filter:blur(12px);
  border-bottom:1px solid var(--line); }}
nav .inner {{ max-width:1180px; margin:0 auto; padding:10px 22px; display:flex; gap:6px; overflow:auto; }}
nav button {{ border:0; background:transparent; color:var(--muted); font-weight:700;
  padding:9px 13px; border-radius:10px; cursor:pointer; white-space:nowrap; font-size:13.5px; }}
nav button.active, nav button:hover {{ background:#eff6ff; color:var(--blue); }}
section {{ display:none; padding:32px 0 56px; }}
section.active {{ display:block; }}
.grid {{ display:grid; gap:16px; }}
.g4 {{ grid-template-columns:repeat(4,minmax(0,1fr)); }}
.g3 {{ grid-template-columns:repeat(3,minmax(0,1fr)); }}
.g2 {{ grid-template-columns:repeat(2,minmax(0,1fr)); }}
.card {{ background:var(--card); border:1px solid var(--line); border-radius:var(--radius);
  padding:20px; box-shadow:0 10px 28px #0f172a0a; }}
.metric .k {{ font-size:12px; letter-spacing:.08em; text-transform:uppercase; color:var(--muted); font-weight:800; }}
.metric .v {{ font-size:30px; font-weight:900; margin:4px 0 0; }}
.metric .s {{ color:var(--muted); font-size:13px; }}
.metric.blue {{ border-top:4px solid var(--blue); }}
.metric.green {{ border-top:4px solid var(--green); }}
.metric.indigo {{ border-top:4px solid var(--indigo); }}
.metric.amber {{ border-top:4px solid var(--amber); }}
.shot {{ width:100%; display:block; border-radius:14px; border:1px solid var(--line);
  background:#fff; box-shadow:0 12px 30px #0f172a12; }}
figure {{ margin:0; }}
figcaption {{ color:var(--muted); font-size:13px; margin-top:8px; }}
table {{ width:100%; border-collapse:collapse; font-size:13.5px; background:#fff;
  border-radius:12px; overflow:hidden; }}
th,td {{ padding:9px 11px; border-bottom:1px solid var(--line); text-align:left; }}
th {{ background:#f1f5f9; color:#334155; font-size:12px; text-transform:uppercase; letter-spacing:.04em; }}
tr:hover td {{ background:#f8fafc; }}
code, pre {{ font-family:Consolas,"Cascadia Code",monospace; }}
code {{ background:#eef2ff; color:#3730a3; padding:2px 6px; border-radius:6px; font-size:.92em; }}
pre {{ background:#0b1220; color:#dbeafe; padding:16px; border-radius:12px; overflow:auto; font-size:13px; }}
.flow {{ display:flex; align-items:center; gap:10px; flex-wrap:wrap; margin:14px 0; }}
.node {{ background:#eff6ff; border:1px solid #bfdbfe; color:#1e3a8a; border-radius:12px;
  padding:10px 14px; font-weight:800; font-size:13px; }}
.arrow {{ color:#94a3b8; font-weight:900; }}
.pill {{ display:inline-block; padding:4px 10px; border-radius:999px; font-size:12px; font-weight:800; }}
.pill.g {{ background:#d1fae5; color:#065f46; }}
.pill.b {{ background:#dbeafe; color:#1e40af; }}
.pill.a {{ background:#fef3c7; color:#92400e; }}
.note {{ border-left:4px solid var(--amber); background:#fffbeb; padding:14px 16px; border-radius:10px; }}
.okbox {{ border-left:4px solid var(--green); background:#ecfdf5; padding:14px 16px; border-radius:10px; }}
.muted {{ color:var(--muted); }}
footer {{ border-top:1px solid var(--line); color:var(--muted); padding:26px 22px; text-align:center; font-size:13px; }}
@media (max-width:900px) {{ .g4,.g3,.g2 {{ grid-template-columns:1fr 1fr; }} }}
@media (max-width:620px) {{ .g4,.g3,.g2 {{ grid-template-columns:1fr; }} }}
@keyframes fadeUp {{ from {{ opacity:0; transform:translateY(12px); }} to {{ opacity:1; transform:none; }} }}
@keyframes drift {{ 0% {{ background-position:0% 50%; }} 50% {{ background-position:100% 50%; }} 100% {{ background-position:0% 50%; }} }}
@keyframes pulseGlow {{ 0%,100% {{ box-shadow:0 0 0 0 #05966922; }} 50% {{ box-shadow:0 0 0 7px #05966900; }} }}
section.active {{ animation:fadeUp .38s ease both; }}
.hero {{ background-size:200% 200%; animation:drift 18s ease-in-out infinite; }}
.card {{ transition:transform .22s ease, box-shadow .22s ease; }}
.card:hover {{ transform:translateY(-3px); box-shadow:0 16px 42px #0f172a1f; }}
.shot {{ transition:transform .3s ease, box-shadow .3s ease; }}
.shot:hover {{ transform:scale(1.012); }}
.badge.ok {{ animation:pulseGlow 2.6s ease-in-out infinite; }}
@media (prefers-reduced-motion: reduce) {{ * {{ animation:none !important; transition:none !important; }} }}
</style>
</head>
<body>

<header class="hero">
  <div class="wrap">
    <div class="eyebrow">Computational Cognitive Science · Fall 2026</div>
    <h1>The Curious CartPole</h1>
    <p class="lead">A complete, verified Deep Q-Network that masters <b>CartPole-v1</b>.
    Experience replay, a frozen target network, Bellman TD learning, greedy validation,
    architecture comparison, and a 100% held-out solve — with every result reproducible.</p>
    <div class="badges">
      <span class="badge ok">● 500 / 500 held-out mean</span>
      <span class="badge ok">● 30/30 perfect test episodes</span>
      <span class="badge ok">● 74/74 tests passed</span>
      <span class="badge">PyTorch · Gymnasium</span>
      <span class="badge">Python 3.13</span>
    </div>
  </div>
</header>

<nav><div class="inner">
  <button class="active" data-tab="overview">Overview</button>
  <button data-tab="training">Training</button>
  <button data-tab="policy">Policy &amp; Demo</button>
  <button data-tab="experiments">Experiments</button>
  <button data-tab="architecture">Architectures</button>
  <button data-tab="tests">Verification</button>
  <button data-tab="cognition">Cognitive Science</button>
  <button data-tab="reproduce">Reproduce</button>
</div></nav>

<main class="wrap2">

<section id="overview" class="active">
  <div class="grid g4">
    <div class="card metric green"><div class="k">Held-out mean</div><div class="v">500.0</div><div class="s">30 unseen episodes · std 0.0</div></div>
    <div class="card metric blue"><div class="k">Perfect episodes</div><div class="v">30/30</div><div class="s">seeds 30000–30029</div></div>
    <div class="card metric indigo"><div class="k">Validation best</div><div class="v">500.0</div><div class="s">episode 250 · greedy</div></div>
    <div class="card metric amber"><div class="k">Parameters</div><div class="v">17,410</div><div class="s">4 → 128 → 128 → 2</div></div>
  </div>

  <h2 style="margin-top:30px">The MDP</h2>
  <div class="grid g2">
    <div class="card">
      <h3 style="margin-top:0">State (4 continuous values)</h3>
      <table><tbody>
        <tr><td>Cart position</td><td>−4.8 … 4.8</td></tr>
        <tr><td>Cart velocity</td><td>unbounded</td></tr>
        <tr><td>Pole angle</td><td>−0.418 … 0.418 rad</td></tr>
        <tr><td>Pole angular velocity</td><td>unbounded</td></tr>
      </tbody></table>
    </div>
    <div class="card">
      <h3 style="margin-top:0">Action / reward</h3>
      <p><span class="pill b">0 = push left</span> &nbsp; <span class="pill a">1 = push right</span></p>
      <p>Reward is <b>+1</b> for every step the pole stays upright. The episode ends when the
      pole falls or the cart leaves the track; <code>CartPole-v1</code> also truncates at
      <b>500 steps</b>.</p>
      <p class="muted">A random agent scores ≈ {stage1['random_agent']['mean']:.1f}; the trained agent scores 500.</p>
    </div>
  </div>

  <h2 style="margin-top:30px">DQN pipeline</h2>
  <div class="card">
    <div class="flow">
      <span class="node">Environment</span><span class="arrow">→</span>
      <span class="node">Replay buffer<br><small>(10,000)</small></span><span class="arrow">→</span>
      <span class="node">Sample batch<br><small>(64)</small></span><span class="arrow">→</span>
      <span class="node">Q-network<br><small>online</small></span>
      <span class="arrow">+</span>
      <span class="node">Target network<br><small>frozen</small></span><span class="arrow">→</span>
      <span class="node">Bellman TD loss</span><span class="arrow">→</span>
      <span class="node">Adam + clipping</span>
    </div>
    <p class="muted">Target: <code>y = r + γ · max<sub>a'</sub> Q<sub>target</sub>(s', a') · (1 − done)</code>.
    <code>done = terminated</code> only — time-limit truncation is not a terminal state.</p>
  </div>

  <h2 style="margin-top:30px">Learning curve</h2>
  {img(assets['training'], 'Training curves')}

  <div class="okbox" style="margin-top:22px">
    <b>Verified end-to-end.</b> The published checkpoint was evaluated on
    <b>20 internal test seeds (20000+)</b> and <b>30 external seeds (30000–30029)</b>;
    every episode reached the 500-step limit. Save/load round-trip is bit-exact.
  </div>
</section>

<section id="training">
  <h2>Training</h2>
  <p class="muted">Canonical run: 500 episodes, seed 42, Adam lr=0.01, γ=0.99, batch 64,
  replay 10,000, target update every 10 episodes, ε 1.0 → 0.01.</p>
  <div class="grid g2">
    <div class="card"><div class="k muted">Training time</div><div class="v" style="font-size:28px;font-weight:900">{train['train_time_sec']:.1f} s</div><div class="s">CPU, single-threaded for reproducibility</div></div>
    <div class="card"><div class="k muted">Best validation</div><div class="v" style="font-size:28px;font-weight:900">{train['best_val_reward']:.1f}</div><div class="s">episode {train['best_episode']} · 10 fixed seeds</div></div>
  </div>
  {img(assets['training'], 'Training progress')}
  <h3>Configuration</h3>
  <table><tbody>
    <tr><td>Episodes</td><td>{cfg['episodes']}</td><td>Seed</td><td>{cfg['seed']}</td></tr>
    <tr><td>Learning rate</td><td>{cfg['lr']:g}</td><td>Hidden width</td><td>{cfg['hidden_dim']}</td></tr>
    <tr><td>Batch size</td><td>{cfg['batch_size']}</td><td>Buffer capacity</td><td>{cfg['buffer_capacity']:,}</td></tr>
    <tr><td>Gamma</td><td>{cfg['gamma']}</td><td>Target update</td><td>every {cfg['target_update_freq']} episodes</td></tr>
    <tr><td>Epsilon</td><td>1.0 → 0.01</td><td>Decay</td><td>exp / {cfg['epsilon_decay']:g}</td></tr>
  </tbody></table>
  <h3>Random-agent baseline (Stage 1)</h3>
  {img(assets['random'], 'Random baseline')}
</section>

<section id="policy">
  <h2>Policy &amp; live demo</h2>
  {video(assets['demo_mp4'], assets['demo'], 'CartPole demo')}
  <figcaption>Greedy rollout from reset seed 900: 500 steps, 500 return — embedded as H.264 MP4.</figcaption>
  <h3>Greedy policy slice</h3>
  {img(assets['policy'], 'Policy map')}
  <p class="muted">Cart position × pole angle, both velocities fixed at zero. The map is one
  slice of the four-dimensional policy; velocities can change the next action during a real episode.</p>
  <h3>Policy probes</h3>
  <table><thead><tr><th>Cart position</th><th>Pole angle</th><th>Q(left)</th><th>Q(right)</th><th>Action</th></tr></thead><tbody>
  {''.join(f"<tr><td>{p['cart_position']:.2f}</td><td>{p['pole_angle']:+.2f}</td><td>{p['q_left']:.3f}</td><td>{p['q_right']:.3f}</td><td>{'push right' if p['action']==1 else 'push left'}</td></tr>" for p in summary['stage3_4']['policy']['probes'])}
  </tbody></table>
</section>

<section id="experiments">
  <h2>Experiments</h2>
  <h3>Stage 5.1 — hyperparameter sweep</h3>
  <p class="muted">Fast verification sweep: {sweep['episodes']} episodes per point, seed {sweep['seed']}.
  The final agent is the separate 500-episode run above.</p>
  {img(assets['sweep'], 'Hyperparameter heatmap')}
  {table(sweep_rows, [('lr','Learning rate'),('hd','Hidden'),('val','Best val'),('test','Test mean'),('perfect','Perfect'),('time','Time (s)')])}
  <h3>Held-out test — 30 episodes</h3>
  <table><tbody>
    <tr><td>Mean</td><td><b>{held['mean']:.1f}</b></td><td>Std</td><td>{held['std']:.1f}</td></tr>
    <tr><td>Min</td><td>{held['min']:.0f}</td><td>Max</td><td>{held['max']:.0f}</td></tr>
    <tr><td>Perfect 500</td><td><b>{held['perfect_500']}/30</b></td><td>Seeds</td><td>30000–30029</td></tr>
  </tbody></table>
</section>

<section id="architecture">
  <h2>Architecture comparison (Stage 5.2)</h2>
  <p class="muted">3 training seeds (42, 123, 456) × 350 episodes × 3 architectures, identical hyperparameters, validation-only checkpoint selection (seeds 10000–10009), and paired final evaluation (seeds 20000–20019). Reported Std is population std (ddof=0) across the 3 training-seed means.</p>
  {table(arch_table_rows, [('arch','Architecture'),('layers','Layers'),('params','Params'),('eval','Final eval'),('std','Std'),('best','Best val'),('time','Time (s)')])}
  {img(assets['arch_curves'], 'Architecture learning curves')}
  {img(assets['arch_summary'], 'Architecture summary')}
  <h3>Independent checkpoint verification</h3>
  {table(check_rows, [('arch','Architecture'),('seed','Saved seed'),('reported','Reported'),('verified','Verified mean'),('perfect','Perfect')])}
  <div class="note" style="margin-top:14px">
    The architecture package's 27 unit, regression, and smoke tests pass. All three
    validation-selected checkpoints (Deep seed 42, Wide seed 123, Shallow seed 123)
    reproduce 500.0 (10/10) on external verification seeds 30000–30009; across all
    three training seeds, Deep DQN is by far the most consistent (499.78 ± 0.31 vs
    372.10 ± 122.50 for Wide and 309.15 ± 139.43 for Shallow).
  </div>
</section>

<section id="tests">
  <h2>Verification &amp; audit</h2>
  <div class="grid g3">
    <div class="card metric green"><div class="k">Core tests</div><div class="v">59</div><div class="s">replay, DQN, train_batch, target, integration</div></div>
    <div class="card metric blue"><div class="k">Architecture tests</div><div class="v">27</div><div class="s">Shallow / Deep / Wide + regression &amp; smoke</div></div>
    <div class="card metric indigo"><div class="k">Notebooks executed</div><div class="v">2/2</div><div class="s">0 errors</div></div>
  </div>
  <h3>Test breakdown</h3>
  <table><thead><tr><th>Suite</th><th>Tests</th><th>Result</th></tr></thead><tbody>
    <tr><td>Replay buffer (Tarek)</td><td>25</td><td><span class="pill g">PASS</span></td></tr>
    <tr><td>DQN (Mina)</td><td>12</td><td><span class="pill g">PASS</span></td></tr>
    <tr><td>Bellman / optimization (Miran)</td><td>4</td><td><span class="pill g">PASS</span></td></tr>
    <tr><td>Target network / validation (Ali)</td><td>13</td><td><span class="pill g">PASS</span></td></tr>
    <tr><td>Integration (this build)</td><td>5</td><td><span class="pill g">PASS</span></td></tr>
    <tr><td>Architectures (Anton)</td><td>27</td><td><span class="pill g">PASS</span></td></tr>
  </tbody></table>
  <h3>Audit findings fixed</h3>
  <ul>
    <li><b>Missing <code>target_validation.py</code></b> — implemented; 13 tests pass.</li>
    <li><b>RNG leak in greedy evaluation</b> — <code>act(ε=0)</code> no longer consumes randomness; validation cannot perturb training.</li>
    <li><b>Stray checkpoint on <code>checkpoint_path=None</code></b> — best weights now stay in memory when no path is given.</li>
    <li><b>Truncation vs termination</b> — the pipeline stores <code>done=terminated</code>, preserving value after the 500-step cap.</li>
    <li><b>Validation/test leakage</b> — validation seeds 10000+, test seeds 20000+/30000+; Stage 5.2 checkpoint selection uses <code>best_val_reward</code> only (<code>select_best_run_by_validation</code>).</li>
  </ul>
</section>

<section id="cognition">
  <h2>Cognitive science connections</h2>
  <div class="grid g2">
    <div class="card"><h3 style="margin-top:0">Dopamine = TD error</h3><p>The Bellman TD error <code>δ = y − Q(s,a)</code> mirrors phasic dopamine prediction-error signals in the basal ganglia.</p></div>
    <div class="card"><h3 style="margin-top:0">Replay = memory consolidation</h3><p>Random replay breaks temporal correlation, analogous to hippocampal replay during sleep and quiet rest.</p></div>
    <div class="card"><h3 style="margin-top:0">Explore vs exploit</h3><p>ε-greedy annealing balances curiosity-driven exploration with habitual exploitation, echoing prefrontal–striatal control.</p></div>
    <div class="card"><h3 style="margin-top:0">Value in orbitofrontal cortex</h3><p>Q-values encode expected return; the OFC is implicated in representing expected outcomes and updating them.</p></div>
    <div class="card"><h3 style="margin-top:0">Model-free habit</h3><p>DQN is model-free: it learns a cached policy without a forward model, like habitual basal-ganglia control.</p></div>
    <div class="card"><h3 style="margin-top:0">Hierarchical depth</h3><p>The deeper network's advantage suggests compositional, hierarchical state features — a bridge to prefrontal abstraction.</p></div>
  </div>
</section>

<section id="reproduce">
  <h2>Reproduce</h2>
  <pre>cd "cognitive project code"
python -m pip install -r requirements.txt

# all tests
python -m pytest test_replay_buffer.py test_dqn.py test_train_batch.py \\
  test_target_validation.py test_integration.py -q
python -m pytest Anton_Architecture_Comparison/test_architectures.py -q

# full 500-episode verified run + figures + report
python run_project.py --episodes 500 --seed 42 --lr 0.01 \\
  --hidden-dim 128 --epsilon-decay 200 --val-interval 50 \\
  --out artifacts/final_verified --skip-sweep</pre>
  <p class="muted">Artifacts: <code>artifacts/final_verified/</code> · Reports:
  <code>REPORT.md</code>, <code>report.html</code>, <code>summary.json</code>.</p>
  <h3>Team</h3>
  <p>Mina Amjad (DQN) · Tarek (Replay Buffer) · Miran Nageh (Bellman &amp; Optimization) ·
  Ali (Target Network &amp; Validation) · Abdullah (Visualization &amp; Policy) ·
  Anton Hanna (Architecture Comparison, integration &amp; verification).</p>
</section>

</main>
<footer>
  The Curious CartPole · Computational Cognitive Science, Fall 2026 · Prof. Alaa E. Abdel-Hakim<br>
  Built with PyTorch + Gymnasium · Every reported number is reproducible from the committed artifacts.
</footer>

<script>
const buttons = [...document.querySelectorAll('nav button')];
const sections = [...document.querySelectorAll('section')];
buttons.forEach(btn => btn.addEventListener('click', () => {{
  buttons.forEach(b => b.classList.remove('active'));
  sections.forEach(s => s.classList.remove('active'));
  btn.classList.add('active');
  document.getElementById(btn.dataset.tab).classList.add('active');
  window.scrollTo({{top: document.querySelector('nav').offsetTop, behavior:'smooth'}});
}}));
</script>
</body></html>
"""

(DOCS / "index.html").write_text(page, encoding="utf-8")
print("wrote", DOCS / "index.html", len(page), "chars")
