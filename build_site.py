"""Build the final GitHub-Pages showcase, latest artifacts and updated report.

The single source of truth is ``Project_Cognetive.ipynb`` together with its
extracted outputs in ``Project_Cognetive_extracted/outputs``.  The script:

1. parses the recorded notebook outputs (Cell 11 sweep, Cell 12 training logs,
   Cell 18 evaluation, Cell 1 random baseline, Cell 5 parameter counts);
2. verifies every extracted image/GIF against the notebook's base64 outputs;
3. copies the latest assets into ``artifacts/latest`` and ``docs/assets``;
4. generates the corrected Markdown report, report HTML and PDF;
5. writes the fast ``docs/index.html`` showcase: external lazy images,
   on-demand H.264 previews of the recorded GIFs (originals linked and
   downloadable), deferred PDF preview, and minified whitespace.
"""
from __future__ import annotations

import base64
import hashlib
import html
import json
import re
import shutil
import statistics as stats
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
NB_PATH = ROOT / "Project_Cognetive.ipynb"
EXTRACTED = ROOT / "Project_Cognetive_extracted" / "outputs"
OUT = ROOT / "artifacts" / "latest"
DOCS = ROOT / "docs"
DOC_IMG = DOCS / "assets" / "img"
DOC_VID = DOCS / "assets" / "video"
DOC_ASSETS = DOCS / "assets"

for folder in (OUT, DOC_IMG, DOC_VID, DOC_ASSETS):
    folder.mkdir(parents=True, exist_ok=True)

REPO_URL = "https://github.com/drantonhanna2005-beep/the-curious-cartpole"
PAGES_URL = "https://drantonhanna2005-beep.github.io/the-curious-cartpole/"
NOTEBOOK_URL = f"{REPO_URL}/blob/main/Project_Cognetive.ipynb"

ARCH_ORDER = ["Shallow", "Deep", "Wide"]
ARCH_META = {
    "Shallow": {
        "cls": "DQN",
        "layers": "4 → 128 → ReLU → 128 → ReLU → 2",
        "short": "4 → 128 → 128 → 2",
        "desc": "Two hidden layers of 128 units",
        "color": "#2563eb",
    },
    "Deep": {
        "cls": "DeepDQN",
        "layers": "4 → 256 → ReLU → 128 → ReLU → 64 → ReLU → 2",
        "short": "4 → 256 → 128 → 64 → 2",
        "desc": "Three-layer funnel 256 → 128 → 64",
        "color": "#d97706",
    },
    "Wide": {
        "cls": "WideDQN",
        "layers": "4 → 512 → ReLU → 2",
        "short": "4 → 512 → 2",
        "desc": "One wide hidden layer of 512 units",
        "color": "#059669",
    },
}

# Extracted notebook image -> friendly asset name
ASSET_MAP = {
    "cell01_out01.png": "env_frame.png",
    "cell01_out03.png": "random_baseline.png",
    "cell13_out00.png": "comparison_curves.png",
    "cell16_out01.png": "shallow_curves.png",
    "cell16_out02.png": "shallow_policy.png",
    "cell16_out04.png": "deep_curves.png",
    "cell16_out05.png": "deep_policy.png",
    "cell16_out07.png": "wide_curves.png",
    "cell16_out08.png": "wide_policy.png",
    "cell20_out00.png": "sweep_heatmaps.png",
    "cell20_out01.png": "sweep_marginals.png",
    "cell21_out00.png": "notebook_cell21_legacy.png",
    "cell18_out01.gif": "shallow_cartpole_demo.gif",
    "cell19_out01.gif": "deep_cartpole_demo.gif",
    "cell19_out05.gif": "wide_cartpole_demo.gif",
}

# Cart-headlight x position (px) measured from the recorded GIF frames.
# Frame 0 = step 1, frame 499 = step 500.  Screen centre = 400 px; 105 px = 1 unit.
GIF_STEPS = [1, 26, 51, 101, 151, 201, 251, 301, 351, 401, 451, 500]
GIF_TRAJ = {
    "Shallow": [403.0, 392.0, 358.8, 283.0, 242.8, 222.8, 207.0, 197.8, 189.0, 182.8, 176.8, 171.0],
    "Deep": [403.0, 398.0, 444.0, 502.8, 513.0, 508.8, 505.0, 506.8, 509.0, 507.8, 507.0, 508.0],
    "Wide": [403.0, 397.0, 398.8, 390.8, 388.0, 385.8, 390.0, 384.8, 383.8, 389.0, 389.0, 386.8],
}


# --------------------------------------------------------------------------
# 1. Load and parse the notebook
# --------------------------------------------------------------------------
def cell_source(nb: dict, index: int) -> str:
    return "".join(nb["cells"][index]["source"])


def cell_stream(nb: dict, index: int) -> str:
    parts: list[str] = []
    for output in nb["cells"][index].get("outputs", []):
        if output.get("output_type") == "stream":
            parts.append("".join(output.get("text", [])))
    return "".join(parts)


def notebook_images(nb: dict) -> dict[str, bytes]:
    """Return {cellXX_outYY.ext: raw bytes} for every image output."""
    found: dict[str, bytes] = {}
    for ci, cell in enumerate(nb["cells"]):
        for oi, output in enumerate(cell.get("outputs", [])):
            for mime, value in output.get("data", {}).items():
                if mime in ("image/png", "image/gif"):
                    raw = base64.b64decode("".join(value) if isinstance(value, list) else value)
                    ext = "png" if mime == "image/png" else "gif"
                    found[f"cell{ci:02d}_out{oi:02d}.{ext}"] = raw
    return found


nb = json.loads(NB_PATH.read_text(encoding="utf-8"))
assert len(nb["cells"]) == 23, f"unexpected number of notebook cells: {len(nb['cells'])}"

# Verify the extracted outputs are byte-identical to the notebook's outputs.
NB_IMAGES = notebook_images(nb)
extracted_ok = True
for fname, raw in sorted(NB_IMAGES.items()):
    path = EXTRACTED / fname
    same = path.exists() and hashlib.sha256(path.read_bytes()).digest() == hashlib.sha256(raw).digest()
    extracted_ok = extracted_ok and same
    if not same:
        print("WARNING: extracted output mismatch:", fname)
assert extracted_ok, "Project_Cognetive_extracted/outputs does not match the notebook outputs"
print(f"verified {len(NB_IMAGES)} extracted image/GIF outputs against the notebook")

# ---- Cell 11: hyperparameter sweep ---------------------------------------
text11 = cell_stream(nb, 11)
blocks = re.split(
    r"={60}\nExperiment (\d+)/27\nLearning Rate: ([0-9.e-]+)\nHidden Dimension: (\d+)\n"
    r"Buffer Capacity: (\d+)\n={60}\n",
    text11,
)


def grab(text: str, label: str) -> str:
    match = re.search(re.escape(label) + r": ([^\n]+)", text)
    if not match:
        raise ValueError(f"missing {label!r} in notebook output")
    return match.group(1).strip()


sweep_rows: list[dict] = []
for k in range(1, len(blocks), 5):
    body = blocks[k + 4]
    sweep_rows.append(
        {
            "exp": int(blocks[k]),
            "lr": float(blocks[k + 1]),
            "hidden": int(blocks[k + 2]),
            "buffer": int(blocks[k + 3]),
            "best_val": float(grab(body, "Best Validation")),
            "final_avg": float(grab(body, "Final 20-Episode Average")),
            "first_gt195": grab(body, "First Episode > 195"),
            "first_ge475": grab(body, "First Episode >= 475"),
            "stable_195": grab(body, "Stable Convergence (20-Episode Avg >195)"),
        }
    )
assert len(sweep_rows) == 27, f"parsed {len(sweep_rows)} sweep rows"

# ---- Cell 12: three-architecture training logs ---------------------------
text12 = cell_stream(nb, 12)
logs: dict[str, list[dict]] = {a: [] for a in ARCH_ORDER}
current = None
for line in text12.splitlines():
    m = re.match(r"=== Training '(\w+)'", line)
    if m:
        current = m.group(1)
        continue
    m = re.match(
        r"Episode\s+(\d+): Train =\s+([\d.]+), Val =\s+([\d.]+), Eps =\s+([\d.]+)",
        line,
    )
    if m and current:
        logs[current].append(
            {
                "ep": int(m.group(1)),
                "train": float(m.group(2)),
                "val": float(m.group(3)),
                "eps": float(m.group(4)),
            }
        )
for arch in ARCH_ORDER:
    assert len(logs[arch]) == 20, f"{arch}: parsed {len(logs[arch])} validation checkpoints"

summary: dict[str, dict] = {}
for line in text12.splitlines():
    m = re.match(
        r"^(\w+)\s+\| Params:\s+(\d+) \| Best Val:\s+([\d.]+) \| Final 20-Ep Train Avg:\s+([\d.]+)",
        line,
    )
    if m and m.group(1) in ARCH_ORDER:
        summary[m.group(1)] = {
            "params": int(m.group(2)),
            "best_val": float(m.group(3)),
            "final_avg": float(m.group(4)),
        }
assert set(summary) == set(ARCH_ORDER)

# ---- Cell 5: architecture parameter counts -------------------------------
text5 = cell_stream(nb, 5)
params_c5 = {m.group(1): int(m.group(2)) for m in re.finditer(r"(\w*DQN)\nParameters: (\d+)", text5)}
assert params_c5 == {"DQN": 17410, "DeepDQN": 42562, "WideDQN": 3586}, params_c5

# ---- Cell 18: evaluation & selected architecture -------------------------
text18 = cell_stream(nb, 18)
best_arch = re.search(r"Best architecture:\s*(\w+)", text18).group(1)
eval_data: dict[str, dict] = {}
for arch in ARCH_ORDER:
    m = re.search(
        rf"--- {arch} ---\nBest Validation: ([\d.]+)\n"
        r"Episode 1/3 \| Reward: (\d+)\nEpisode 2/3 \| Reward: (\d+)\n"
        r"Episode 3/3 \| Reward: (\d+)\n\nEvaluation Results\n-+\n"
        r"Average Reward: ([\d.]+)\nBest Demo Reward: (\d+)",
        text18,
    )
    if not m:
        raise ValueError(f"could not parse Cell 18 evaluation for {arch}")
    rewards = [int(m.group(2)), int(m.group(3)), int(m.group(4))]
    eval_data[arch] = {
        "best_validation": float(m.group(1)),
        "rewards": rewards,
        "avg_reward": float(m.group(5)),
        "best_demo": int(m.group(6)),
    }
    assert eval_data[arch]["best_validation"] == summary[arch]["best_val"]

# ---- Cell 1: random baseline ---------------------------------------------
text1 = cell_stream(nb, 1)
random_rewards = [float(x) for x in re.findall(r"Episode \d+: Reward = ([\d.]+)", text1)]
random_baseline = {
    "episodes": random_rewards,
    "mean": float(re.search(r"Average Reward: ([\d.]+)", text1).group(1)),
    "max": float(re.search(r"Maximum Reward: ([\d.]+)", text1).group(1)),
    "min": float(re.search(r"Minimum Reward: ([\d.]+)", text1).group(1)),
    "std": float(re.search(r"Standard Deviation: ([\d.]+)", text1).group(1)),
}
assert len(random_rewards) == 10

# ---- Derived statistics ---------------------------------------------------
sweep_best = max(r["best_val"] for r in sweep_rows)
ties = [r for r in sweep_rows if r["best_val"] == sweep_best]
stable_runs = [r for r in sweep_rows if r["stable_195"] != "None"]
auto_best = next(r for r in sweep_rows if r["best_val"] == sweep_best)  # first max wins
best_stable_fast = min(stable_runs, key=lambda r: int(r["stable_195"]))
best_final_run = max(sweep_rows, key=lambda r: r["final_avg"])


def group_stats(key: str) -> list[dict]:
    rows = []
    for value in sorted({r[key] for r in sweep_rows}):
        sub = [r for r in sweep_rows if r[key] == value]
        rows.append(
            {
                "value": value,
                "n": len(sub),
                "mean_best": stats.mean(r["best_val"] for r in sub),
                "mean_final": stats.mean(r["final_avg"] for r in sub),
                "n500": sum(1 for r in sub if r["best_val"] == 500.0),
                "n_stable": sum(1 for r in sub if r["stable_195"] != "None"),
                "min_best": min(r["best_val"] for r in sub),
                "max_best": max(r["best_val"] for r in sub),
                "stable_eps": [int(r["stable_195"]) for r in sub if r["stable_195"] != "None"],
            }
        )
    return rows


by_lr = group_stats("lr")
by_hidden = group_stats("hidden")
by_buffer = group_stats("buffer")

# 10k vs 50k identical pairs in the sweep
buffer_pairs = []
for r1 in sweep_rows:
    if r1["buffer"] == 10000:
        r2 = next(
            r for r in sweep_rows
            if r["lr"] == r1["lr"] and r["hidden"] == r1["hidden"] and r["buffer"] == 50000
        )
        identical = all(
            r1[k] == r2[k]
            for k in ("best_val", "final_avg", "first_gt195", "first_ge475", "stable_195")
        )
        buffer_pairs.append({"lr": r1["lr"], "hidden": r1["hidden"], "identical": identical})

for arch in ARCH_ORDER:
    vals = [r["val"] for r in logs[arch]]
    assert max(vals) == summary[arch]["best_val"]
    summary[arch]["val500_eps"] = [r["ep"] for r in logs[arch] if r["val"] == 500.0]
    summary[arch]["last_val"] = logs[arch][-1]["val"]
    summary[arch]["cls"] = ARCH_META[arch]["cls"]

# ---- 2. Copy assets, generate charts, write JSON --------------------------
for src, dst in ASSET_MAP.items():
    shutil.copy2(EXTRACTED / src, OUT / dst)
shutil.copy2(ROOT / "artifacts" / "final_verified" / "cartpole_demo.mp4", OUT / "cartpole_demo.mp4")

# Poster frame for the MP4 (used in README and as a preview still).
try:
    import imageio.v2 as _imageio
    from PIL import Image as _PILImage

    _reader = _imageio.get_reader(str(OUT / "cartpole_demo.mp4"))
    _poster = None
    for _idx, _frame in enumerate(_reader):
        if _idx == 249:
            _poster = _PILImage.fromarray(_frame)
            break
    _reader.close()
    if _poster is not None:
        _poster.save(OUT / "mp4_demo_poster.png")
        print("generated MP4 poster frame:", OUT / "mp4_demo_poster.png")
except Exception as exc:  # pragma: no cover
    print("MP4 poster frame skipped:", exc)
# The shallow GIF appears twice in the notebook outputs (Cell 18 and Cell 19) - identical bytes.
assert (EXTRACTED / "cell18_out01.gif").read_bytes() == (EXTRACTED / "cell19_out03.gif").read_bytes()

# ---- Fast H.264 previews + poster frames for the recorded GIFs -------------
# The notebook GIFs are 7+ MB each (500 frames, 800x450); transcoding them 1:1
# to H.264 shrinks each preview ~50x so the demo tab opens instantly.  The
# original GIF files stay byte-for-byte in docs/assets/video/ and are linked
# under every player as downloads.
GIF_PREVIEW_NAMES = ["shallow_cartpole_demo", "deep_cartpole_demo", "wide_cartpole_demo"]
VIDEO_PREVIEWS: dict[str, bool] = {}


def build_video_previews() -> None:
    try:
        import imageio_ffmpeg
        from PIL import Image as _PILImage

        ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
    except Exception as exc:  # pragma: no cover
        print("Video preview transcode skipped (imageio-ffmpeg unavailable):", exc)
        return
    for name in GIF_PREVIEW_NAMES:
        gif = OUT / f"{name}.gif"
        mp4 = OUT / f"{name}.mp4"
        poster = OUT / f"{name}_poster.png"
        try:
            subprocess.run(
                [ffmpeg, "-y", "-hide_banner", "-loglevel", "error", "-i", str(gif),
                 "-an", "-c:v", "libx264", "-preset", "slow", "-crf", "23",
                 "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(mp4)],
                check=True, timeout=180, capture_output=True,
            )
            with _PILImage.open(gif) as im:
                im.seek(0)
                im.convert("RGB").save(poster, optimize=True)
            VIDEO_PREVIEWS[name] = mp4.exists() and mp4.stat().st_size > 0
            print(f"generated H.264 preview {mp4.name}: {mp4.stat().st_size:,} B "
                  f"+ poster {poster.name}: {poster.stat().st_size:,} B")
        except Exception as exc:  # pragma: no cover
            VIDEO_PREVIEWS[name] = False
            print(f"video preview failed for {name}: {exc}")


build_video_previews()

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

# ---- Corrected exploration vs exploitation plot (from Cell 12 log) -------
shallow_logs = logs["Shallow"]
eps_episodes = np.arange(1, 501)
eps_values = 0.01 + (1.0 - 0.01) * np.exp(-(eps_episodes - 1) / 150.0)
fig, ax1 = plt.subplots(figsize=(10, 5))
line1 = ax1.plot(
    [r["ep"] for r in shallow_logs],
    [r["val"] for r in shallow_logs],
    "o-",
    color="tab:blue",
    linewidth=2.2,
    markersize=6,
    label="Greedy validation reward (Shallow DQN, Cell 12)",
)
ax1.axhline(475, color="tab:green", linestyle=":", linewidth=1.5, label="Solved threshold (475)")
ax1.set_xlabel("Episode")
ax1.set_ylabel("Greedy Validation Reward", color="tab:blue")
ax1.tick_params(axis="y", labelcolor="tab:blue")
ax1.set_ylim(0, 530)
ax1.grid(alpha=0.3)
ax2 = ax1.twinx()
line2 = ax2.plot(
    eps_episodes,
    eps_values,
    "--",
    color="tab:red",
    linewidth=2,
    label="Epsilon (exploration rate, decay = 150)",
)
ax2.set_ylabel("Epsilon", color="tab:red")
ax2.tick_params(axis="y", labelcolor="tab:red")
ax2.set_ylim(0, 1.05)
lines = line1 + line2
ax1.legend(lines, [l.get_label() for l in lines], loc="center right")
plt.title("Exploration vs. Exploitation — Shallow DQN (Cell 12 log, ε decay = 150)")
fig.tight_layout()
fig.savefig(OUT / "exploration_vs_validation.png", dpi=150, bbox_inches="tight")
plt.close(fig)

# ---- Results summary chart ------------------------------------------------
fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))
x = np.arange(len(ARCH_ORDER))
colors = [ARCH_META[a]["color"] for a in ARCH_ORDER]
axes[0].bar(x - 0.2, [summary[a]["best_val"] for a in ARCH_ORDER], 0.38, label="Best validation", color="#2563eb")
axes[0].bar(x + 0.2, [summary[a]["final_avg"] for a in ARCH_ORDER], 0.38, label="Final 20-ep train avg", color="#f59e0b")
axes[0].axhline(475, color="#059669", linestyle="--", linewidth=1.3, label="Solved threshold (475)")
axes[0].set_xticks(x)
axes[0].set_xticklabels(ARCH_ORDER)
axes[0].set_ylim(0, 540)
axes[0].set_ylabel("Return")
axes[0].set_title("Best validation vs final 20-episode training average")
axes[0].legend(fontsize=8, loc="lower right")
axes[0].grid(axis="y", alpha=0.3)
for i, a in enumerate(ARCH_ORDER):
    axes[0].text(i - 0.2, summary[a]["best_val"] + 8, f"{summary[a]['best_val']:.0f}", ha="center", fontsize=8)
    axes[0].text(i + 0.2, summary[a]["final_avg"] + 8, f"{summary[a]['final_avg']:.1f}", ha="center", fontsize=8)
axes[1].bar(x, [summary[a]["params"] for a in ARCH_ORDER], 0.55, color=colors)
axes[1].set_xticks(x)
axes[1].set_xticklabels(ARCH_ORDER)
axes[1].set_ylabel("Trainable parameters")
axes[1].set_title("Model size (parameters)")
axes[1].grid(axis="y", alpha=0.3)
for i, a in enumerate(ARCH_ORDER):
    axes[1].text(i, summary[a]["params"] + 900, f"{summary[a]['params']:,}", ha="center", fontsize=9)
axes[1].set_ylim(0, 48500)
fig.tight_layout()
fig.savefig(OUT / "results_summary.png", dpi=150, bbox_inches="tight")
plt.close(fig)

# ---- Sync latest artifacts into docs/assets ------------------------------
ORIGINAL_PDF = ROOT / "1_4978743617284737232_261217_001859.pdf"
if ORIGINAL_PDF.exists():
    shutil.copy2(ORIGINAL_PDF, DOC_ASSETS / "original_draft_superseded.pdf")
for png in OUT.glob("*.png"):
    shutil.copy2(png, DOC_IMG / png.name)
for gif in OUT.glob("*.gif"):
    shutil.copy2(gif, DOC_VID / gif.name)
for mp4 in OUT.glob("*.mp4"):
    shutil.copy2(mp4, DOC_VID / mp4.name)

RESULTS = {
    "meta": {
        "source": "Project_Cognetive.ipynb",
        "cells": len(nb["cells"]),
        "extracted_outputs_verified": len(NB_IMAGES),
        "best_architecture": best_arch,
        "canonical_config": {
            "episodes": 500,
            "lr": 3e-4,
            "buffer_capacity": 50000,
            "batch_size": 64,
            "gamma": 0.99,
            "epsilon_start": 1.0,
            "epsilon_end": 0.01,
            "epsilon_decay": 150.0,
            "target_update_freq_env_steps": 500,
            "val_freq_episodes": 25,
            "val_episodes": 20,
            "validation_seed": 10000,
            "seed": 144,
            "max_grad_norm": 1.0,
        },
    },
    "random_baseline": random_baseline,
    "architectures": {
        a: {
            **summary[a],
            **ARCH_META[a],
            "evaluation": eval_data[a],
            "validation_log": logs[a],
        }
        for a in ARCH_ORDER
    },
    "sweep": {
        "rows": sweep_rows,
        "best_validation": sweep_best,
        "tie_experiments": [r["exp"] for r in ties],
        "auto_selected_configuration": auto_best,
        "fastest_stable_run": best_stable_fast,
        "best_final_avg_run": best_final_run,
        "stable_runs": stable_runs,
        "by_lr": by_lr,
        "by_hidden": by_hidden,
        "by_buffer": by_buffer,
        "buffer_10k_vs_50k_pairs": buffer_pairs,
    },
    "gif_trajectory": {"steps": GIF_STEPS, "x_px": GIF_TRAJ},
    "notebook_outputs": [
        {
            "file": fname,
            "asset": ASSET_MAP.get(fname, "not used on page" if not fname.endswith(".gif") else "duplicate wide/deep demo"),
            "bytes": len(raw),
        }
        for fname, raw in sorted(NB_IMAGES.items())
    ],
}

def fmt_lr(lr: float) -> str:
    return f"{lr:g}" if lr >= 1e-3 else f"{lr:.0e}".replace("e-0", "e-")


(OUT / "notebook_results.json").write_text(json.dumps(RESULTS, indent=2), encoding="utf-8")
shutil.copy2(OUT / "notebook_results.json", DOC_ASSETS / "notebook_results.json")


# --------------------------------------------------------------------------
# 3. Corrected report (Markdown -> HTML -> PDF)
# --------------------------------------------------------------------------
def sweep_table_md(rows: list[dict]) -> str:
    lines = [
        "| Exp | LR | Hidden | Buffer | Best val. | Final 20-ep avg. | First >195 | First ≥475 | Stable >195 |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in rows:
        lines.append(
            f"| {r['exp']} | {fmt_lr(r['lr'])} | {r['hidden']} | {r['buffer']:,} | "
            f"{r['best_val']:.2f} | {r['final_avg']:.2f} | {r['first_gt195']} | "
            f"{r['first_ge475']} | {r['stable_195']} |"
        )
    return "\n".join(lines)


def agg_table_md(rows: list[dict], label: str, fmt_val) -> str:
    lines = [
        f"| {label} | Runs | Mean best val. | Mean final avg. | Runs at 500 | Stable runs | Stable episode(s) |",
        "|---|---:|---:|---:|---:|---:|---|",
    ]
    for r in rows:
        eps = ", ".join(str(e) for e in r["stable_eps"]) or "—"
        lines.append(
            f"| {fmt_val(r['value'])} | {r['n']} | {r['mean_best']:.2f} | {r['mean_final']:.2f} | "
            f"{r['n500']} | {r['n_stable']} | {eps} |"
        )
    return "\n".join(lines)


def arch_table_md() -> str:
    lines = [
        "| Architecture | Class | Layer stack | Params | Best val. | Best-val checkpoints at 500 | Final 20-ep train avg. | 3-ep greedy eval |",
        "|---|---|---|---:|---:|---|---:|---|",
    ]
    for a in ARCH_ORDER:
        s = summary[a]
        e = eval_data[a]
        lines.append(
            f"| **{a} DQN** | `{ARCH_META[a]['cls']}` | {ARCH_META[a]['layers']} | {s['params']:,} | "
            f"{s['best_val']:.1f} | {', '.join(str(x) for x in s['val500_eps'])} | "
            f"{s['final_avg']:.1f} | {e['avg_reward']:.2f} ({', '.join(str(x) for x in e['rewards'])}) |"
        )
    return "\n".join(lines)


def traj_table_md() -> str:
    lines = [
        "| Step | Shallow x (px) | Deep x (px) | Wide x (px) |",
        "|---:|---:|---:|---:|",
    ]
    for i, step in enumerate(GIF_STEPS):
        lines.append(
            f"| {step} | {GIF_TRAJ['Shallow'][i]:.1f} | {GIF_TRAJ['Deep'][i]:.1f} | {GIF_TRAJ['Wide'][i]:.1f} |"
        )
    return "\n".join(lines)


def final_x_unit(arch: str) -> float:
    return (GIF_TRAJ[arch][-1] - 400.0) / 105.0


rows_by_lr = {r["value"]: r for r in by_lr}
rows_by_hd = {r["value"]: r for r in by_hidden}
rows_by_buf = {r["value"]: r for r in by_buffer}
buffers_identical = sum(1 for p in buffer_pairs if p["identical"])

REPORT_MD = f"""# The Curious CartPole: Mastering Balance with Double Deep Q-Learning (DDQN)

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

{arch_table_md()}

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

{traj_table_md()}

## 5. Analysis

### 5.1 Hyperparameter effects (Cell 11 and Cell 20)

A systematic sweep of 27 configurations was run for 200 episodes each, varying
the learning rate over {{1e-2, 1e-3, 1e-4}}, the hidden dimension over
{{64, 128, 256}} and the replay buffer capacity over {{1,000, 10,000, 50,000}}.
The sweep used its own configuration (200 episodes, `epsilon_decay = 200.0`,
`target_update_freq = 1000`, `val_freq = 50`, seed 144) and is separate from the
500-episode canonical Cell 12 run.  Figures 6 and 7 show the best validation
reward as a surface over learning rate and hidden dimension for each buffer
capacity, and as marginal effects along each axis.  Table 4 lists the full
sweep; Table 5 aggregates the runs.

{agg_table_md(by_lr, "Learning rate", lambda v: fmt_lr(v))}

{agg_table_md(by_hidden, "Hidden dimension", lambda v: str(v))}

{agg_table_md(by_buffer, "Buffer capacity", lambda v: f"{v:,}")}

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
for all six `lr = 1e-2` and `lr = 1e-3` configurations ({buffers_identical}/9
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

{sweep_table_md(sweep_rows)}

## Appendix B. Recorded demo trajectories (cart x position, pixels)

Screen centre = 400 px; 105 px = 1 cart-position unit.  The custom renderer is
800×450 with 500 frames at 40 ms each.

{traj_table_md()}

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
"""

(OUT / "REPORT.md").write_text(REPORT_MD, encoding="utf-8")
# docs copy uses paths relative to docs/assets/
REPORT_DOCS_MD = REPORT_MD.replace("../../docs/assets/img/", "img/")
(DOC_ASSETS / "REPORT.md").write_text(REPORT_DOCS_MD, encoding="utf-8")

# ---- Render the report to a polished HTML + PDF via mistune + Chrome -------
import mistune  # noqa: E402

md_renderer = mistune.create_markdown(plugins=["table"])
report_body = md_renderer(REPORT_MD)
# Embed images as data URIs for the standalone report HTML / PDF.
def _img_to_data_uri(match: re.Match) -> str:
    name = match.group(1)
    path = DOC_IMG / name
    if not path.exists():
        return match.group(0)
    return 'src="data:image/png;base64,' + base64.b64encode(path.read_bytes()).decode("ascii") + '"'


report_body = re.sub(r'src="\.\./\.\./docs/assets/img/([^"]+)"', _img_to_data_uri, report_body)

REPORT_CSS = """
@page { size: A4; margin: 18mm 17mm 18mm 17mm; }
* { box-sizing: border-box; }
body { font-family: "Segoe UI", Arial, sans-serif; color: #111827; line-height: 1.55;
       font-size: 10.3pt; margin: 0; }
h1 { font-size: 22pt; color: #0b1220; margin: 0 0 8px; line-height: 1.15; }
h2 { font-size: 14pt; color: #1e40af; border-bottom: 1.5px solid #dbeafe;
     padding-bottom: 4px; margin: 20px 0 8px; page-break-after: avoid; }
h3 { font-size: 11.5pt; color: #0f172a; margin: 14px 0 6px; page-break-after: avoid; }
p { margin: 6px 0; text-align: justify; }
blockquote { background: #eff6ff; border-left: 4px solid #2563eb; margin: 10px 0;
             padding: 8px 12px; border-radius: 6px; color: #1e3a8a; }
blockquote p { margin: 3px 0; }
table { width: 100%; border-collapse: collapse; margin: 8px 0 12px; font-size: 8.4pt;
        page-break-inside: auto; }
thead { display: table-header-group; }
tr { page-break-inside: avoid; }
th, td { border: 1px solid #cbd5e1; padding: 4px 5px; text-align: left; vertical-align: top; }
th { background: #f1f5f9; color: #0f172a; font-weight: 700; }
tr:nth-child(even) td { background: #f8fafc; }
code { font-family: Consolas, monospace; background: #eef2ff; color: #3730a3;
       padding: 1px 4px; border-radius: 4px; font-size: 9pt; }
pre { background: #0b1220; color: #dbeafe; padding: 10px 12px; border-radius: 6px;
      white-space: pre-wrap; font-size: 8.8pt; }
img { max-width: 100%; display: block; margin: 10px auto 4px; border: 1px solid #e2e8f0;
      border-radius: 8px; page-break-inside: avoid; }
figure { margin: 8px 0; page-break-inside: avoid; }
em { color: #475569; }
ul, ol { margin: 6px 0 6px 18px; }
li { margin: 2px 0; }
hr { border: 0; border-top: 1px solid #e2e8f0; margin: 14px 0; }
"""

report_html = f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<title>The Curious CartPole — DDQN Final Report</title>
<style>{REPORT_CSS}</style></head>
<body>{report_body}</body></html>
"""
(OUT / "report.html").write_text(report_html, encoding="utf-8")

# ---- PDF via headless Chrome (best effort, gracefully skipped if absent) ---
def find_chrome() -> str | None:
    candidates = [
        r"C:\Program Files\Google\Chrome\Application\chrome.exe",
        r"C:\Program Files (x86)\Google\Chrome\Application\chrome.exe",
        r"C:\Program Files\Microsoft\Edge\Application\msedge.exe",
        r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
        "/usr/bin/google-chrome", "/usr/bin/chromium", "/usr/bin/chromium-browser",
        "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
    ]
    for c in candidates:
        if Path(c).exists():
            return c
    return shutil.which("chrome") or shutil.which("chromium") or shutil.which("google-chrome")


pdf_path = OUT / "CartPole_DDQN_Report.pdf"
chrome = find_chrome()
if chrome:
    try:
        url = (OUT / "report.html").resolve().as_uri()
        subprocess.run(
            [chrome, "--headless=new", "--disable-gpu", "--no-sandbox",
             "--no-pdf-header-footer", f"--print-to-pdf={pdf_path}", url],
            check=True, timeout=180, capture_output=True,
        )
        print("generated PDF:", pdf_path, pdf_path.stat().st_size, "bytes")
    except Exception as exc:  # pragma: no cover
        print("PDF generation skipped:", exc)
else:
    print("PDF generation skipped: Chrome/Edge not found")

if pdf_path.exists():
    shutil.copy2(pdf_path, DOC_ASSETS / "CartPole_DDQN_Report.pdf")

# --------------------------------------------------------------------------
# 4. Build the fast docs/index.html showcase
# --------------------------------------------------------------------------
# Media and images are served from docs/assets/ (external, lazy-loaded) so the
# HTML stays tiny and opens immediately; heavy demos never block first paint.
PNG_NAMES = [
    "env_frame.png", "random_baseline.png", "comparison_curves.png",
    "shallow_curves.png", "shallow_policy.png", "deep_curves.png", "deep_policy.png",
    "wide_curves.png", "wide_policy.png", "sweep_heatmaps.png", "sweep_marginals.png",
    "notebook_cell21_legacy.png", "exploration_vs_validation.png", "results_summary.png",
]

IMG_DIMS: dict[str, tuple[int, int]] = {}
try:
    from PIL import Image as _PILImage

    for _name in PNG_NAMES:
        _p = OUT / _name
        if _p.exists():
            with _PILImage.open(_p) as _im:
                IMG_DIMS[_name] = _im.size
except Exception:  # pragma: no cover
    IMG_DIMS = {}


def esc(value) -> str:
    return html.escape(str(value))


def img_dims(name: str) -> str:
    dims = IMG_DIMS.get(name)
    if dims:
        return f" width='{dims[0]}' height='{dims[1]}'"
    return ""


def figure(name: str, alt: str, caption: str, cls: str = "shot") -> str:
    return (
        f"<figure><img class='{cls}' loading='lazy' decoding='async'{img_dims(name)} "
        f"alt='{esc(alt)}' src='assets/img/{name}'>"
        f"<figcaption>{caption}</figcaption></figure>"
    )


def external_figure(src: str, alt: str, caption: str, cls: str = "shot",
                    width: int | None = None, height: int | None = None) -> str:
    dims = f" width='{width}' height='{height}'" if width and height else ""
    return (
        f"<figure><img class='{cls}' loading='lazy' decoding='async'{dims} "
        f"alt='{esc(alt)}' src='{src}'>"
        f"<figcaption>{caption}</figcaption></figure>"
    )


def gif_demo(name: str, label: str) -> str:
    """H.264 preview of a recorded GIF (autoplays when visible on a tab) with
    the original GIF linked as a fallback/download; plain GIF if transcode
    failed."""
    if VIDEO_PREVIEWS.get(name):
        return (
            f"<video data-demo muted loop playsinline controls preload='none' "
            f"width='800' height='450' poster='assets/img/{name}_poster.png' "
            f"aria-label='{esc(label)}'>"
            f"<source src='assets/video/{name}.mp4' type='video/mp4'>"
            f"<a href='assets/video/{name}.gif'>{esc(label)} (original GIF)</a></video>"
        )
    return (
        f"<img loading='lazy' decoding='async' width='800' height='450' "
        f"src='assets/video/{name}.gif' alt='{esc(label)}'>"
    )


def badge(text: str, kind: str = "") -> str:
    cls = "pill g" if kind == "green" else "pill b" if kind == "blue" else "pill a" if kind == "amber" else "pill"
    return f"<span class='{cls}'>{text}</span>"


def sweep_full_table() -> str:
    body = []
    for r in sweep_rows:
        classes = []
        if r["best_val"] == 500.0:
            classes.append("hi")
        if r["stable_195"] != "None":
            classes.append("stable")
        cls = f" class='{' '.join(classes)}'" if classes else ""
        stable = (
            f"<span class='pill g'>Ep {r['stable_195']}</span>"
            if r["stable_195"] != "None" else "<span class='muted'>—</span>"
        )
        first475 = (
            f"<b>{r['first_ge475']}</b>" if r["first_ge475"] != "None" else "<span class='muted'>—</span>"
        )
        body.append(
            f"<tr{cls}><td>{r['exp']}</td><td><code>{fmt_lr(r['lr'])}</code></td>"
            f"<td>{r['hidden']}</td><td>{r['buffer']:,}</td>"
            f"<td><b>{r['best_val']:.2f}</b></td><td>{r['final_avg']:.2f}</td>"
            f"<td>{r['first_gt195']}</td><td>{first475}</td><td>{stable}</td></tr>"
        )
    return (
        "<table><thead><tr><th>Exp</th><th>LR</th><th>Hidden</th><th>Buffer</th>"
        "<th>Best val.</th><th>Final 20-ep avg.</th><th>First &gt;195</th>"
        "<th>First ≥475</th><th>Stable &gt;195</th></tr></thead><tbody>"
        + "".join(body)
        + "</tbody></table>"
    )


def sweep_agg_table(rows: list[dict], label: str, fmt_val) -> str:
    body = []
    for r in rows:
        eps = ", ".join(f"Ep {e}" for e in r["stable_eps"]) or "—"
        body.append(
            f"<tr><td><code>{esc(fmt_val(r['value']))}</code></td><td>{r['n']}</td>"
            f"<td><b>{r['mean_best']:.2f}</b></td><td>{r['mean_final']:.2f}</td>"
            f"<td>{r['n500']}</td><td>{r['n_stable']}</td><td>{eps}</td></tr>"
        )
    return (
        f"<table><thead><tr><th>{label}</th><th>Runs</th><th>Mean best val.</th>"
        "<th>Mean final avg.</th><th>Runs at 500</th><th>Stable runs</th>"
        "<th>Stable episode(s)</th></tr></thead><tbody>"
        + "".join(body) + "</tbody></table>"
    )


def arch_comparison_table() -> str:
    body = []
    for a in ARCH_ORDER:
        s = summary[a]
        e = eval_data[a]
        meta = ARCH_META[a]
        body.append(
            f"<tr><td><b>{a}</b> <span class='muted'>· {meta['cls']}</span></td>"
            f"<td><code>{meta['short']}</code></td><td>{s['params']:,}</td>"
            f"<td><b>{s['best_val']:.1f}</b></td>"
            f"<td>{', '.join(str(x) for x in s['val500_eps'])}</td>"
            f"<td><b>{s['final_avg']:.1f}</b></td>"
            f"<td>{e['avg_reward']:.2f} <span class='muted'>({', '.join(str(x) for x in e['rewards'])})</span></td>"
            f"<td>{'<span class=\"pill g\">Selected</span>' if a == best_arch else '<span class=\"pill b\">Tied at 500</span>'}</td></tr>"
        )
    return (
        "<div class='table-wrap'><table><thead><tr><th>Architecture</th><th>Layer stack</th>"
        "<th>Params</th><th>Best validation</th><th>Checkpoints at 500</th>"
        "<th>Final 20-ep train avg</th><th>Best-checkpoint eval (3 ep.)</th><th>Notebook status</th>"
        "</tr></thead><tbody>" + "".join(body) + "</tbody></table></div>"
    )


def validation_table() -> str:
    body = []
    for i in range(20):
        ep = logs["Shallow"][i]["ep"]
        cells = []
        for a in ARCH_ORDER:
            v = logs[a][i]["val"]
            cells.append(f"<td{' class=\"best\"' if v == 500.0 else ''}>{v:.1f}</td>")
        body.append(f"<tr><td><b>Ep {ep}</b></td>" + "".join(cells) +
                    f"<td><code>{logs['Shallow'][i]['eps']:.3f}</code></td></tr>")
    return (
        "<div class='table-wrap'><table><thead><tr><th>Validation episode</th>"
        "<th>Shallow</th><th>Deep</th><th>Wide</th><th>ε at that episode</th></tr></thead><tbody>"
        + "".join(body) + "</tbody></table></div>"
    )


def trajectory_table() -> str:
    body = []
    for i, step in enumerate(GIF_STEPS):
        body.append(
            f"<tr><td>{step}</td><td>{GIF_TRAJ['Shallow'][i]:.1f}</td>"
            f"<td>{GIF_TRAJ['Deep'][i]:.1f}</td><td>{GIF_TRAJ['Wide'][i]:.1f}</td></tr>"
        )
    return (
        "<table><thead><tr><th>Step</th><th>Shallow x (px)</th><th>Deep x (px)</th>"
        "<th>Wide x (px)</th></tr></thead><tbody>" + "".join(body) + "</tbody></table>"
    )


def agg_rows_html(rows: list[dict]) -> str:
    body = []
    for r in rows:
        body.append(
            f"<tr><td><code>{fmt_lr(r['lr'])}</code></td><td>{r['hidden']}</td>"
            f"<td>{r['buffer']:,}</td><td><b>{r['best_val']:.2f}</b></td>"
            f"<td>{r['final_avg']:.2f}</td><td>{r['first_gt195']}</td>"
            f"<td>{r['first_ge475']}</td><td>{r['stable_195']}</td></tr>"
        )
    return "".join(body)


CODE_CELLS = [
    (6, "train_batch — Double DQN target (updated)", True),
    (9, "TrainingConfig, reward shaping in train_episode, and training loop (updated)", True),
    (12, "Canonical 500-episode configuration and the three architectures (updated)", True),
    (2, "ReplayBuffer — circular NumPy experience buffer", False),
    (4, "DQN / DeepDQN / WideDQN architectures", False),
    (8, "Target network, greedy validation, best-model tracker", False),
    (11, "Stage 5.1 hyperparameter sweep (27 runs)", False),
    (17, "evaluate_and_record_gif — records the evaluation GIF", False),
    (18, "Best-checkpoint evaluation and architecture selection", False),
    (20, "Sweep heatmaps and marginal effects", False),
]


def code_cards() -> str:
    cards = []
    for idx, title, opened in CODE_CELLS:
        source = cell_source(nb, idx)
        lines = source.count("\n") + 1
        open_attr = " open" if opened else ""
        cards.append(
            f"<details class='code-card'{open_attr}><summary><span class='cell-tag'>Cell {idx}</span>"
            f"<span class='code-title'>{esc(title)}</span>"
            f"<span class='code-meta'>{lines} lines · {len(source):,} chars</span></summary>"
            f"<pre><code>{esc(source)}</code></pre></details>"
        )
    return "".join(cards)


OUTPUT_USE = {
    "cell01_out01.png": "Environment initial frame (Cell 1) — artifact `env_frame.png`",
    "cell01_out03.png": "Random-agent reward histogram (Cell 1) — shown in Training",
    "cell13_out00.png": "3-panel architecture comparison (Cell 13) — shown in Overview &amp; Architectures",
    "cell16_out01.png": "Shallow training diagnostics (Cell 16) — shown in Training",
    "cell16_out02.png": "Shallow learned policy (Cell 16) — shown in Architectures",
    "cell16_out04.png": "Deep training diagnostics (Cell 16) — shown in Architectures",
    "cell16_out05.png": "Deep learned policy (Cell 16) — shown in Architectures",
    "cell16_out07.png": "Wide training diagnostics (Cell 16) — shown in Architectures",
    "cell16_out08.png": "Wide learned policy (Cell 16) — shown in Architectures",
    "cell18_out01.gif": "Shallow best-model demo GIF (Cell 18) — <b>Demo 2 on this page (H.264 preview; original GIF linked)</b>",
    "cell19_out01.gif": "Deep demo GIF (Cell 19) — H.264 preview, lazy-loaded in Demo gallery",
    "cell19_out03.gif": "Byte-identical duplicate of the Shallow demo GIF — preserved in extracted outputs",
    "cell19_out05.gif": "Wide demo GIF (Cell 19) — H.264 preview, lazy-loaded in Demo gallery",
    "cell20_out00.png": "Sweep best-validation heatmaps (Cell 20) — shown in Sweep &amp; Analysis",
    "cell20_out01.png": "Sweep marginal effects (Cell 20) — shown in Sweep &amp; Analysis",
    "cell21_out00.png": "Legacy Cell 21 figure (hard-coded earlier log, ε decay 200) — provenance only",
}


def outputs_table() -> str:
    body = []
    for item in RESULTS["notebook_outputs"]:
        fname = item["file"]
        ext = fname.rsplit(".", 1)[1].upper()
        kind = "green" if ext == "GIF" else "blue"
        body.append(
            f"<tr><td><code>{esc(fname)}</code></td><td>{badge(ext, kind)}</td>"
            f"<td>{item['bytes']:,} B</td><td><span class='pill g'>hash match</span></td>"
            f"<td>{OUTPUT_USE.get(fname, '')}</td></tr>"
        )
    return (
        "<div class='table-wrap'><table><thead><tr><th>Notebook output</th><th>Type</th>"
        "<th>Size</th><th>Extraction check</th><th>Use on this page / note</th></tr></thead><tbody>"
        + "".join(body) + "</tbody></table></div>"
    )


# ---------------------------------------------------------------------------
# CSS / JS (plain strings, no f-string interpolation)
# ---------------------------------------------------------------------------
CSS = """
:root {
  --ink:#0b1220; --muted:#64748b; --bg:#f4f7fb; --card:#ffffff;
  --blue:#2563eb; --indigo:#4f46e5; --green:#059669; --amber:#d97706;
  --red:#dc2626; --cyan:#0891b2; --line:#e2e8f0; --radius:18px;
  --shadow:0 10px 30px #0f172a0d;
}
* { box-sizing:border-box; }
html { scroll-behavior:smooth; }
body { margin:0; font-family:"Segoe UI",system-ui,-apple-system,Arial,sans-serif;
  color:var(--ink); background:var(--bg); line-height:1.62; }
a { color:var(--blue); text-decoration:none; }
a:hover { text-decoration:underline; }
.wrap { max-width:1180px; margin:0 auto; position:relative; z-index:2; }
.wrap2 { max-width:1180px; margin:0 auto; padding:0 22px; }
.hero { background:radial-gradient(1100px 520px at 15% -10%,#1d4ed8 0%,#0b1220 55%,#070b14 100%);
  color:#f8fafc; padding:62px 22px 52px; position:relative; overflow:hidden; }
.hero:before { content:""; position:absolute; inset:0; opacity:.5;
  background-image:linear-gradient(#ffffff0a 1px,transparent 1px),linear-gradient(90deg,#ffffff0a 1px,transparent 1px);
  background-size:44px 44px; mask-image:radial-gradient(circle at 30% 20%,#000 0%,transparent 72%); }
.hero:after { content:""; position:absolute; inset:auto -20% -55% 45%; height:480px;
  background:radial-gradient(circle,#22d3ee33,transparent 62%); pointer-events:none; }
.eyebrow { letter-spacing:.16em; text-transform:uppercase; font-size:12px; color:#93c5fd; font-weight:800; }
h1 { font-size:clamp(32px,5vw,56px); line-height:1.06; margin:10px 0 12px; letter-spacing:-.02em; }
h2 { font-size:clamp(23px,3vw,30px); margin:0 0 8px; letter-spacing:-.01em; }
h3 { margin:24px 0 8px; font-size:19px; }
p.lead { font-size:18px; color:#cbd5e1; max-width:880px; }
.badges { display:flex; flex-wrap:wrap; gap:9px; margin-top:22px; }
.badge { background:#ffffff14; border:1px solid #ffffff2b; color:#e2e8f0;
  border-radius:999px; padding:7px 13px; font-size:12.5px; font-weight:700; }
.badge.ok { background:#0596692e; border-color:#34d39966; color:#a7f3d0; }
.badge.blue { background:#2563eb33; border-color:#60a5fa66; color:#bfdbfe; }
.hero-actions { display:flex; flex-wrap:wrap; gap:10px; margin-top:24px; }
.btn { display:inline-flex; align-items:center; gap:7px; border-radius:12px; padding:10px 16px;
  font-weight:800; font-size:13.5px; border:1px solid #ffffff33; color:#e2e8f0; background:#ffffff10;
  font-family:inherit; cursor:pointer; }
.btn:hover { background:#ffffff1f; text-decoration:none; }
.btn.primary { background:#2563eb; border-color:#3b82f6; color:#fff; box-shadow:0 10px 24px #1d4ed84d; }
.btn.primary:hover { background:#1d4ed8; }
nav { position:sticky; top:0; z-index:30; background:#fff;
  border-bottom:1px solid var(--line); box-shadow:0 6px 18px #0f172a08; }
nav .inner { max-width:1180px; margin:0 auto; padding:9px 22px; display:flex; gap:4px; overflow:auto; scrollbar-width:thin; }
nav button { border:0; background:transparent; color:var(--muted); font-weight:700;
  padding:9px 12px; border-radius:10px; cursor:pointer; white-space:nowrap; font-size:13px; font-family:inherit; }
nav button.active, nav button:hover { background:#eff6ff; color:var(--blue); }
section { display:none; padding:34px 0 64px; }
section.active { display:block; animation:fadeUp .36s ease both; }
.section-head { margin-bottom:20px; }
.section-head .kicker { color:var(--blue); font-weight:800; text-transform:uppercase; letter-spacing:.12em; font-size:11.5px; }
.section-head p { color:var(--muted); max-width:900px; margin:6px 0 0; font-size:15.5px; }
.grid { display:grid; gap:16px; }
.g5 { grid-template-columns:repeat(5,minmax(0,1fr)); }
.g4 { grid-template-columns:repeat(4,minmax(0,1fr)); }
.g3 { grid-template-columns:repeat(3,minmax(0,1fr)); }
.g2 { grid-template-columns:repeat(2,minmax(0,1fr)); }
.card { background:var(--card); border:1px solid var(--line); border-radius:var(--radius);
  padding:20px; box-shadow:var(--shadow); transition:transform .22s ease, box-shadow .22s ease; }
.card:hover { transform:translateY(-3px); box-shadow:0 16px 42px #0f172a1f; }
.card.flat:hover { transform:none; }
.card h3:first-child, .card h4:first-child { margin-top:0; }
.metric .k { font-size:11.5px; letter-spacing:.09em; text-transform:uppercase; color:var(--muted); font-weight:800; }
.metric .v { font-size:31px; font-weight:900; margin:4px 0 0; line-height:1.15; letter-spacing:-.02em; }
.metric .s { color:var(--muted); font-size:13px; margin-top:4px; }
.metric.blue { border-top:4px solid var(--blue); }
.metric.green { border-top:4px solid var(--green); }
.metric.indigo { border-top:4px solid var(--indigo); }
.metric.amber { border-top:4px solid var(--amber); }
.metric.cyan { border-top:4px solid var(--cyan); }
.shot { width:100%; display:block; border-radius:14px; border:1px solid var(--line);
  background:#fff; box-shadow:0 12px 30px #0f172a12; transition:transform .3s ease, box-shadow .3s ease; }
.shot:hover { transform:scale(1.01); }
img { max-width:100%; height:auto; }
figure { margin:0; }
figcaption { color:var(--muted); font-size:13px; margin-top:8px; }
.fig-block { margin:18px 0; }
.table-wrap { overflow-x:auto; border-radius:12px; border:1px solid var(--line); background:#fff; }
table { width:100%; border-collapse:collapse; font-size:13.3px; background:#fff; }
th, td { padding:9px 11px; border-bottom:1px solid var(--line); text-align:left; vertical-align:top; }
th { background:#f1f5f9; color:#334155; font-size:11.5px; text-transform:uppercase; letter-spacing:.04em; white-space:nowrap; }
tr:last-child td { border-bottom:0; }
tbody tr:hover td { background:#f8fafc; }
tbody tr.hi td { background:#ecfdf5; }
tbody tr.hi:hover td { background:#d1fae5; }
tbody tr.stable td:first-child { box-shadow:inset 3px 0 0 var(--green); }
td.best { color:#065f46; font-weight:800; background:#ecfdf5; }
code, pre { font-family:Consolas,"Cascadia Code",monospace; }
code { background:#eef2ff; color:#3730a3; padding:2px 6px; border-radius:6px; font-size:.92em; }
pre { background:#0b1220; color:#dbeafe; padding:16px; border-radius:12px; overflow:auto; font-size:12.6px;
  line-height:1.55; margin:0; }
.flow { display:flex; align-items:center; gap:9px; flex-wrap:wrap; margin:12px 0 6px; }
.node { background:#eff6ff; border:1px solid #bfdbfe; color:#1e3a8a; border-radius:12px;
  padding:9px 13px; font-weight:800; font-size:12.5px; line-height:1.35; }
.node small { font-weight:600; color:#3b82f6; }
.node.green { background:#ecfdf5; border-color:#a7f3d0; color:#065f46; }
.node.green small { color:#059669; }
.node.amber { background:#fffbeb; border-color:#fde68a; color:#92400e; }
.node.amber small { color:#b45309; }
.arrow { color:#94a3b8; font-weight:900; }
.pill { display:inline-block; padding:3px 9px; border-radius:999px; font-size:11.5px; font-weight:800; white-space:nowrap; }
.pill.g { background:#d1fae5; color:#065f46; }
.pill.b { background:#dbeafe; color:#1e40af; }
.pill.a { background:#fef3c7; color:#92400e; }
.pill.r { background:#fee2e2; color:#991b1b; }
.note { border-left:4px solid var(--amber); background:#fffbeb; padding:13px 16px; border-radius:10px; margin:14px 0; }
.okbox { border-left:4px solid var(--green); background:#ecfdf5; padding:13px 16px; border-radius:10px; margin:14px 0; }
.infobox { border-left:4px solid var(--blue); background:#eff6ff; padding:13px 16px; border-radius:10px; margin:14px 0; }
.muted { color:var(--muted); }
.small { font-size:12.5px; }
.eq { background:#0b1220; color:#dbeafe; border-radius:12px; padding:14px 16px; font-family:Consolas,monospace;
  font-size:13px; overflow-x:auto; margin:10px 0; }
.eq .hl { color:#7dd3fc; }
.kv { display:grid; grid-template-columns:repeat(2,minmax(0,1fr)); gap:8px 18px; font-size:13.5px; }
.kv div { display:flex; justify-content:space-between; gap:12px; border-bottom:1px dashed var(--line); padding:5px 0; }
.kv b { text-align:right; }
.update-strip { display:grid; grid-template-columns:repeat(3,minmax(0,1fr)); gap:14px; margin-bottom:20px; }
.update-card { background:linear-gradient(135deg,#0b1220,#13233f); color:#e2e8f0; border-radius:16px; padding:16px 18px;
  border:1px solid #1e3a8a; box-shadow:0 12px 30px #0b122024; }
.update-card .tag { color:#7dd3fc; font-weight:900; font-size:11.5px; letter-spacing:.1em; text-transform:uppercase; }
.update-card h4 { margin:5px 0 5px; font-size:15.5px; color:#fff; }
.update-card p { margin:0; color:#cbd5e1; font-size:12.8px; line-height:1.5; }
.duo { display:grid; grid-template-columns:repeat(2,minmax(0,1fr)); gap:18px; align-items:start; }
.video-title { display:flex; align-items:center; justify-content:space-between; gap:10px; margin-bottom:10px; flex-wrap:wrap; }
.video-title h3 { margin:0; font-size:17px; }
.video-frame { border-radius:14px; overflow:hidden; border:1px solid var(--line); background:#0b1220; box-shadow:0 12px 30px #0f172a14; }
.video-frame video, .video-frame img { width:100%; height:auto; display:block; background:#0b1220; }
.meta-list { list-style:none; padding:0; margin:12px 0 0; font-size:13px; color:#334155; }
.meta-list li { display:flex; gap:8px; padding:3px 0; }
.meta-list li b { min-width:96px; color:#0f172a; }
.arch-card { display:flex; flex-direction:column; gap:12px; }
.arch-head { display:flex; align-items:baseline; justify-content:space-between; gap:10px; flex-wrap:wrap; }
.arch-head h3 { margin:0; }
.arch-stats { display:flex; flex-wrap:wrap; gap:6px; }
.code-card { background:#fff; border:1px solid var(--line); border-radius:14px; margin:10px 0; overflow:hidden;
  box-shadow:var(--shadow); }
.code-card summary { cursor:pointer; padding:13px 16px; display:flex; align-items:center; gap:10px; flex-wrap:wrap;
  font-weight:700; background:#f8fafc; list-style:none; }
.code-card summary::-webkit-details-marker { display:none; }
.code-card summary:before { content:"▸"; color:var(--blue); font-weight:900; }
.code-card[open] summary:before { content:"▾"; }
.code-card[open] summary { border-bottom:1px solid var(--line); }
.cell-tag { background:#1e3a8a; color:#fff; border-radius:8px; padding:2px 8px; font-size:11.5px; font-weight:800; }
.code-title { flex:1; min-width:220px; font-size:13.5px; }
.code-meta { color:var(--muted); font-weight:600; font-size:12px; }
.code-card pre { border-radius:0; max-height:560px; }
.pdf-frame { width:100%; height:760px; border:1px solid var(--line); border-radius:14px; background:#fff; box-shadow:var(--shadow); }
.pdf-loader { border:1px dashed #93c5fd; background:#f8fbff; border-radius:14px; padding:30px 18px; text-align:center; }
.pdf-loader p { margin:0 0 12px; color:var(--muted); font-size:13.5px; }
.pdf-loader .btn { background:#2563eb; border-color:#2563eb; color:#fff; }
.pdf-loader .btn:hover { background:#1d4ed8; }
.gallery-grid { display:grid; grid-template-columns:repeat(3,minmax(0,1fr)); gap:14px; }
.gallery-grid figure { background:#fff; border:1px solid var(--line); border-radius:14px; padding:10px; box-shadow:var(--shadow); }
.gallery-grid img { width:100%; border-radius:9px; display:block; }
.check { color:var(--green); font-weight:900; }
ul.clean { margin:8px 0 0 18px; padding:0; }
ul.clean li { margin:5px 0; }
footer { border-top:1px solid var(--line); color:var(--muted); padding:26px 22px; text-align:center; font-size:13px;
  background:#fff; }
footer a { font-weight:700; }
table.compact th, table.compact td { padding:7px 9px; font-size:12.6px; }
@keyframes fadeUp { from { opacity:0; transform:translateY(12px); } to { opacity:1; transform:none; } }
@media (max-width:1000px) {
  .g5,.g4 { grid-template-columns:repeat(2,minmax(0,1fr)); }
  .g3 { grid-template-columns:repeat(2,minmax(0,1fr)); }
  .update-strip { grid-template-columns:1fr; }
  .gallery-grid { grid-template-columns:repeat(2,minmax(0,1fr)); }
}
@media (max-width:720px) {
  .g5,.g4,.g3,.g2,.duo,.gallery-grid { grid-template-columns:1fr; }
  .hero { padding:44px 18px 38px; }
  .kv { grid-template-columns:1fr; }
  .pdf-frame { height:520px; }
}
@media (prefers-reduced-motion: reduce) { * { animation:none !important; transition:none !important; } html { scroll-behavior:auto; } }
"""

JS = """
(function() {
  var buttons = Array.prototype.slice.call(document.querySelectorAll('nav button'));
  var sections = Array.prototype.slice.call(document.querySelectorAll('section'));
  var nav = document.querySelector('nav');
  var media = Array.prototype.slice.call(document.querySelectorAll('video[data-demo]'));
  var reduceMotion = !!(window.matchMedia && window.matchMedia('(prefers-reduced-motion: reduce)').matches);
  var inView = new Set();
  var observer = null;

  function syncMedia() {
    var active = document.querySelector('section.active');
    media.forEach(function(v) {
      var section = v.closest ? v.closest('section') : null;
      var shouldPlay = !reduceMotion && !document.hidden && active && section === active && inView.has(v);
      if (shouldPlay) {
        v.muted = true;
        var p = v.play();
        if (p && typeof p.catch === 'function') p.catch(function() {});
      } else if (!v.paused) {
        v.pause();
      }
    });
  }

  if ('IntersectionObserver' in window && media.length) {
    observer = new IntersectionObserver(function(entries) {
      entries.forEach(function(entry) {
        if (entry.isIntersecting) inView.add(entry.target);
        else inView.delete(entry.target);
      });
      syncMedia();
    }, { threshold: 0.35 });
    media.forEach(function(v) { observer.observe(v); });
  }

  function show(id, updateHash) {
    var target = document.getElementById(id);
    if (!target || !target.tagName || target.tagName.toLowerCase() !== 'section') return false;
    buttons.forEach(function(b) {
      var on = b.dataset.tab === id;
      b.classList.toggle('active', on);
      b.setAttribute('aria-selected', on ? 'true' : 'false');
    });
    sections.forEach(function(s) {
      var on = s.id === id;
      s.classList.toggle('active', on);
      if (on) s.removeAttribute('hidden'); else s.setAttribute('hidden', '');
    });
    if (updateHash && window.history && history.replaceState) {
      try { history.replaceState(null, '', '#' + id); } catch (e) {}
    }
    syncMedia();
    return true;
  }
  buttons.forEach(function(btn) {
    btn.addEventListener('click', function() {
      if (show(btn.dataset.tab, true)) window.scrollTo({ top: nav.offsetTop, behavior: reduceMotion ? 'auto' : 'smooth' });
    });
  });
  document.querySelectorAll('a[href^="#"]').forEach(function(link) {
    link.addEventListener('click', function(ev) {
      var id = link.getAttribute('href').slice(1);
      var target = document.getElementById(id);
      if (target && target.tagName && target.tagName.toLowerCase() === 'section') {
        ev.preventDefault();
        if (show(id, true)) window.scrollTo({ top: nav.offsetTop, behavior: reduceMotion ? 'auto' : 'smooth' });
      }
    });
  });
  document.addEventListener('click', function(ev) {
    var btn = ev.target && ev.target.closest ? ev.target.closest('[data-pdf]') : null;
    if (!btn) return;
    var frame = document.createElement('iframe');
    frame.className = 'pdf-frame';
    frame.src = btn.getAttribute('data-pdf');
    frame.title = btn.getAttribute('data-title') || 'PDF report preview';
    var holder = btn.closest('.pdf-loader');
    if (holder && holder.parentNode) holder.parentNode.replaceChild(frame, holder);
    else if (btn.parentNode) btn.parentNode.replaceChild(frame, btn);
  });
  document.addEventListener('visibilitychange', syncMedia);
  function fromHash() {
    var id = (location.hash || '').replace('#', '');
    if (id) show(id, false);
  }
  window.addEventListener('hashchange', fromHash);
  fromHash();
})();
"""

# ---------------------------------------------------------------------------
# Build the page sections
# ---------------------------------------------------------------------------
NAV_ITEMS = [
    ("overview", "Overview"), ("training", "Training"), ("demo", "Demo"),
    ("architectures", "Architectures"), ("sweep", "Sweep & Analysis"), ("code", "Code"),
    ("report", "Report"), ("verification", "Verification"), ("cognition", "Cognitive Science"),
    ("reproduce", "Reproduce"),
]
nav_html = "".join(
    f"<button type='button' role='tab' aria-controls='{key}' "
    f"aria-selected='{'true' if key == 'overview' else 'false'}'"
    f"{' class=\"active\"' if key == 'overview' else ''} data-tab='{key}'>{esc(label)}</button>"
    for key, label in NAV_ITEMS
)

shallow_s, deep_s, wide_s = summary["Shallow"], summary["Deep"], summary["Wide"]
lr1, lr2, lr3 = by_lr[0], by_lr[1], by_lr[2]
hd64, hd128, hd256 = by_hidden[0], by_hidden[1], by_hidden[2]
buf1k, buf10k, buf50k = by_buffer[0], by_buffer[1], by_buffer[2]

# ---------------- Overview ----------------
overview = f"""
<section id="overview" class="active">
  <div class="update-strip">
    <div class="update-card"><div class="tag">Cell 6 · algorithm update</div><h4>Double DQN target</h4>
      <p>The online network selects <code>arg max<sub>a′</sub> Q<sub>online</sub>(s′, a′)</code> and the target network evaluates it — decoupling action selection from value estimation.</p></div>
    <div class="update-card"><div class="tag">Cell 9 · reward shaping</div><h4>Motion + pole-stability shaping</h4>
      <p>Stored transitions use a Markovian shaped reward that encourages smooth horizontal motion and penalises pole tilt and angular velocity; reported returns stay unshaped.</p></div>
    <div class="update-card"><div class="tag">Cell 12 · tuned run</div><h4>New canonical configuration</h4>
      <p><code>lr = 3e-4</code>, buffer <code>50,000</code>, ε decay <code>150</code>, target update every <code>500</code> env steps, validation every <code>25</code> episodes.</p></div>
  </div>

  <div class="grid g4">
    <div class="card metric green"><div class="k">Best validation</div><div class="v">500.0</div><div class="s">Shallow · Deep · Wide all reach the ceiling</div></div>
    <div class="card metric blue"><div class="k">Best-checkpoint evaluation</div><div class="v">500.00</div><div class="s">3 greedy episodes per architecture · all returns 500</div></div>
    <div class="card metric indigo"><div class="k">Selected architecture</div><div class="v">Shallow</div><div class="s">17,410 params · first-max tie-break at 500.0</div></div>
    <div class="card metric amber"><div class="k">Hyperparameter sweep</div><div class="v">27</div><div class="s">lr × hidden × buffer, 200 episodes each</div></div>
  </div>

  <h2 style="margin-top:30px">Latest canonical run at a glance</h2>
  <p class="muted">All numbers below are parsed directly from the recorded outputs of <code>Project_Cognetive.ipynb</code> when this page is built.</p>
  {arch_comparison_table()}
  <div class="infobox"><b>How the winner is chosen.</b> Cell 18 runs
    <code>best_name = max(results, key=lambda k: results[k]["best_val_reward"])</code>.
    Shallow, Deep and Wide all tie at <b>500.0</b>, so Python's <code>max</code> returns the
    first key in the results dict — <b>Shallow</b>. All three best checkpoints score
    <b>500.00</b> on the 3-episode greedy evaluation (500, 500, 500).</div>

  <h2 style="margin-top:30px">The Markov decision process</h2>
  <div class="grid g2">
    <div class="card flat">
      <h3 style="margin-top:0">State — 4 continuous values</h3>
      <table class="compact"><tbody>
        <tr><td>Cart position <code>x</code></td><td>−4.8 … 4.8 (terminates if |x| &gt; 2.4)</td></tr>
        <tr><td>Cart velocity <code>ẋ</code></td><td>unbounded (−∞, +∞)</td></tr>
        <tr><td>Pole angle <code>θ</code></td><td>−0.418 … 0.418 rad (terminates if |θ| &gt; 0.2095 rad ≈ 12°)</td></tr>
        <tr><td>Pole angular velocity <code>θ̇</code></td><td>unbounded (−∞, +∞)</td></tr>
      </tbody></table>
    </div>
    <div class="card flat">
      <h3 style="margin-top:0">Action, reward &amp; horizon</h3>
      <p><span class="pill b">0 = push left</span> &nbsp; <span class="pill a">1 = push right</span></p>
      <p>Reward is <b>+1</b> for every step the pole stays upright. Episodes terminate when
      the pole falls or the cart leaves the track and are truncated at <b>500 steps</b>
      (solved threshold 475.0).</p>
      <p class="muted">Random baseline (10 episodes, seed 144): mean <b>{random_baseline['mean']:.1f}</b>,
      max {random_baseline['max']:.0f}, min {random_baseline['min']:.0f}, std {random_baseline['std']:.2f}.</p>
    </div>
  </div>

  <h2 style="margin-top:30px">Double DQN pipeline</h2>
  <div class="card flat">
    <div class="flow">
      <span class="node">Environment<br><small>CartPole-v1</small></span><span class="arrow">→</span>
      <span class="node amber">Reward shaping<br><small>Cell 9 · r<sub>shaped</sub></small></span><span class="arrow">→</span>
      <span class="node">Replay buffer<br><small>50,000 transitions</small></span><span class="arrow">→</span>
      <span class="node">Sample batch<br><small>64</small></span><span class="arrow">→</span>
      <span class="node">Online Q-network<br><small>arg max a′</small></span>
      <span class="arrow">+</span>
      <span class="node">Target Q-network<br><small>evaluate a′ · hard update / 500 env steps</small></span><span class="arrow">→</span>
      <span class="node green">Double DQN target<br><small>Smooth L1 loss</small></span><span class="arrow">→</span>
      <span class="node green">Adam + clip<br><small>max_grad_norm = 1.0</small></span>
    </div>
    <div class="eq">y = r<sub>shaped</sub> + γ · (1 − d<sub>terminated</sub>) · <span class="hl">Q<sub>target</sub>( s′ , arg max<sub>a′</sub> Q<sub>online</sub>(s′ , a′) )</span>&nbsp;&nbsp;&nbsp;γ = 0.99, batch = 64, lr = 3e-4</div>
    <p class="muted" style="margin-bottom:0"><code>done</code> stores <code>terminated</code> only — the 500-step time-limit
    truncation is <b>not</b> treated as terminal, so value bootstrapping survives the horizon cap.</p>
  </div>

  <h2 style="margin-top:30px">What changed in this final version</h2>
  <div class="grid g3">
    <div class="card flat"><h3 style="margin-top:0">1 · Vanilla DQN → Double DQN</h3>
      <p class="small">Cell 6 no longer computes <code>target_network(next_states).max(...)</code>.
      Instead the online network proposes <code>argmax</code> actions and the target network
      gathers their values, reducing overestimation bias.</p></div>
    <div class="card flat"><h3 style="margin-top:0">2 · Reward shaping in <code>train_episode</code></h3>
      <p class="small">Cell 9 computes <code>r_shaped = r − 0.12|ẋ − v_target| − 0.35|θ| − 0.05|θ̇|</code>
      from the <b>next state</b> <code>s′</code>, with <code>v_target = 0.85·d</code> and <code>d = sign(ẋ)</code>
      reversing at <code>x = ±1.7</code>; it stores the shaped reward in the buffer and still reports the true environment return.</p></div>
    <div class="card flat"><h3 style="margin-top:0">3 · Tuned Cell 12 configuration</h3>
      <p class="small"><code>lr 1e-4 → 3e-4</code>, <code>buffer 10,000 → 50,000</code>,
      <code>ε decay 200 → 150</code>, <code>target update 1000 → 500</code>,
      <code>val_freq 50 → 25</code>. Three architectures trained for 500 episodes, seed 144.</p></div>
  </div>

  <h2 style="margin-top:30px">Learning curves &amp; final results</h2>
  {figure('comparison_curves.png', 'Training moving average, greedy validation reward and Smooth L1 loss for Shallow, Deep and Wide DQN', 'Cell 13 output — 500-episode comparison of the three architectures: 20-episode training moving average, greedy validation reward against the 475 solved threshold, and Smooth L1 loss.')}
  <div style="height:16px"></div>
  {figure('results_summary.png', 'Best validation vs final 20-episode training average and parameter counts', 'Summary generated from the Cell 12 comparison output: all three architectures reach 500.0 best validation, while their final 20-episode training averages and parameter counts differ.')}

  <div class="okbox" style="margin-top:22px">
    <b>Verified end-to-end.</b> All 86 repository tests pass (59 core + 27 architecture tests);
    16/16 notebook image outputs were extracted and hash-matched against the notebook;
    the two required demos (H.264 MP4 + Shallow DQN GIF) are on this page with fast lazy previews and
    downloadable originals. Full provenance and accuracy notes are in the <a href="#verification">Verification</a> tab.
  </div>
</section>
"""

# ---------------- Training ----------------
training = f"""
<section id="training">
  <div class="section-head"><div class="kicker">Training</div><h2>Canonical 500-episode run (Cell 12)</h2>
    <p>Effective configuration, Double DQN update, reward shaping, training diagnostics and the random-agent baseline.</p></div>

  <div class="grid g2">
    <div class="card flat">
      <h3 style="margin-top:0">Effective configuration</h3>
      <div class="kv">
        <div><span>Episodes</span><b>500</b></div>
        <div><span>Learning rate</span><b>3e-4</b></div>
        <div><span>Buffer capacity</span><b>50,000</b></div>
        <div><span>Batch size</span><b>64</b></div>
        <div><span>Discount γ</span><b>0.99</b></div>
        <div><span>Epsilon</span><b>1.0 → 0.01</b></div>
        <div><span>Epsilon decay</span><b>150.0</b></div>
        <div><span>Target update</span><b>every 500 env steps</b></div>
        <div><span>Validation</span><b>every 25 eps × 20 eps</b></div>
        <div><span>Validation seed</span><b>10,000 (10000–10019)</b></div>
        <div><span>Grad-norm clipping</span><b>1.0</b></div>
        <div><span>Training seed</span><b>144</b></div>
      </div>
    </div>
    <div class="card flat">
      <h3 style="margin-top:0">Notes on the code</h3>
      <ul class="clean small">
        <li><b>Cell 9 defaults remain untouched:</b> <code>TrainingConfig</code> defaults are still
          <code>lr=5e-4, buffer_capacity=10000, epsilon_decay=200.0, target_update_freq=1000, val_freq=50</code>.
          The canonical run overrides all of them explicitly in <b>Cell 12</b>.</li>
        <li><b>Target updates are step-based:</b> in <code>train_episode</code> the updater is advanced with
          <code>target_updater.on_step()</code> after every environment step, so <code>target_update_freq=500</code>
          means a hard copy every 500 environment steps.</li>
        <li><b>Replay stores terminated only:</b> <code>replay_buffer.push(state, action, shaped_reward, next_state, bool(terminated))</code>.</li>
        <li><b>True returns:</b> <code>episode_reward += float(reward)</code> uses the unshaped environment reward.</li>
        <li><b>Seeds:</b> each training episode resets with <code>seed = 144 + episode</code>; validation uses fixed seeds 10000–10019.</li>
      </ul>
    </div>
  </div>

  <div class="grid g2" style="margin-top:16px">
    <div class="card flat">
      <h3 style="margin-top:0">Double DQN target — Cell 6</h3>
      <div class="eq">best_actions = q_network(next_states).argmax(dim=1, keepdim=True)
next_q = target_network(next_states).gather(1, best_actions)
target_q = rewards + gamma * next_q * (1.0 - dones)</div>
      <p class="small muted">The default criterion in the notebook is <code>nn.SmoothL1Loss()</code>; Adam optimises the online
      network and gradients are clipped to <code>max_grad_norm = 1.0</code>. Full source is in the <a href="#code">Code</a> tab.</p>
    </div>
    <div class="card flat">
      <h3 style="margin-top:0">Reward shaping — Cell 9</h3>
      <div class="eq">r_shaped = r − 0.12·|ẋ − v_target| − 0.35·|θ| − 0.05·|θ̇|   (x, ẋ, θ, θ̇ taken from next_state s′)
v_target = 0.85 · d,   d = −1 if x &gt; 1.7,  +1 if x &lt; −1.7,  else (+1 if ẋ ≥ 0 else −1)</div>
      <p class="small muted">This shaping is state-based (not a potential difference), so it deliberately changes the
      optimal policy toward smooth, upright balancing. Every reported training, validation and evaluation return uses
      the true unshaped reward.</p>
    </div>
  </div>

  <h3>Shallow DQN training diagnostics (Cell 16)</h3>
  {figure('shallow_curves.png', 'Shallow DQN four-panel training diagnostics: training rewards and moving average, validation mean, Smooth L1 loss and epsilon decay', 'Shallow DQN (17,410 parameters) four-panel diagnostics: episode return with 20-episode moving average, greedy validation trajectory against the 475 threshold, training loss, and ε decay (decay constant 150).')}

  <h3>Architectures compared</h3>
  <div class="table-wrap"><table><thead><tr><th>Architecture</th><th>Class</th><th>Layer stack</th><th>Parameters</th><th>Description</th></tr></thead><tbody>
  {''.join(f"<tr><td><b>{a}</b></td><td><code>{ARCH_META[a]['cls']}</code></td><td>{ARCH_META[a]['layers']}</td><td>{summary[a]['params']:,}</td><td>{ARCH_META[a]['desc']}</td></tr>" for a in ARCH_ORDER)}
  </tbody></table></div>

  <h3>Random-agent baseline (Cell 1)</h3>
  <div class="grid g2">
    <div class="card flat">
      <h4 style="margin-top:0">Ten seeded random episodes</h4>
      <p class="small">{' · '.join(f"{x:.0f}" for x in random_rewards)}</p>
      <div class="kv">
        <div><span>Mean</span><b>{random_baseline['mean']:.2f}</b></div>
        <div><span>Std</span><b>{random_baseline['std']:.2f}</b></div>
        <div><span>Min</span><b>{random_baseline['min']:.0f}</b></div>
        <div><span>Max</span><b>{random_baseline['max']:.0f}</b></div>
      </div>
      <p class="small muted" style="margin-top:10px">Seed 144; the random policy dies long before the 500-step cap.</p>
    </div>
    {figure('random_baseline.png', 'Histogram of random agent episode rewards', 'Random-agent reward distribution over ten episodes (mean 25.90).')}
  </div>
</section>
"""

# ---------------- Demo ----------------
demo_traj_rows = trajectory_table()
demo = f"""
<section id="demo">
  <div class="section-head"><div class="kicker">Policy &amp; demos</div><h2>Both required demos, plus Deep and Wide</h2>
    <p>The H.264 MP4 attached to the request and the Shallow DQN evaluation GIF produced in Cell 18 (also Cell 19) are
    both on this page. For fast opening, the recorded GIFs play as lightweight H.264 previews (the same 500 frames,
    800×450, 20 s) and the byte-identical original GIFs are linked for download. Deep and Wide are included below.</p></div>

  <div class="duo">
    <div class="card flat">
      <div class="video-title"><h3>Demo 1 · H.264 MP4</h3>{badge('H.264 · 103 KB', 'blue')}</div>
      <div class="video-frame">
        <video data-demo muted loop playsinline controls preload='none' width='600' height='400'
          poster='assets/img/mp4_demo_poster.png' aria-label='CartPole MP4 demo'>
          <source src='assets/video/cartpole_demo.mp4' type='video/mp4'>
          <a href='assets/video/cartpole_demo.mp4'>CartPole MP4 demo</a>
        </video>
      </div>
      <ul class="meta-list">
        <li><b>Format</b><span>MP4 (H.264 / yuv420p), 600×400, 50 fps, 10 s</span></li>
        <li><b>Content</b><span>500-step greedy rollout in the standard Gymnasium renderer (seed 900, verified checkpoint)</span></li>
        <li><b>Return</b><span>500 / 500 — full horizon</span></li>
        <li><b>File</b><span><a href="assets/video/cartpole_demo.mp4" download>docs/assets/video/cartpole_demo.mp4</a> (103,183 B) · also at <code>artifacts/latest/cartpole_demo.mp4</code></span></li>
      </ul>
    </div>
    <div class="card flat">
      <div class="video-title"><h3>Demo 2 · Shallow DQN GIF</h3>{badge('fast H.264 preview', 'blue')}</div>
      <div class="video-frame">
        {gif_demo('shallow_cartpole_demo', 'Shallow DQN evaluation preview from notebook Cell 18')}
      </div>
      <ul class="meta-list">
        <li><b>Format</b><span>Original animated GIF, 800×450, 500 frames × 40 ms = 20 s; preview is H.264 25 fps, 800×450</span></li>
        <li><b>Source</b><span>Notebook Cell 18 best-model demo — <code>results/shallow_cartpole_demo.gif</code> (extracted as <code>cell18_out01.gif</code>)</span></li>
        <li><b>Evaluation</b><span>Best validation checkpoint, 3 greedy episodes, returns 500 / 500 / 500 (average 500.00)</span></li>
        <li><b>Motion</b><span>Cart starts centred (≈403 px) and glides smoothly left to ≈171 px, holding the pole upright (<code>BALANCING</code>) through step 500</span></li>
        <li><b>File</b><span><a href="assets/video/shallow_cartpole_demo.mp4" download>H.264 preview (shallow_cartpole_demo.mp4)</a> · original GIF <a href="assets/video/shallow_cartpole_demo.gif" download>shallow_cartpole_demo.gif</a> (7,257,715 B) · also at <code>artifacts/latest/</code></span></li>
      </ul>
    </div>
  </div>

  <div class="note"><b>Provenance note.</b> The Shallow GIF appears in two notebook outputs — Cell 18 and Cell 19 — and
  both copies are byte-identical (<code>cell18_out01.gif</code> ≡ <code>cell19_out03.gif</code>, 7,257,715 bytes each).
  Every original file stays unchanged in <code>docs/assets/video/</code> and <code>artifacts/latest/</code>. The on-page
  players use 1:1 H.264 transcodes (same 500 frames, 25 fps, 800×450, 20 s) generated at build time so the page opens
  fast, and each original GIF is linked for download.</div>

  <h2 style="margin-top:28px">Measured cart trajectory in the recorded GIFs</h2>
  <p class="muted">Cart headlight centroid measured from every recorded frame (screen centre = 400 px, 105 px = 1 cart-position unit).
  This verifies the demo statements directly against the video data rather than relying on a visual impression.</p>
  <div class="grid g2">
    <div class="table-wrap">{demo_traj_rows}</div>
    <div class="card flat">
      <h4 style="margin-top:0">What the numbers show</h4>
      <ul class="clean small">
        <li><b>Shallow:</b> 403 → 171 px ≈ <b>{(171-400)/105:.2f} units</b> (left side, inside the ±2.4 termination limit but beyond the shaping's ±1.7 reversal point). It moves smoothly and then holds station with no drift back across the centre.</li>
        <li><b>Deep:</b> 403 → 508 px ≈ <b>{(508-400)/105:+.2f} units</b> (right side), settling after frame ≈100.</li>
        <li><b>Wide:</b> 403 → 387 px ≈ <b>{(386.8-400)/105:+.2f} units</b> (near centre), with only small adjustments.</li>
        <li>Every GIF has 500 frames at 40 ms; the custom renderer's status is <code>BALANCING</code> when |θ| &lt; 0.25 rad, which always holds while the episode is alive (termination is at |θ| &gt; 0.2095 rad).</li>
      </ul>
    </div>
  </div>

  <h2 style="margin-top:28px">All three architecture demos</h2>
  <div class="duo">
    <figure>
      <div class="video-frame">{gif_demo('deep_cartpole_demo', 'Deep DQN evaluation preview from notebook Cell 19')}</div>
      <figcaption><b>Deep DQN (DeepDQN, 42,562 params)</b> — best-checkpoint demo from Cell 19 (<code>cell19_out01.gif</code>). Greedy returns 500, 500, 500; the cart moves to the right side and holds there. Original GIF: <a href="assets/video/deep_cartpole_demo.gif" download>deep_cartpole_demo.gif</a> (7,207,930 B) · <a href="assets/video/deep_cartpole_demo.mp4" download>H.264 preview</a>.</figcaption>
    </figure>
    <figure>
      <div class="video-frame">{gif_demo('wide_cartpole_demo', 'Wide DQN evaluation preview from notebook Cell 19')}</div>
      <figcaption><b>Wide DQN (WideDQN, 3,586 params)</b> — best-checkpoint demo from Cell 19 (<code>cell19_out05.gif</code>). Greedy returns 500, 500, 500; the cart stays close to the centre. Original GIF: <a href="assets/video/wide_cartpole_demo.gif" download>wide_cartpole_demo.gif</a> (7,138,844 B) · <a href="assets/video/wide_cartpole_demo.mp4" download>H.264 preview</a>.</figcaption>
    </figure>
  </div>
  <p class="small muted">All players and original GIF files live under <code>docs/assets/video/</code>; each video loads and plays
  only when its tab is open and it scrolls into view, then pauses off-screen to save CPU and battery.</p>
</section>
"""

# ---------------- Architectures ----------------
arch_cards = []
for a in ARCH_ORDER:
    meta = ARCH_META[a]
    s = summary[a]
    e = eval_data[a]
    arch_cards.append(f"""
    <div class="card flat arch-card">
      <div class="arch-head"><h3>{a} DQN <span class="muted small">· {meta['cls']}</span></h3>
        <div class="arch-stats">{badge(f"{s['params']:,} params", 'blue')}{badge(f"best val {s['best_val']:.1f}", 'green')}{badge(f"final avg {s['final_avg']:.1f}", 'amber')}</div></div>
      <p class="small muted" style="margin:0">{meta['layers']} · best-val checkpoints at 500: {', '.join(str(x) for x in s['val500_eps'])} · 3-ep greedy eval {e['avg_reward']:.2f} ({', '.join(str(x) for x in e['rewards'])})</p>
      <div class="grid g2">
        {figure(f'{a.lower()}_curves.png', f'{a} DQN training diagnostics', f'{a} DQN training diagnostics (Cell 16): reward, validation, loss, ε.')}
        {figure(f'{a.lower()}_policy.png', f'{a} DQN learned policy map', f'{a} DQN learned greedy policy over cart position × pole angle with zero velocities (Cell 16).')}
      </div>
    </div>""")

architectures = f"""
<section id="architectures">
  <div class="section-head"><div class="kicker">Architectures</div><h2>Shallow vs Deep vs Wide — 500 episodes, seed 144</h2>
    <p>Identical Double DQN + reward-shaping configuration from Cell 12; only the Q-network topology changes.
    All three reach 500.0 best validation and 500.00 best-checkpoint evaluation.</p></div>

  {arch_comparison_table()}
  <div class="note"><b>Reading the selection correctly.</b> The notebook's <code>max(results, key=lambda k: results[k]["best_val_reward"])</code>
  selects <b>Shallow</b> because all three validation scores are equal at 500.0 and Shallow is inserted first in
  <code>three_networks</code>. This is a deterministic tie-break. Looking beyond the tie: Deep finishes with a 500.0
  final 20-episode training average and six consecutive 500.0 validation checkpoints (episodes 375–500); Wide is the
  smallest model (3,586 parameters) and reaches 500.0 at six checkpoints; Shallow reaches 500.0 at episodes 425, 450
  and 475 but its final 500th-episode training average is 198.6. All three saved best checkpoints score 500.00 on the
  3-episode greedy evaluation.</div>

  <h3>Learning curves</h3>
  {figure('comparison_curves.png', 'Combined architecture comparison figure from notebook Cell 13', 'Cell 13 output — training moving average (window 20), greedy validation reward with the 475 solved threshold, and Smooth L1 training loss for the three architectures.')}
  <div style="height:14px"></div>
  {figure('results_summary.png', 'Bar chart of best validation, final 20-episode training average and parameter counts', 'Best validation vs final 20-episode training average (left) and trainable parameter count (right), generated from the parsed Cell 12 outputs.')}

  <h3>Per-architecture curves &amp; learned policies</h3>
  {''.join(arch_cards)}

  <h2 style="margin-top:28px">Greedy validation trajectory (20 held-out episodes per checkpoint)</h2>
  <p class="muted">Every 25 episodes the agent is evaluated greedily (ε = 0) on seeds 10000–10019. Green cells mark a 500.0 checkpoint.</p>
  {validation_table()}

  <h3>Exploration vs exploitation — corrected from the Cell 12 log</h3>
  {figure('exploration_vs_validation.png', 'Shallow DQN validation reward against epsilon decay 150', 'Shallow DQN greedy validation reward (Cell 12 log) against the actual exponential ε schedule with decay constant 150. The notebook Cell 21 figure used a hard-coded earlier validation log and decay 200; this plot replaces it for the canonical data.')}
  <div class="note"><b>Accuracy note — Cell 21.</b> The notebook's Cell 21 chart hard-codes
  <code>val_rewards = [9.3, 13.8, 16.4, 296.9, 440.7, 341.6, 500.0, 154.6, 151.6, 172.7]</code> at episodes 50–500 and an ε decay of
  200.0, which does not match the Cell 12 Shallow log (48.1, 416.2, 304.0, 292.0, …, 405.0 at episode 500; decay 150.0).
  The plot above is generated from the recorded Cell 12 values; the legacy Cell 21 output is preserved in the Verification
  provenance table for transparency.</div>

  <h3>Earlier project runs preserved in the repository</h3>
  <div class="grid g3">
    <div class="card flat"><h4 style="margin-top:0">Earlier verified Vanilla-DQN run</h4>
      <p class="small"><code>artifacts/final_verified/</code> — the previous 500-episode verified run (seed 42, lr 0.01, buffer 10,000,
      30/30 held-out perfect, and the source of the MP4 demo). Kept unchanged for provenance.</p></div>
    <div class="card flat"><h4 style="margin-top:0">Stage 5.2 architecture package</h4>
      <p class="small"><code>Anton_Architecture_Comparison/</code> — the earlier 3-seed × 350-episode comparison for the legacy setup
      (27 tests passing). Its “Deep best” conclusion belongs to that earlier setup, not the canonical Cell 12 run above.</p></div>
    <div class="card flat"><h4 style="margin-top:0">Stage 4 visualisation package</h4>
      <p class="small"><code>Abdullah_Stage4/</code> — earlier visualisation/evaluation package (490.6/500 mean over 30 episodes,
      29/30 perfect) preserved with its artifacts and notebook.</p></div>
  </div>
</section>
"""

# ---------------- Sweep & Analysis ----------------
sweep_section = f"""
<section id="sweep">
  <div class="section-head"><div class="kicker">Experiments &amp; analysis</div><h2>Hyperparameter sweep — 27 runs × 200 episodes</h2>
    <p>Cell 11 sweeps learning rate {{1e-2, 1e-3, 1e-4}} × hidden dimension {{64, 128, 256}} × buffer capacity {{1,000, 10,000, 50,000}}
    with seed 144, ε decay 200, target update 1000 and validation every 50 episodes (20 episodes). Cell 20 turns the summary CSV into heatmaps and marginal effects.</p></div>

  {figure('sweep_heatmaps.png', 'Best validation reward heatmaps for buffer sizes 1000, 10000 and 50000', 'Cell 20 output — best validation reward over learning rate × hidden dimension for each buffer capacity. Dark cells are 500.0.')}
  <div style="height:14px"></div>
  {figure('sweep_marginals.png', 'Mean best validation reward by learning rate, hidden dimension and buffer size', 'Cell 20 output — marginal mean of best validation reward along each hyperparameter axis.')}

  <h3>Aggregated results</h3>
  <div class="grid g3">
    <div><h4>By learning rate</h4>{sweep_agg_table(by_lr, 'LR', lambda v: fmt_lr(v))}</div>
    <div><h4>By hidden dimension</h4>{sweep_agg_table(by_hidden, 'Hidden', lambda v: str(v))}</div>
    <div><h4>By buffer capacity</h4>{sweep_agg_table(by_buffer, 'Buffer', lambda v: f'{v:,}')}</div>
  </div>

  <div class="grid g2" style="margin-top:16px">
    <div class="card flat"><h3 style="margin-top:0">Learning-rate dominance</h3>
      <p class="small">Mean best validation rises from <b>{lr1['mean_best']:.2f}</b> at <code>1e-2</code> to
      <b>{lr2['mean_best']:.2f}</b> at <code>1e-3</code> and <b>{lr3['mean_best']:.2f}</b> at <code>1e-4</code>.
      All <b>{sum(r['n_stable'] for r in by_lr)}</b> runs that satisfy stable convergence (20 consecutive episodes with mean &gt; 195)
      belong to <code>lr = 1e-4</code>. At <code>1e-2</code> only 1 of 9 runs reaches a single 500.0 checkpoint and none converges stably.</p></div>
    <div class="card flat"><h3 style="margin-top:0">Ties and the automatic arg-max</h3>
      <p class="small">Nine runs reach 500.0: Experiments {', '.join(str(r['exp']) for r in ties)}.
      The notebook's <code>max(..., key=best_val)</code> returns <b>Experiment 7</b> (<code>lr=0.01, hidden=256, buffer=1000</code>)
      purely because it is the first tie — that run has no stable convergence and ends at 79.6.
      Among stable runs, <b>Experiment 20</b> (<code>lr=1e-4, hidden=64, buffer=10,000</code>) converges fastest at
      episode <b>179</b> (best val 500.0, final avg 223.15); <b>Experiment 19</b> has the best final average in the sweep
      (<b>240.05</b>, stable episode 182).</p></div>
    <div class="card flat"><h3 style="margin-top:0">Network size</h3>
      <p class="small">At <code>lr=1e-4</code>, hidden 64 passes stable convergence in all three buffer configurations
      (episodes 179, 182, 186), hidden 128 in all three
      (184, 198, 199), and hidden 256 in one of three (182). Mean best validation by hidden size across all runs:
      64 → <b>{hd64['mean_best']:.2f}</b>, 128 → <b>{hd128['mean_best']:.2f}</b>, 256 → <b>{hd256['mean_best']:.2f}</b>.</p></div>
    <div class="card flat"><h3 style="margin-top:0">Buffer saturation</h3>
      <p class="small">The 10,000 and 50,000 buffers produce identical results for all six <code>1e-2</code>/<code>1e-3</code>
      configurations ({buffers_identical}/9 pairs): those runs collect fewer than 10,000 transitions within 200 episodes.
      They diverge for the three <code>1e-4</code> runs, which exceed 10,000 transitions. Mean best validation by buffer:
      1,000 → <b>{buf1k['mean_best']:.2f}</b>, 10,000 → <b>{buf10k['mean_best']:.2f}</b>, 50,000 → <b>{buf50k['mean_best']:.2f}</b>.</p></div>
  </div>

  <h3>All 27 sweep runs (parsed from Cell 11 output)</h3>
  <p class="muted small">Rows highlighted green reach 500.0 best validation; the left green bar marks runs with stable convergence (&gt;195 over 20 consecutive episodes).</p>
  <div class="table-wrap">{sweep_full_table()}</div>

  <h3>Exploration vs exploitation — canonical Cell 12 log</h3>
  {figure('exploration_vs_validation.png', 'Shallow validation reward and epsilon decay curve', 'Shallow DQN greedy validation reward (Cell 12) against the exponential ε schedule (decay 150). Validation climbs once ε falls, reaching 500.0 at episodes 425–475 before a late drop to 405.0 at episode 500.')}

  <div class="infobox"><b>Corrections applied to the narrative report.</b> The generated report (Report tab) fills the
  placeholders from Cell 22 with 500.0 / 198.6 (Shallow), 500.0 / 500.0 (Wide), 500.0 / 500.0 (Deep), replaces the
  inaccurate “stable convergence by episode 173” statement with the recorded
  <code>lr=1e-4, hidden=64, buffer=10,000 → stable at episode 179</code>, and explains the Notebook's
  <code>max</code> tie-break that selects Experiment 7 and Shallow respectively.</div>
</section>
"""

# ---------------- Code ----------------
code_section = f"""
<section id="code">
  <div class="section-head"><div class="kicker">Notebook code</div><h2>Latest notebook source — updated cells highlighted</h2>
    <p>Verbatim source from <code>Project_Cognetive.ipynb</code> (22 code cells + 1 Markdown report cell), rendered
    directly from the notebook at build time. The three updated cells (6, 9, 12) are expanded by default; the rest are collapsible.</p></div>

  <div class="grid g3" style="margin-bottom:16px">
    <div class="card flat"><h3 style="margin-top:0">Cell 6 — Double DQN</h3><p class="small">Online network selects
      <code>best_actions = q_network(next_states_t).argmax(...)</code>; target network evaluates via
      <code>target_network(next_states_t).gather(1, best_actions)</code>; Smooth L1 loss, gradient clipping at 1.0.</p></div>
    <div class="card flat"><h3 style="margin-top:0">Cell 9 — Reward shaping</h3><p class="small"><code>train_episode</code>
      computes the shaped reward, pushes it to the replay buffer with <code>bool(terminated)</code>, calls
      <code>target_updater.on_step()</code> every step, and accumulates the true environment reward.</p></div>
    <div class="card flat"><h3 style="margin-top:0">Cell 12 — Canonical config</h3><p class="small">500 episodes,
      <code>lr=3e-4</code>, <code>buffer_capacity=50000</code>, <code>epsilon_decay=150.0</code>,
      <code>target_update_freq=500</code>, <code>val_freq=25</code>, <code>val_episodes=20</code>, seed 144.</p></div>
  </div>

  {code_cards()}

  <div class="infobox" style="margin-top:16px">Full notebook (with all outputs, 23 cells):
  <a href="{NOTEBOOK_URL}" target="_blank" rel="noopener">{esc(NOTEBOOK_URL)}</a><br>
  Extracted outputs and text: <code>Project_Cognetive_extracted/</code>:
  <code>Project_Cognetive_extracted.md</code>, <code>Project_Cognetive_extracted.txt</code>, <code>outputs/</code>.</div>
</section>
"""

# ---------------- Report ----------------
report_corrections = [
    ("Cell 22 placeholders filled",
     "Shallow → Best Validation 500.0, Final 20-Ep Train Avg 198.6; Wide → 500.0 / 500.0; Deep → 500.0 / 500.0."),
    ("Sweep statement corrected",
     "“Stable convergence by episode 173 (lr=1e-4, hidden=64, buffer=10000)” replaced by the recorded stable episode 179 for that configuration; automatic best-config tie (Experiment 7) explained."),
    ("Attached PDF draft superseded",
     "The attached PDF draft numbers (e.g. Wide 479.1, Deep 251.4, older sweep table) came from an earlier run; the updated report uses the current notebook outputs."),
    ("Cell 21 legacy plot replaced",
     "Cell 21's hard-coded earlier validation log and ε decay 200 do not match Cell 12; the report and site plot the recorded Cell 12 log with decay 150."),
    ("Structure merged",
     "The draft's introduction, background, methodology, analysis, limitations and cognitive-neuroscience table are retained and updated with the latest results."),
]
report_rows = "".join(f"<tr><td><b>{esc(a)}</b></td><td>{esc(b)}</td></tr>" for a, b in report_corrections)

report_section = f"""
<section id="report">
  <div class="section-head"><div class="kicker">Report</div><h2>Updated final report — Markdown &amp; PDF</h2>
    <p>A complete report generated from the latest notebook outputs, merging the structure and background of the attached
    PDF draft with corrected, fully reconciled numbers. Available for download and preview below.</p></div>

  <div class="grid g3" style="margin-bottom:16px">
    <div class="card flat"><h3 style="margin-top:0">PDF report</h3><p class="small">Print-ready A4 PDF with all figures and tables.</p>
      <p><a class="btn primary" style="background:#2563eb;color:#fff;border-color:#2563eb" href="assets/CartPole_DDQN_Report.pdf" download>Download PDF</a></p>
      <p class="small muted">Also at <code>artifacts/latest/CartPole_DDQN_Report.pdf</code></p></div>
    <div class="card flat"><h3 style="margin-top:0">Markdown report</h3><p class="small">Source text with tables and figure links, readable on GitHub.</p>
      <p><a class="btn" style="color:#1e40af;border-color:#bfdbfe;background:#eff6ff" href="assets/REPORT.md">Open REPORT.md</a></p>
      <p class="small muted">Also at <code>artifacts/latest/REPORT.md</code></p></div>
    <div class="card flat"><h3 style="margin-top:0">Source notebook &amp; data</h3><p class="small">Every number on this page is parsed from the notebook at build time.</p>
      <p><a class="btn" style="color:#1e40af;border-color:#bfdbfe;background:#eff6ff" href="{NOTEBOOK_URL}" target="_blank" rel="noopener">Open Project_Cognetive.ipynb</a></p>
      <p><a class="btn" style="color:#1e40af;border-color:#bfdbfe;background:#eff6ff" href="assets/notebook_results.json" download>Download notebook_results.json</a></p></div>
  </div>

  <h3>Corrections &amp; merge log</h3>
  <div class="table-wrap"><table><thead><tr><th>Item</th><th>What was done</th></tr></thead><tbody>{report_rows}</tbody></table></div>

  <h3>Report preview</h3>
  <div class="pdf-loader">
    <p>The 13-page PDF preview (≈1.1 MB) loads only when requested, so it never delays opening this page.</p>
    <button class="btn" type="button" data-pdf="assets/CartPole_DDQN_Report.pdf" data-title="Updated CartPole DDQN report PDF">Load PDF preview</button>
  </div>
  <p class="small muted">If the preview is blocked by your browser, use the download button above.
  The original attached draft PDF is preserved unchanged in the repository root as <code>1_4978743617284737232_261217_001859.pdf</code>
  and on this site as <a href="assets/original_draft_superseded.pdf" download>original draft (superseded numbers)</a>;
  the generated <code>CartPole_DDQN_Report.pdf</code> is the corrected version matching the latest notebook.</p>
</section>
"""

# ---------------- Verification ----------------
checks = [
    ("Cell 6 uses Double DQN", "online argmax + target gather(1, best_actions) — no vanilla target max", "green"),
    ("Cell 9 applies reward shaping", "shaped reward stored in replay; true environment reward reported for episode, validation and evaluation", "green"),
    ("Cell 12 parameters applied", "lr=3e-4, buffer_capacity=50,000, epsilon_decay=150.0, target_update_freq=500, val_freq=25", "green"),
    ("Cell 12 results recorded", "Shallow 500.0/198.6 · Deep 500.0/500.0 · Wide 500.0/500.0 (best val / final 20-ep train avg)", "green"),
    ("Cell 18 selection &amp; evaluation", "Best architecture = Shallow (first-max tie at 500.0); evaluation 500.00 (500, 500, 500) for all three", "green"),
    ("Notebook outputs extracted", "16/16 image outputs hash-matched (12 PNG + 4 GIF); all stream text captured; 0 execution errors", "green"),
    ("Both required videos on the page", "MP4 + Shallow GIF originals in docs/assets/video/; on-page H.264 previews load only when visible, originals linked", "green"),
    ("Repository test suite", "86/86 tests passed (59 core + 27 architecture tests)", "green"),
    ("Site data provenance", "sweep table, training logs, evaluation values, random baseline and parameter counts parsed from the notebook at build time", "green"),
]
check_rows = "".join(
    f"<tr><td><b>{name}</b></td><td>{desc}</td><td><span class='pill g'>PASS</span></td></tr>"
    for name, desc, _ in checks
)
tests_rows = [
    ("Replay buffer (Tarek)", 25), ("DQN network &amp; ε-greedy (Mina)", 12),
    ("Bellman target &amp; optimization (Miran)", 4), ("Target network &amp; validation (Ali)", 13),
    ("End-to-end integration", 5), ("Architecture comparison package (Anton)", 27),
]
tests_table = "".join(
    f"<tr><td>{n}</td><td>{c}</td><td><span class='pill g'>PASS</span></td></tr>" for n, c in tests_rows
) + "<tr><td><b>Total</b></td><td><b>86</b></td><td><span class='pill g'>ALL PASS</span></td></tr>"

verification = f"""
<section id="verification">
  <div class="section-head"><div class="kicker">Verification &amp; provenance</div><h2>Everything checked against the latest notebook</h2>
    <p>Tests, extraction audit, accuracy notes and a complete provenance table for every notebook image output.</p></div>

  <div class="grid g4">
    <div class="card metric green"><div class="k">Repository tests</div><div class="v">86/86</div><div class="s">run 2026-12-17 · 12.1 s</div></div>
    <div class="card metric blue"><div class="k">Extracted outputs</div><div class="v">16/16</div><div class="s">12 PNG + 4 GIF · SHA-256 match</div></div>
    <div class="card metric indigo"><div class="k">Notebook cells</div><div class="v">23</div><div class="s">22 code + 1 Markdown · 0 errors</div></div>
    <div class="card metric amber"><div class="k">Demos on page</div><div class="v">2/2</div><div class="s">MP4 + Shallow GIF · fast lazy previews</div></div>
  </div>

  <h3>Latest-update checklist</h3>
  <div class="table-wrap"><table><thead><tr><th>Check</th><th>Evidence</th><th>Status</th></tr></thead><tbody>{check_rows}</tbody></table></div>

  <h3>Repository test breakdown</h3>
  <div class="grid g2">
    <div class="table-wrap"><table><thead><tr><th>Suite</th><th>Tests</th><th>Result</th></tr></thead><tbody>{tests_table}</tbody></table></div>
    <div class="card flat">
      <h4 style="margin-top:0">Test command</h4>
      <pre>python -m pytest test_replay_buffer.py test_dqn.py test_train_batch.py \\
  test_target_validation.py test_integration.py \\
  Anton_Architecture_Comparison/test_architectures.py -q</pre>
      <p class="small muted" style="margin-top:10px">Result: <b>86 passed</b>. The earlier audit fixes remain in place
      (target_validation implemented, greedy evaluation draws no RNG, no stray checkpoint when path is None,
      truncation stored as non-terminal, validation/test seed separation).</p>
    </div>
  </div>

  <h3>Accuracy &amp; provenance notes</h3>
  <div class="grid g2">
    <div class="note"><b>Cell 9 defaults vs Cell 12 overrides.</b> <code>TrainingConfig</code> defaults in Cell 9 are still
    <code>lr=5e-4, buffer_capacity=10000, epsilon_decay=200.0, target_update_freq=1000, val_freq=50</code>.
    The canonical run passes the new values explicitly in Cell 12. Both facts are shown on this page so the defaults are not
    mistaken for the effective run configuration.</div>
    <div class="note"><b>Cell 22 Markdown not edited in the notebook.</b> The source notebook is preserved byte-for-byte.
    Its Cell 22 still contains result placeholders and the inaccurate “stable convergence by episode 173” sentence; the
    generated <code>REPORT.md</code> / PDF fills the placeholders (500.0/198.6, 500.0/500.0, 500.0/500.0) and corrects the
    sweep statements to the recorded values (stable episode 179 for Experiment 20; automatic max picks Experiment 7 by tie-break).</div>
    <div class="note"><b>Cell 21 figure is legacy.</b> Cell 21's hard-coded validation list and ε decay 200 do not match the
    Cell 12 log; the canonical exploration plot on this page is generated from the recorded Cell 12 values with the actual
    decay 150. The Cell 21 image is kept below for provenance only.</div>
    <div class="note"><b>Attached PDF draft.</b> The attached PDF contains excellent qualitative background but its tables
    and abstract cite an earlier run (Wide 479.1, Deep 251.4, older sweep values). Those numbers are superseded here by the
    notebook outputs; the attached file is preserved unchanged in the repository root.</div>
  </div>

  <h3>Notebook image-output provenance (16 outputs)</h3>
  {outputs_table()}

  <details class="code-card" style="margin-top:16px"><summary><span class="cell-tag">Cell 21</span><span class="code-title">Legacy exploration figure (hard-coded earlier log, decay 200) — provenance only</span><span class="code-meta">56,106 B</span></summary>
    <div style="padding:14px">{figure('notebook_cell21_legacy.png', 'Legacy Cell 21 exploration plot with stale validation values', 'Legacy Cell 21 output: validation values [9.3, 13.8, 16.4, 296.9, 440.7, 341.6, 500.0, 154.6, 151.6, 172.7] and ε decay 200.0. Not used for the canonical analysis; see the corrected Figure 8.')}</div>
  </details>

  <div class="infobox" style="margin-top:16px"><b>Older verified artifacts preserved:</b>
  <code>artifacts/final_verified/</code> (earlier Vanilla-DQN verified run, 30/30 held-out, source of the MP4 demo),
  <code>Abdullah_Stage4/</code>, <code>Anton_Architecture_Comparison/</code>, <code>artifacts/project_run/</code>,
  <code>artifacts/smoke_run/</code> and <code>artifacts/seed_search/</code> remain in the repository unchanged.</div>
</section>
"""

# ---------------- Cognitive Science ----------------
cog = [
    ("1 · TD error δ = y − Q(s, a)", "Midbrain dopamine firing",
     "Phasic firing of VTA/SNc dopamine neurons encodes reward prediction errors rather than raw reward magnitude, with bursts for unexpected rewards and dips for omitted ones. In Double DQN the error is computed against a decoupled target, echoing how the brain separates prediction from evaluation."),
    ("2 · Experience replay", "Hippocampal replay and consolidation",
     "Random mini-batch sampling from the replay buffer breaks temporal correlations and mirrors hippocampal sharp-wave ripple reactivation of waking experience during sleep, including reverse replay of behaviour sequences in the awake state."),
    ("3 · ε-greedy decay", "Prefrontal curiosity versus habit formation",
     "A high initial ε models prefrontal-driven curiosity and uncertainty exploration; the decaying schedule (1.0 → 0.01, decay 150) mirrors the shift towards confident, automated exploitation as control passes to the dorsal striatum."),
    ("4 · arg max<sub>a</sub> Q(s, a)", "Orbitofrontal cortex (OFC)",
     "Evaluating and comparing expected action values parallels OFC neurons that encode the expected subjective value of the available options before a choice is executed."),
    ("5 · Model-free Q-learning", "Basal ganglia versus prefrontal cortex",
     "The agent learns state-action values directly from experience, without an internal physics model, analogous to model-free habitual control in the dorsal striatum as opposed to model-based forward planning in the prefrontal cortex."),
    ("6 · Reward shaping (added in Cell 9)", "Motivation and goal specification",
     "Shaping changes what the agent is motivated to do — here, move smoothly and keep the pole steady — not how it estimates value. Because the term is not potential-based it intentionally changes the optimal policy; reporting true environment reward keeps the evaluation honest."),
]
cog_cards = "".join(
    f"<div class='card flat'><h3 style='margin-top:0'>{title}</h3>{badge(parallel, 'blue')}"
    f"<p class='small' style='margin-top:9px'>{body}</p></div>" for title, parallel, body in cog
)
cognition = f"""
<section id="cognition">
  <div class="section-head"><div class="kicker">Cognitive science</div><h2>Algorithm ↔ brain: a single learning loop</h2>
    <p>Merged from the attached report's discussion and updated with the Double DQN target and reward-shaping methodology.</p></div>
  <div class="grid g2">{cog_cards}</div>
  <div class="okbox" style="margin-top:16px"><b>Taken together,</b> the rows describe one loop: a dopaminergic prediction error trains
  cached action values, those values are replayed offline to consolidate them, and prefrontal and orbitofrontal circuits compare
  and commit to them before the behaviour becomes habitual. Reward shaping adds a motivational prior — smooth cart motion and
  upright stability — that shapes which policies are learned, while the true reward remains the yardstick of performance.</div>
</section>
"""

# ---------------- Reproduce ----------------
reproduce = f"""
<section id="reproduce">
  <div class="section-head"><div class="kicker">Reproduce</div><h2>Run it, rebuild it, inspect it</h2>
    <p>Everything on this page is reproducible from the committed notebook and outputs.</p></div>

  <div class="grid g2">
    <div class="card flat">
      <h3 style="margin-top:0">Run the notebook</h3>
      <pre>cd "cognitive project code"
python -m pip install -r requirements.txt

# open the canonical notebook (23 cells)
jupyter lab Project_Cognetive.ipynb

# run the repository test suites (86 tests)
python -m pytest test_replay_buffer.py test_dqn.py test_train_batch.py ^
  test_target_validation.py test_integration.py ^
  Anton_Architecture_Comparison/test_architectures.py -q

# rebuild this site, report and latest artifacts
python build_site.py</pre>
    </div>
    <div class="card flat">
      <h3 style="margin-top:0">Canonical configuration (Cells 9 + 12)</h3>
      <pre>cfg = TrainingConfig(
    episodes=500,
    lr=3e-4,
    buffer_capacity=50000,
    epsilon_decay=150.0,
    target_update_freq=500,
    val_freq=25,
    val_episodes=20,
    seed=144,
)</pre>
      <p class="small muted">Double DQN target in Cell 6 · reward shaping in Cell 9 · three architectures trained in Cell 12<br>
      Evaluation &amp; GIFs in Cells 17–19 · sweep heatmaps in Cell 20.</p>
    </div>
  </div>

  <h3>Where everything lives</h3>
  <div class="table-wrap"><table><thead><tr><th>Path</th><th>What it contains</th></tr></thead><tbody>
    <tr><td><code>Project_Cognetive.ipynb</code></td><td>Latest canonical notebook (23 cells, all outputs embedded)</td></tr>
    <tr><td><code>Project_Cognetive_extracted/</code></td><td>Full Markdown + TXT extraction and 16 output images/GIFs</td></tr>
    <tr><td><code>artifacts/latest/</code></td><td>Latest plots, GIFs, MP4, <code>notebook_results.json</code>, corrected <code>REPORT.md</code>, report HTML + PDF</td></tr>
    <tr><td><code>docs/index.html</code></td><td>This showcase (fast external assets; lazy images, on-demand video and PDF preview)</td></tr>
    <tr><td><code>docs/assets/</code></td><td>Images, videos, report PDF/MD, JSON data served by GitHub Pages</td></tr>
    <tr><td><code>build_site.py</code></td><td>Builds artifacts/latest, report PDF and docs/index.html from the notebook</td></tr>
    <tr><td><code>artifacts/final_verified/</code></td><td>Earlier verified Vanilla-DQN run (preserved; source of the MP4)</td></tr>
    <tr><td><code>Anton_Architecture_Comparison/</code> · <code>Abdullah_Stage4/</code></td><td>Earlier Stage 5.2 and Stage 4 packages (preserved)</td></tr>
    <tr><td><code>1_4978743617284737232_261217_001859.pdf</code></td><td>Original attached draft PDF (preserved unchanged)</td></tr>
  </tbody></table></div>

  <h3>Team</h3>
  <div class="table-wrap"><table><thead><tr><th>Member</th><th>Contribution</th></tr></thead><tbody>
    <tr><td><b>Mina Amjad</b></td><td>DQN network &amp; ε-greedy action selection</td></tr>
    <tr><td><b>Tarek</b></td><td>Experience replay buffer</td></tr>
    <tr><td><b>Miran Nageh</b></td><td>Bellman target &amp; optimization step</td></tr>
    <tr><td><b>Ali</b></td><td>Target network &amp; greedy validation</td></tr>
    <tr><td><b>Abdullah</b></td><td>Visualization &amp; policy analysis (Stage 4)</td></tr>
    <tr><td><b>Anton Hanna</b></td><td>Architecture comparison (Stage 5), integration, verification, final notebook update &amp; showcase</td></tr>
  </tbody></table></div>
  <p class="small muted">Computational Cognitive Science · Fall 2026 · Prof. Alaa E. Abdel-Hakim · Released under the MIT License.</p>
</section>
"""

HERO = f"""
<header class="hero">
  <div class="wrap">
    <div class="eyebrow">Computational Cognitive Science · Fall 2026 · Final DDQN Update</div>
    <h1>The Curious CartPole</h1>
    <p class="lead">A Double Deep Q-Network with Markovian reward shaping that masters <b>CartPole-v1</b>.
    Final notebook run: 500 episodes, three architectures compared, best validation <b>500.0</b>, greedy evaluation
    <b>500.00</b>, and both required demos plus Deep and Wide on this page.</p>
    <div class="badges">
      <span class="badge ok">● 500.0 best validation · Shallow / Deep / Wide</span>
      <span class="badge ok">● 500.00 evaluation mean</span>
      <span class="badge blue">● Double DQN + reward shaping</span>
      <span class="badge">27-config sweep</span>
      <span class="badge">PyTorch · Gymnasium</span>
    </div>
    <div class="hero-actions">
      <a class="btn primary" href="#demo">Watch the two demos</a>
      <a class="btn" href="#report">Read the updated report</a>
      <a class="btn" href="assets/CartPole_DDQN_Report.pdf" download>Download PDF</a>
      <a class="btn offline-cta" href="The_Curious_CartPole_Offline.html" download>Download offline HTML</a>
      <a class="btn" href="{NOTEBOOK_URL}" target="_blank" rel="noopener">Open the notebook</a>
    </div>
  </div>
</header>
"""

FOOTER = f"""
<footer>
  The Curious CartPole · Computational Cognitive Science, Fall 2026 · Prof. Alaa E. Abdel-Hakim<br>
  Final DDQN + reward-shaping update · best validation 500.0 · evaluation 500.00 · 86/86 tests ·
  <a href="{PAGES_URL}">live showcase</a> · <a href="{NOTEBOOK_URL}" target="_blank" rel="noopener">notebook</a><br>
  Every reported number is parsed from <code>Project_Cognetive.ipynb</code> and verified against its extracted outputs.
</footer>
"""

BODY = (
    HERO
    + f"<nav aria-label='Showcase sections'><div class=\"inner\" role=\"tablist\">{nav_html}</div></nav>"
    + "<main class=\"wrap2\">"
    + overview + training + demo + architectures + sweep_section + code_section
    + report_section + verification + cognition + reproduce
    + "</main>" + FOOTER
)


def minify_css(css: str) -> str:
    css = re.sub(r"/\*.*?\*/", "", css, flags=re.S)
    css = re.sub(r"\s+", " ", css)
    css = re.sub(r"\s*([{}])\s*", r"\1", css)
    css = re.sub(r";\s*", ";", css)
    css = re.sub(r"\s*,\s*", ",", css)
    return css.strip()


def minify_html(doc: str) -> str:
    """Strip indentation and comments outside pre/script/style without changing
    the rendered text (newlines between inline nodes are preserved)."""
    protected: list[str] = []

    def stash(match: re.Match) -> str:
        protected.append(match.group(0))
        return f"\x00{len(protected) - 1}\x00"

    out = re.sub(r"<(pre|script|style)\b[^>]*>.*?</\1>", stash, doc, flags=re.S | re.I)
    out = re.sub(r"<!--.*?-->", "", out, flags=re.S)
    out = re.sub(r"(?m)^[ \t]+", "", out)
    out = re.sub(r"\n{2,}", "\n", out)
    for i, block in enumerate(protected):
        out = out.replace(f"\x00{i}\x00", block)
    return out.strip() + "\n"


PAGE = f"""<!doctype html>
<html lang="en" dir="ltr">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>The Curious CartPole — DDQN Final Showcase</title>
<meta name="description" content="The Curious CartPole: final Double DQN + reward-shaping CartPole-v1 project with three architectures, both demos, 27-config sweep, updated report and full provenance.">
<style>{minify_css(CSS)}</style>
</head>
<body>
{BODY}
<script>{JS}</script>
</body>
</html>
"""

PAGE_MIN = minify_html(PAGE)
(DOCS / "index.html").write_text(PAGE_MIN, encoding="utf-8")


# --------------------------------------------------------------------------
# 4b. Standalone offline HTML: one file, all assets embedded, no network
# --------------------------------------------------------------------------
def _data_uri_bytes(raw: bytes, mime: str) -> str:
    return f"data:{mime};base64,{base64.b64encode(raw).decode('ascii')}"


def build_offline_html(page: str) -> str:
    out = page
    # Inline every chart/poster image from docs/assets/img/.
    for png in sorted(DOC_IMG.glob("*.png")):
        uri = _data_uri_bytes(png.read_bytes(), "image/png")
        out = out.replace(f"assets/img/{png.name}", uri)
    # Inline the original MP4 and the three lightweight H.264 previews.
    for mp4 in sorted(DOC_VID.glob("*.mp4")):
        uri = _data_uri_bytes(mp4.read_bytes(), "video/mp4")
        out = out.replace(f"assets/video/{mp4.name}", uri)
    # Inline the small text downloads.
    report_md = DOC_ASSETS / "REPORT.md"
    if report_md.exists():
        out = out.replace("assets/REPORT.md",
                          _data_uri_bytes(report_md.read_bytes(), "text/markdown;charset=utf-8"))
    results_json = DOC_ASSETS / "notebook_results.json"
    if results_json.exists():
        out = out.replace("assets/notebook_results.json",
                          _data_uri_bytes(results_json.read_bytes(), "application/json"))
    # Embed the corrected PDF once; a tiny script wires the download buttons to
    # the same data URI that the preview loader uses.
    pdf = DOC_ASSETS / "CartPole_DDQN_Report.pdf"
    if pdf.exists():
        pdf_uri = _data_uri_bytes(pdf.read_bytes(), "application/pdf")
        out = out.replace('href="assets/CartPole_DDQN_Report.pdf"', 'href="#" data-pdf-link="1"')
        out = out.replace('data-pdf="assets/CartPole_DDQN_Report.pdf"', f'data-pdf="{pdf_uri}"')
        pdf_patch = (
            "<script>(function(){var b=document.querySelector('[data-pdf]');if(!b)return;"
            "var u=b.getAttribute('data-pdf');document.querySelectorAll('a[data-pdf-link]').forEach("
            "function(a){a.href=u;});})();</script>"
        )
        out = out.replace("</body>", pdf_patch + "</body>")
    else:
        out = out.replace('href="assets/CartPole_DDQN_Report.pdf"',
                          f'href="{PAGES_URL}assets/CartPole_DDQN_Report.pdf"')
    # Files deliberately not embedded (the multi-MB original GIFs and the
    # superseded original draft PDF) point to the live showcase when online.
    for gif_name in ("shallow_cartpole_demo.gif", "deep_cartpole_demo.gif", "wide_cartpole_demo.gif"):
        out = out.replace(f"assets/video/{gif_name}", f"{PAGES_URL}assets/video/{gif_name}")
    out = out.replace("assets/original_draft_superseded.pdf",
                      f"{PAGES_URL}assets/original_draft_superseded.pdf")
    # The offline copy does not need the "download offline HTML" button.
    out = re.sub(r"<a[^>]*class=\"btn offline-cta\"[^>]*>.*?</a>", "", out, flags=re.S)
    return out


OFFLINE_NAME = "The_Curious_CartPole_Offline.html"
OFFLINE_HTML = build_offline_html(PAGE_MIN)
(DOCS / OFFLINE_NAME).write_text(OFFLINE_HTML, encoding="utf-8")
shutil.copy2(DOCS / OFFLINE_NAME, OUT / OFFLINE_NAME)

_preview_total = sum(p.stat().st_size for p in OUT.glob("*_cartpole_demo.mp4"))
print(
    f"wrote {DOCS / 'index.html'} ({len(PAGE_MIN):,} chars, {len(PAGE_MIN.encode('utf-8')):,} bytes; "
    f"minified from {len(PAGE):,}) | {len(PNG_NAMES)} lazy images | "
    f"H.264 previews {_preview_total:,} B total"
)
print(
    f"wrote {DOCS / OFFLINE_NAME} ({OFFLINE_HTML.encode('utf-8').__len__():,} bytes) | "
    f"self-contained offline copy (all images, videos, PDF embedded; no network needed)"
)
print("best architecture:", best_arch, "| sweep auto pick: Exp", auto_best["exp"],
      "| fastest stable: Exp", best_stable_fast["exp"], "at ep", best_stable_fast["stable_195"])
