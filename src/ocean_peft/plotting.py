"""Publication-grade academic Matplotlib figures for PEFT / LoRA ablation results."""

from __future__ import annotations

from pathlib import Path
from typing import Dict

import matplotlib.pyplot as plt
import numpy as np

PALETTE = {
    "Zero-Shot": "#64748B",
    "3-Shot": "#3B82A6",
    "LoRA (r=4)": "#2A9D8F",
    "LoRA (r=8)": "#1B365D",
    "LoRA (r=16)": "#C84B31",
}


def _configure_style() -> None:
    plt.rcParams.update(
        {
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "axes.edgecolor": "#CBD5E1",
            "axes.linewidth": 0.9,
            "axes.grid": True,
            "grid.color": "#E2E8F0",
            "grid.linestyle": "--",
            "grid.linewidth": 0.7,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "font.family": "sans-serif",
            "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
            "font.size": 10,
            "axes.titlesize": 11.5,
            "axes.titleweight": "bold",
            "axes.labelsize": 10.5,
            "legend.frameon": True,
            "legend.framealpha": 0.92,
            "legend.edgecolor": "#E2E8F0",
        }
    )


def plot_ablation_overview(payload: Dict[str, object], out_path: str | Path) -> Path:
    """Grouped bar chart comparing Zero-Shot, 3-Shot, and LoRA r=4,8,16."""
    _configure_style()
    conditions = list(payload["conditions"].keys())
    metric_specs = [
        ("json_valid_rate", "JSON Schema Valid"),
        ("category_acc", "Hobday Category Acc"),
        ("risk_acc", "Risk Tier Acc"),
        ("summary_factuality", "Summary Factuality"),
        ("all_class_exact", "All-Class Exact"),
    ]

    x = np.arange(len(metric_specs))
    width = 0.15
    offsets = (np.arange(len(conditions)) - (len(conditions) - 1) / 2.0) * width

    fig, ax = plt.subplots(figsize=(11.5, 5.4))
    for i, cond in enumerate(conditions):
        vals = [100.0 * payload["conditions"][cond]["metrics"][k] for k, _ in metric_specs]
        bars = ax.bar(
            x + offsets[i],
            vals,
            width=width * 0.92,
            label=cond,
            color=PALETTE.get(cond, "#1B365D"),
            zorder=3,
        )
        for bar, val in zip(bars, vals):
            ax.text(
                bar.get_x() + bar.get_width() / 2.0,
                val + 1.2,
                f"{val:.0f}",
                ha="center",
                va="bottom",
                fontsize=7.5,
                color="#334155",
            )

    n_test = payload["conditions"][conditions[0]]["metrics"]["n_samples"]
    ax.set_xticks(x)
    ax.set_xticklabels([label for _, label in metric_specs])
    ax.set_ylabel("Score (%)")
    ax.set_ylim(0, 112)
    ax.set_title(
        f"Qwen2.5-0.5B-Instruct Ablation on South China Sea MHW Diagnostics (Test n={n_test})",
        pad=14,
    )
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.11), ncol=5, fontsize=9.5)
    fig.tight_layout()

    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out


def plot_training_curves(payload: Dict[str, object], out_path: str | Path) -> Path:
    """Plot train/val cross-entropy loss across epochs for LoRA r=4, 8, 16."""
    _configure_style()
    lora_conds = [c for c in payload["conditions"] if c.startswith("LoRA")]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.0, 4.4), sharey=True)

    for cond in lora_conds:
        info = payload["conditions"][cond]
        epochs = np.arange(1, len(info["train_loss_curve"]) + 1)
        color = PALETTE.get(cond, "#1B365D")
        lbl = f"{cond} ({info['trainable_params']:,} params, {info['trainable_pct']:.2f}%)"
        ax1.plot(epochs, info["train_loss_curve"], marker="o", linewidth=2.0, color=color, label=lbl)
        ax2.plot(epochs, info["val_loss_curve"], marker="s", linewidth=2.0, color=color, label=lbl)

    ax1.set_title("Training Loss (Assistant JSON Tokens)")
    ax2.set_title("Validation Loss (2018–2020 Split)")
    for ax in (ax1, ax2):
        ax.set_xlabel("Epoch")
        ax.set_xticks(list(range(1, len(epochs) + 1)))
    ax1.set_ylabel("Cross-Entropy Loss")

    handles, labels = ax1.get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, -0.02), ncol=3, fontsize=8.8)
    fig.suptitle("LoRA Rank Adaptation Convergence on Apple Silicon MPS", fontsize=12.5, fontweight="bold", y=1.02)
    fig.tight_layout()

    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out


def plot_error_breakdown(payload: Dict[str, object], out_path: str | Path) -> Path:
    """Plot per-field accuracy comparison and Hobday category confusion matrix for best LoRA."""
    _configure_style()
    best_lora = str(payload["best_lora_condition"])
    compare = ["Zero-Shot", "3-Shot", best_lora]
    fields = [
        ("category_acc", "Hobday\nCategory"),
        ("tier_acc", "Severity\nTier"),
        ("persistence_acc", "Persistence\nClass"),
        ("asymmetry_acc", "Asymmetry\nProfile"),
        ("risk_acc", "Operational\nRisk"),
    ]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.7), gridspec_kw={"width_ratios": [1.35, 1.0]})

    x = np.arange(len(fields))
    w = 0.24
    for i, cond in enumerate(compare):
        vals = [100.0 * payload["conditions"][cond]["metrics"][k] for k, _ in fields]
        ax1.bar(x + (i - 1) * w, vals, width=w * 0.92, color=PALETTE.get(cond, "#1B365D"), label=cond, zorder=3)

    ax1.set_xticks(x)
    ax1.set_xticklabels([lbl for _, lbl in fields])
    ax1.set_ylabel("Accuracy (%)")
    ax1.set_ylim(0, 118)
    ax1.set_title("Per-Field Diagnostic Accuracy")
    ax1.legend(loc="upper left", ncol=3, fontsize=8.8)

    cm = np.asarray(payload["conditions"][best_lora]["metrics"]["confusion_matrix"], dtype=int)
    labels = payload["conditions"][best_lora]["metrics"]["confusion_labels"]
    im = ax2.imshow(cm, cmap=plt.cm.Blues)
    ax2.grid(False)
    ax2.set_xticks(np.arange(len(labels)))
    ax2.set_yticks(np.arange(len(labels)))
    ax2.set_xticklabels(labels)
    ax2.set_yticklabels(labels)
    ax2.set_xlabel("Predicted Category")
    ax2.set_ylabel("True Category")
    ax2.set_title(f"{best_lora} — Hobday Category Confusion")

    thresh = cm.max() / 2.0 if cm.size > 0 else 0
    for r in range(cm.shape[0]):
        for c in range(cm.shape[1]):
            ax2.text(
                c,
                r,
                str(cm[r, c]),
                ha="center",
                va="center",
                color="white" if cm[r, c] > thresh else "#1E293B",
                fontweight="bold",
                fontsize=10.5,
            )
    fig.colorbar(im, ax=ax2, fraction=0.046, pad=0.04)
    fig.tight_layout()

    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out
