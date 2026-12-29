"""Academic Matplotlib figures for PEFT / LoRA ablation results."""

from __future__ import annotations

from pathlib import Path
from typing import Dict

import matplotlib.pyplot as plt
import numpy as np

PALETTE = {
    "Rule-Based (Python)": "#059669",
    "DecisionTree (Tabular)": "#D97706",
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
    """Grouped bar chart comparing non-LLM baselines, Zero-Shot, 3-Shot, and LoRA r=4,8,16."""
    _configure_style()
    conditions = list(payload["conditions"].keys())
    metric_specs = [
        ("json_valid_rate", "JSON Schema\nValid"),
        ("classification_mean_acc", "5-Field Rule\nMean Acc"),
        ("risk_acc", "Operational\nRisk Acc"),
        ("all_class_exact", "All-Class\nExact"),
        ("summary_template_slot_acc", "Template Slot\nCopy Acc*"),
    ]

    x = np.arange(len(metric_specs))
    n_conds = len(conditions)
    width = 0.78 / max(n_conds, 1)
    offsets = (np.arange(n_conds) - (n_conds - 1) / 2.0) * width

    fig, ax = plt.subplots(figsize=(12.6, 5.7))
    has_multiseed = any(int(payload["conditions"][c].get("n_seeds", 1)) > 1 for c in conditions)
    for i, cond in enumerate(conditions):
        m_dict = payload["conditions"][cond]["metrics"]
        sd_dict = payload["conditions"][cond].get("metrics_std", {}) or {}
        vals = []
        stds = []
        for k, _ in metric_specs:
            if k == "classification_mean_acc" and k not in m_dict:
                vals.append(
                    100.0
                    * float(
                        np.mean(
                            [
                                m_dict["category_acc"],
                                m_dict["tier_acc"],
                                m_dict["persistence_acc"],
                                m_dict["asymmetry_acc"],
                                m_dict["risk_acc"],
                            ]
                        )
                    )
                )
            elif k == "summary_template_slot_acc" and k not in m_dict:
                vals.append(100.0 * m_dict["summary_factuality"])
            else:
                vals.append(100.0 * m_dict[k])
            stds.append(100.0 * float(sd_dict.get(k, 0.0)))
        show_err = any(s > 0.0 for s in stds)
        bars = ax.bar(
            x + offsets[i],
            vals,
            width=width * 0.90,
            label=cond,
            color=PALETTE.get(cond, "#1B365D"),
            yerr=stds if show_err else None,
            capsize=2.2 if show_err else 0,
            error_kw={"elinewidth": 0.9, "ecolor": "#1E293B"} if show_err else None,
            zorder=3,
        )
        for bar, val, sd_val in zip(bars, vals, stds):
            ax.text(
                bar.get_x() + bar.get_width() / 2.0,
                val + sd_val + 1.2,
                f"{val:.0f}",
                ha="center",
                va="bottom",
                fontsize=7.0,
                color="#334155",
            )

    n_test = payload["conditions"][conditions[0]]["metrics"]["n_samples"]
    ms_note = " (3 seeds mean ± SD for DecisionTree & LoRA)" if has_multiseed else ""
    ax.set_xticks(x)
    ax.set_xticklabels([label for _, label in metric_specs])
    ax.set_ylabel("Score (%)")
    ax.set_ylim(0, 116)
    ax.set_title(
        f"Non-LLM Baselines vs. Qwen2.5-0.5B-Instruct PEFT Ablation (Test n={n_test}){ms_note}\n"
        "*Template Slot Copy checks fixed-template number/label copying, not open-ended reasoning",
        pad=12,
        fontsize=10.6,
    )
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=4, fontsize=9.0)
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
    if "DecisionTree (Tabular)" in payload["conditions"]:
        compare = ["DecisionTree (Tabular)", "Zero-Shot", "3-Shot", best_lora]
    else:
        compare = ["Zero-Shot", "3-Shot", best_lora]
    fields = [
        ("category_acc", "Hobday\nCategory"),
        ("tier_acc", "Severity\nTier"),
        ("persistence_acc", "Persistence\nClass"),
        ("asymmetry_acc", "Asymmetry\nProfile"),
        ("risk_acc", "Operational\nRisk"),
    ]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.8, 4.8), gridspec_kw={"width_ratios": [1.38, 1.0]})

    x = np.arange(len(fields))
    n_cmp = len(compare)
    w = 0.76 / n_cmp
    offsets = (np.arange(n_cmp) - (n_cmp - 1) / 2.0) * w
    for i, cond in enumerate(compare):
        vals = [100.0 * payload["conditions"][cond]["metrics"][k] for k, _ in fields]
        ax1.bar(x + offsets[i], vals, width=w * 0.90, color=PALETTE.get(cond, "#1B365D"), label=cond, zorder=3)

    ax1.set_xticks(x)
    ax1.set_xticklabels([lbl for _, lbl in fields])
    ax1.set_ylabel("Accuracy (%)")
    ax1.set_ylim(0, 126)
    ax1.set_title("Per-Field Diagnostic Accuracy")
    ax1.legend(loc="upper left", ncol=2, fontsize=8.5)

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


def plot_asymmetry_control(payload: Dict[str, object], out_path: str | Path) -> Path:
    """Compare Raw Rates vs. Pre-Computed Ratio prompts on Asymmetry & All-Class Exact."""
    _configure_style()
    comparisons = payload["comparisons"]
    labels = list(comparisons.keys())
    maj_pct = 100.0 * float(payload["test_majority_class_baseline"])

    x = np.arange(len(labels))
    width = 0.36

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.0, 5.0), sharey=True)
    raw_color = "#64748B"
    ratio_color = "#1B365D"

    panels = [
        (ax1, "asymmetry_acc", "Asymmetry Profile Accuracy (%)"),
        (ax2, "all_class_exact", "All-Class Exact Match (%)"),
    ]
    for ax, metric_key, title in panels:
        raw_vals = [100.0 * float(comparisons[lbl]["raw_rates"][metric_key]) for lbl in labels]
        rat_vals = [
            100.0 * float(comparisons[lbl]["precomputed_ratio"][metric_key]) for lbl in labels
        ]
        b1 = ax.bar(
            x - width / 2, raw_vals, width=width * 0.92, color=raw_color, label="Raw Rates Prompt", zorder=3
        )
        b2 = ax.bar(
            x + width / 2,
            rat_vals,
            width=width * 0.92,
            color=ratio_color,
            label="Pre-Computed Ratio Prompt",
            zorder=3,
        )
        for bars in (b1, b2):
            for bar in bars:
                val = bar.get_height()
                ax.text(
                    bar.get_x() + bar.get_width() / 2.0,
                    val + 1.5,
                    f"{val:.0f}%",
                    ha="center",
                    va="bottom",
                    fontsize=8.3,
                    color="#1E293B",
                    zorder=5,
                    bbox=dict(facecolor="white", edgecolor="none", pad=0.8, alpha=0.85),
                )
        if metric_key == "asymmetry_acc":
            ax.axhline(
                maj_pct,
                color="#C84B31",
                linestyle="--",
                linewidth=1.5,
                zorder=4,
                label=f"Test Majority Class ({maj_pct:.0f}%)",
            )
        ax.set_xticks(x)
        ax.set_xticklabels(labels, fontsize=9.2)
        ax.set_ylim(0, 118)
        ax.set_title(title)

    ax1.set_ylabel("Score (%)")
    handles, leg_labels = ax1.get_legend_handles_labels()
    fig.legend(
        handles, leg_labels, loc="upper center", bbox_to_anchor=(0.5, -0.02), ncol=3, fontsize=9.2
    )
    fig.suptitle(
        "Controlled Asymmetry Ablation: Raw Rates vs. Pre-Computed onset/decline Ratio",
        fontsize=12.2,
        fontweight="bold",
        y=1.02,
    )
    fig.tight_layout()

    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out


def plot_scaling_and_dora(payload: Dict[str, object], out_path: str | Path) -> Path:
    """Two-panel chart: sample-size scaling (LoRA r=16 vs. DecisionTree) and LoRA vs. DoRA (r=8)."""
    _configure_style()
    curve = payload["sample_size_curve"]
    ns = sorted(int(k) for k in curve["lora_r16"].keys())
    lora_rank = int(payload["lora_rank"])
    dora_rank = int(payload["dora_rank"])

    lora_mean = [100.0 * float(curve["lora_r16"][str(n)]["metrics"]["classification_mean_acc"]) for n in ns]
    lora_risk = [100.0 * float(curve["lora_r16"][str(n)]["metrics"]["risk_acc"]) for n in ns]
    dt_mean = [100.0 * float(curve["decision_tree"][str(n)]["metrics"]["classification_mean_acc"]) for n in ns]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.4, 5.0), gridspec_kw={"width_ratios": [1.0, 1.18]})

    ax1.plot(ns, dt_mean, marker="^", linestyle="--", linewidth=2.0, color="#D97706", label="DecisionTree 5-Field Mean")
    ax1.plot(ns, lora_risk, marker="s", linewidth=2.0, color="#C84B31", label=f"LoRA (r={lora_rank}) Operational Risk")
    ax1.plot(ns, lora_mean, marker="o", linewidth=2.2, color="#1B365D", label=f"LoRA (r={lora_rank}) 5-Field Mean")

    for n, y_dt, y_risk, y_mean in zip(ns, dt_mean, lora_risk, lora_mean):
        if n == max(ns):
            ax1.annotate(
                f"{y_risk:.0f}%",
                (n, y_risk),
                textcoords="offset points",
                xytext=(0, 9),
                ha="center",
                fontsize=8.0,
                color="#9A3412",
                bbox=dict(facecolor="white", edgecolor="none", pad=0.6, alpha=0.85),
            )
            ax1.annotate(
                f"{y_dt:.1f}%",
                (n, y_dt),
                textcoords="offset points",
                xytext=(-22, -4),
                ha="right",
                fontsize=8.0,
                color="#92400E",
                bbox=dict(facecolor="white", edgecolor="none", pad=0.6, alpha=0.85),
            )
            ax1.annotate(
                f"{y_mean:.1f}%",
                (n, y_mean),
                textcoords="offset points",
                xytext=(0, -14),
                ha="center",
                fontsize=8.0,
                color="#1B365D",
                bbox=dict(facecolor="white", edgecolor="none", pad=0.6, alpha=0.85),
            )
        else:
            ax1.annotate(
                f"{y_dt:.1f}%",
                (n, y_dt),
                textcoords="offset points",
                xytext=(0, 8),
                ha="center",
                fontsize=8.0,
                color="#92400E",
            )
            ax1.annotate(
                f"{y_mean:.1f}%",
                (n, y_mean),
                textcoords="offset points",
                xytext=(0, 9),
                ha="center",
                fontsize=8.0,
                color="#1B365D",
                bbox=dict(facecolor="white", edgecolor="none", pad=0.5, alpha=0.85),
            )
            ax1.annotate(
                f"{y_risk:.0f}%",
                (n, y_risk),
                textcoords="offset points",
                xytext=(0, -14),
                ha="center",
                fontsize=8.0,
                color="#9A3412",
                bbox=dict(facecolor="white", edgecolor="none", pad=0.5, alpha=0.85),
            )

    ax1.set_xticks(ns)
    ax1.set_xticklabels([f"N={n}" for n in ns])
    ax1.set_xlabel("Training Sample Size (Episode-Grouped)")
    ax1.set_ylabel("Score (%)")
    ax1.set_ylim(0, 114)
    ax1.set_xlim(min(ns) - 24, max(ns) + 24)
    ax1.set_title(f"Training Sample-Size Scaling (LoRA r={lora_rank} vs. DecisionTree)")
    ax1.legend(loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=2, fontsize=8.1)

    lvd = payload["lora_vs_dora"]
    lora_lbl = f"LoRA (r={dora_rank})"
    dora_lbl = f"DoRA (r={dora_rank})"
    lora_entry = lvd[lora_lbl]
    dora_entry = lvd[dora_lbl]
    metric_specs = [
        ("classification_mean_acc", "5-Field\nMean Acc"),
        ("persistence_acc", "Persistence\nClass"),
        ("risk_acc", "Operational\nRisk"),
        ("all_class_exact", "All-Class\nExact"),
        ("summary_template_slot_acc", "Template\nSlot Copy*"),
    ]
    x = np.arange(len(metric_specs))
    width = 0.36
    lora_vals = [100.0 * float(lora_entry["metrics"][k]) for k, _ in metric_specs]
    dora_vals = [100.0 * float(dora_entry["metrics"][k]) for k, _ in metric_specs]

    l_m = float(lora_entry["trainable_params"]) / 1e6
    d_m = float(dora_entry["trainable_params"]) / 1e6
    b1 = ax2.bar(
        x - width / 2,
        lora_vals,
        width=width * 0.92,
        color="#1B365D",
        label=f"{lora_lbl}: {l_m:.2f}M ({lora_entry['trainable_pct']:.2f}%)",
        zorder=3,
    )
    b2 = ax2.bar(
        x + width / 2,
        dora_vals,
        width=width * 0.92,
        color="#2A9D8F",
        label=f"{dora_lbl}: {d_m:.2f}M ({dora_entry['trainable_pct']:.2f}%)",
        zorder=3,
    )
    for bars in (b1, b2):
        for bar in bars:
            val = bar.get_height()
            ax2.text(
                bar.get_x() + bar.get_width() / 2.0,
                val + 1.5,
                f"{val:.0f}%",
                ha="center",
                va="bottom",
                fontsize=8.0,
                color="#1E293B",
            )

    ax2.set_xticks(x)
    ax2.set_xticklabels([lbl for _, lbl in metric_specs], fontsize=9.0)
    ax2.set_ylim(0, 118)
    ax2.set_title(f"LoRA vs. DoRA Adaptation (r={dora_rank}, N={payload['full_train_size']}, seed={payload.get('seed', 42)})")
    ax2.legend(loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=2, fontsize=8.4)

    fig.tight_layout()
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out
