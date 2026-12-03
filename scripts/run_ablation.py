"""Run full Zero-Shot, 3-Shot, and LoRA r=4,8,16 ablation benchmark and generate figures."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd
import yaml

from ocean_peft.lora_runner import run_ablation_suite
from ocean_peft.plotting import (
    plot_ablation_overview,
    plot_error_breakdown,
    plot_training_curves,
)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Qwen2.5 LoRA rank ablation on MHW diagnostics.")
    parser.add_argument(
        "--config",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "configs" / "qwen25_lora_ablation.yaml",
    )
    args = parser.parse_args()

    repo_root = Path(__file__).resolve().parents[1]
    data_dir = repo_root / "data"
    results_dir = repo_root / "results"
    figures_dir = repo_root / "figures"

    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    payload = run_ablation_suite(cfg=cfg, data_dir=data_dir, results_dir=results_dir)

    rows = []
    for cond_name, info in payload["conditions"].items():
        m = info["metrics"]
        rows.append(
            {
                "condition": cond_name,
                "trainable_params": info["trainable_params"],
                "trainable_pct": info["trainable_pct"],
                "train_time_sec": info["train_time_sec"],
                "eval_time_sec": info["eval_time_sec"],
                "json_valid_rate": m["json_valid_rate"],
                "category_acc": m["category_acc"],
                "category_macro_f1": m["category_macro_f1"],
                "tier_acc": m["tier_acc"],
                "persistence_acc": m["persistence_acc"],
                "asymmetry_acc": m["asymmetry_acc"],
                "risk_acc": m["risk_acc"],
                "all_class_exact": m["all_class_exact"],
                "summary_factuality": m["summary_factuality"],
            }
        )
    summary_df = pd.DataFrame(rows)
    summary_df.to_csv(results_dir / "ablation_summary.csv", index=False)

    plot_ablation_overview(payload, figures_dir / "ablation_overview.png")
    plot_training_curves(payload, figures_dir / "training_curves.png")
    plot_error_breakdown(payload, figures_dir / "error_breakdown.png")

    print("\n=== LoRA Ablation Summary ===")
    print(summary_df.to_string(index=False, float_format=lambda x: f"{x:.4f}"))


if __name__ == "__main__":
    main()
