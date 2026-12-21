"""Run controlled Raw Rates vs. Pre-Computed onset/decline ratio asymmetry ablation."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd
import yaml

from ocean_peft.lora_runner import run_asymmetry_control_ablation
from ocean_peft.plotting import plot_asymmetry_control


def _build_control_df(payload: dict) -> pd.DataFrame:
    rows = []
    for cond, entry in payload["comparisons"].items():
        rm = entry["raw_rates"]
        pm = entry["precomputed_ratio"]
        d = entry["deltas"]
        rows.append(
            {
                "condition": cond,
                "raw_json_valid_rate": rm["json_valid_rate"],
                "raw_asymmetry_acc": rm["asymmetry_acc"],
                "raw_asymmetry_macro_f1": rm["asymmetry_macro_f1"],
                "raw_classification_mean_acc": rm["classification_mean_acc"],
                "raw_all_class_exact": rm["all_class_exact"],
                "ratio_json_valid_rate": pm["json_valid_rate"],
                "ratio_asymmetry_acc": pm["asymmetry_acc"],
                "ratio_asymmetry_macro_f1": pm["asymmetry_macro_f1"],
                "ratio_classification_mean_acc": pm["classification_mean_acc"],
                "ratio_all_class_exact": pm["all_class_exact"],
                "delta_asymmetry_acc": d["asymmetry_acc_delta"],
                "delta_asymmetry_macro_f1": d["asymmetry_macro_f1_delta"],
                "delta_all_class_exact": d["all_class_exact_delta"],
            }
        )
    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Controlled prompt ablation supplying pre-computed onset_decline_ratio."
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "configs" / "qwen25_lora_ablation.yaml",
    )
    parser.add_argument(
        "--rank",
        type=int,
        default=16,
        help="LoRA rank to train for the +Ratio control (must match a rank in ablation_metrics.json).",
    )
    args = parser.parse_args()

    repo_root = Path(__file__).resolve().parents[1]
    data_dir = repo_root / "data"
    results_dir = repo_root / "results"
    figures_dir = repo_root / "figures"

    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    payload = run_asymmetry_control_ablation(
        cfg=cfg,
        data_dir=data_dir,
        results_dir=results_dir,
        control_rank=args.rank,
    )
    summary_df = _build_control_df(payload)
    summary_df.to_csv(results_dir / "asymmetry_control_summary.csv", index=False)
    plot_asymmetry_control(payload, figures_dir / "asymmetry_control.png")

    print("\n=== Asymmetry Control Summary (Raw Rates vs. Pre-Computed Ratio) ===")
    print(f"Test majority class baseline: {payload['test_majority_class_baseline']:.4f}")
    print(summary_df.to_string(index=False, float_format=lambda x: f"{x:.4f}"))


if __name__ == "__main__":
    main()
