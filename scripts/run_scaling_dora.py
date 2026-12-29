"""Run sample-size scaling (LoRA r=16 vs. DecisionTree) and LoRA-vs-DoRA (r=8) ablations."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd
import yaml

from ocean_peft.lora_runner import run_scaling_and_dora_ablation
from ocean_peft.plotting import plot_scaling_and_dora


def _build_summary_df(payload: dict) -> pd.DataFrame:
    rows = []
    curve = payload["sample_size_curve"]
    for n_str in sorted(curve["decision_tree"].keys(), key=int):
        dt = curve["decision_tree"][n_str]
        dm = dt["metrics"]
        rows.append(
            {
                "experiment": "sample_size_scaling",
                "condition": f"DecisionTree (N={n_str})",
                "sample_size": int(n_str),
                "trainable_params": dt["trainable_params"],
                "train_time_sec": dt["train_time_sec"],
                "json_valid_rate": dm["json_valid_rate"],
                "category_acc": dm["category_acc"],
                "persistence_acc": dm["persistence_acc"],
                "asymmetry_acc": dm["asymmetry_acc"],
                "risk_acc": dm["risk_acc"],
                "classification_mean_acc": dm["classification_mean_acc"],
                "all_class_exact": dm["all_class_exact"],
                "summary_template_slot_acc": dm["summary_template_slot_acc"],
            }
        )
    for n_str in sorted(curve["lora_r16"].keys(), key=int):
        lr = curve["lora_r16"][n_str]
        lm = lr["metrics"]
        rows.append(
            {
                "experiment": "sample_size_scaling",
                "condition": f"LoRA r={payload['lora_rank']} (N={n_str})",
                "sample_size": int(n_str),
                "trainable_params": lr["trainable_params"],
                "train_time_sec": lr["train_time_sec"],
                "json_valid_rate": lm["json_valid_rate"],
                "category_acc": lm["category_acc"],
                "persistence_acc": lm["persistence_acc"],
                "asymmetry_acc": lm["asymmetry_acc"],
                "risk_acc": lm["risk_acc"],
                "classification_mean_acc": lm["classification_mean_acc"],
                "all_class_exact": lm["all_class_exact"],
                "summary_template_slot_acc": lm["summary_template_slot_acc"],
            }
        )
    for cond_name, entry in payload["lora_vs_dora"].items():
        if cond_name == "deltas":
            continue
        em = entry["metrics"]
        rows.append(
            {
                "experiment": "lora_vs_dora",
                "condition": cond_name,
                "sample_size": int(payload["full_train_size"]),
                "trainable_params": entry["trainable_params"],
                "train_time_sec": entry["train_time_sec"],
                "json_valid_rate": em["json_valid_rate"],
                "category_acc": em["category_acc"],
                "persistence_acc": em["persistence_acc"],
                "asymmetry_acc": em["asymmetry_acc"],
                "risk_acc": em["risk_acc"],
                "classification_mean_acc": em["classification_mean_acc"],
                "all_class_exact": em["all_class_exact"],
                "summary_template_slot_acc": em["summary_template_slot_acc"],
            }
        )
    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run sample-size scaling and LoRA-vs-DoRA ablation on MHW diagnostics."
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "configs" / "qwen25_lora_ablation.yaml",
    )
    parser.add_argument(
        "--rerun-all",
        action="store_true",
        help="Re-train all scaling/DoRA conditions instead of reusing cached runs.",
    )
    args = parser.parse_args()

    repo_root = Path(__file__).resolve().parents[1]
    data_dir = repo_root / "data"
    results_dir = repo_root / "results"
    figures_dir = repo_root / "figures"

    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    payload = run_scaling_and_dora_ablation(
        cfg=cfg,
        data_dir=data_dir,
        results_dir=results_dir,
        reuse_existing=not args.rerun_all,
    )
    summary_df = _build_summary_df(payload)
    summary_df.to_csv(results_dir / "scaling_dora_summary.csv", index=False)
    plot_scaling_and_dora(payload, figures_dir / "scaling_and_dora.png")

    print("\n=== Sample-Size Scaling & LoRA vs. DoRA Summary ===")
    print(summary_df.to_string(index=False, float_format=lambda x: f"{x:.4f}"))


if __name__ == "__main__":
    main()
