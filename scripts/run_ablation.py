"""Run non-LLM baselines and Zero-Shot / 3-Shot / LoRA rank ablation benchmark."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict

import numpy as np
import pandas as pd
import yaml

from ocean_peft.baselines import run_non_llm_baselines
from ocean_peft.lora_runner import load_jsonl, run_ablation_suite
from ocean_peft.plotting import (
    plot_ablation_overview,
    plot_error_breakdown,
    plot_training_curves,
)


def _enrich_condition_metrics(metrics: Dict[str, object]) -> Dict[str, object]:
    """Ensure derived classification mean and template slot metrics exist without altering values."""
    out = dict(metrics)
    if "classification_mean_acc" not in out:
        out["classification_mean_acc"] = float(
            np.mean(
                [
                    float(out["category_acc"]),
                    float(out["tier_acc"]),
                    float(out["persistence_acc"]),
                    float(out["asymmetry_acc"]),
                    float(out["risk_acc"]),
                ]
            )
        )
    if "summary_template_slot_acc" not in out and "summary_factuality" in out:
        out["summary_template_slot_acc"] = float(out["summary_factuality"])
    if "summary_factuality" not in out and "summary_template_slot_acc" in out:
        out["summary_factuality"] = float(out["summary_template_slot_acc"])
    return out


def _build_summary_df(payload: Dict[str, object]) -> pd.DataFrame:
    rows = []
    for cond_name, info in payload["conditions"].items():
        m = _enrich_condition_metrics(info["metrics"])
        sd = info.get("metrics_std", {}) or {}
        rows.append(
            {
                "condition": cond_name,
                "n_seeds": int(info.get("n_seeds", 1)),
                "trainable_params": info["trainable_params"],
                "trainable_pct": info["trainable_pct"],
                "train_time_sec": info["train_time_sec"],
                "eval_time_sec": info["eval_time_sec"],
                "json_valid_rate": m["json_valid_rate"],
                "category_acc": m["category_acc"],
                "category_acc_std": sd.get("category_acc", 0.0),
                "category_macro_f1": m["category_macro_f1"],
                "tier_acc": m["tier_acc"],
                "persistence_acc": m["persistence_acc"],
                "persistence_acc_std": sd.get("persistence_acc", 0.0),
                "asymmetry_acc": m["asymmetry_acc"],
                "asymmetry_acc_std": sd.get("asymmetry_acc", 0.0),
                "asymmetry_macro_f1": m.get("asymmetry_macro_f1"),
                "risk_acc": m["risk_acc"],
                "risk_acc_std": sd.get("risk_acc", 0.0),
                "classification_mean_acc": m["classification_mean_acc"],
                "classification_mean_acc_std": sd.get("classification_mean_acc", 0.0),
                "all_class_exact": m["all_class_exact"],
                "all_class_exact_std": sd.get("all_class_exact", 0.0),
                "summary_template_slot_acc": m["summary_template_slot_acc"],
                "summary_template_slot_acc_std": sd.get("summary_template_slot_acc", 0.0),
                "summary_factuality": m["summary_factuality"],
            }
        )
    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Qwen2.5 LoRA rank ablation on MHW diagnostics.")
    parser.add_argument(
        "--config",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "configs" / "qwen25_lora_ablation.yaml",
    )
    parser.add_argument(
        "--baselines-only",
        action="store_true",
        help="Run non-LLM baselines on existing splits and merge with saved LLM results without retraining.",
    )
    parser.add_argument(
        "--rerun-all",
        action="store_true",
        help="Re-run all seeds and prompt evaluations instead of reusing cached seed runs.",
    )
    args = parser.parse_args()

    repo_root = Path(__file__).resolve().parents[1]
    data_dir = repo_root / "data"
    results_dir = repo_root / "results"
    figures_dir = repo_root / "figures"

    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    if args.baselines_only:
        metrics_path = results_dir / "ablation_metrics.json"
        if not metrics_path.exists():
            raise FileNotFoundError(f"Expected saved LLM metrics at {metrics_path}")
        existing_payload = json.loads(metrics_path.read_text(encoding="utf-8"))
        train_rows = load_jsonl(data_dir / "mhw_diagnostics_train.jsonl")
        test_rows = load_jsonl(data_dir / "mhw_diagnostics_test.jsonl")
        baseline_conds = run_non_llm_baselines(
            train_rows, test_rows, seed=int(cfg["training"]["seed"])
        )

        merged_conditions: Dict[str, Dict[str, object]] = dict(baseline_conds)
        for cname, info in existing_payload["conditions"].items():
            if cname in baseline_conds:
                continue
            merged_conditions[cname] = {
                **info,
                "metrics": _enrich_condition_metrics(info["metrics"]),
            }

        payload = {
            **existing_payload,
            "conditions": merged_conditions,
        }
        metrics_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        summary_df = _build_summary_df(payload)
        summary_df.to_csv(results_dir / "ablation_summary.csv", index=False)
        plot_ablation_overview(payload, figures_dir / "ablation_overview.png")
        plot_error_breakdown(payload, figures_dir / "error_breakdown.png")
    else:
        payload = run_ablation_suite(
            cfg=cfg,
            data_dir=data_dir,
            results_dir=results_dir,
            reuse_existing_seeds=not args.rerun_all,
        )
        summary_df = _build_summary_df(payload)
        summary_df.to_csv(results_dir / "ablation_summary.csv", index=False)
        plot_ablation_overview(payload, figures_dir / "ablation_overview.png")
        plot_training_curves(payload, figures_dir / "training_curves.png")
        plot_error_breakdown(payload, figures_dir / "error_breakdown.png")

    print("\n=== Ablation Summary ===")
    print(summary_df.to_string(index=False, float_format=lambda x: f"{x:.4f}"))


if __name__ == "__main__":
    main()
