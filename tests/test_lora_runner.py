"""Unit tests for multi-seed aggregation, scaling subsamples, and Day 9 visualizations."""

from __future__ import annotations

from collections import Counter
import json
from pathlib import Path

import numpy as np

from ocean_peft.dataset_builder import episode_stratified_sample
from ocean_peft.lora_runner import aggregate_seed_runs
from ocean_peft.plotting import plot_ablation_overview, plot_scaling_and_dora

REPO_ROOT = Path(__file__).resolve().parents[1]


def _make_seed_run(seed: int, risk_acc: float, exact: float, mean_acc: float) -> dict:
    return {
        "seed": seed,
        "rank": 8,
        "use_dora": False,
        "trainable_params": 4399104,
        "total_params": 498431872,
        "trainable_pct": 0.8826,
        "train_time_sec": 500.0 + seed,
        "eval_time_sec": 40.0,
        "train_loss_curve": [0.3, 0.02, 0.01],
        "val_loss_curve": [0.04, 0.015, 0.01],
        "best_epoch": 3,
        "metrics": {
            "n_samples": 100,
            "json_valid_rate": 1.0,
            "category_acc": 1.0,
            "category_macro_f1": 1.0,
            "category_weighted_f1": 1.0,
            "tier_acc": 1.0,
            "persistence_acc": 0.95,
            "asymmetry_acc": 0.43,
            "asymmetry_macro_f1": 0.2005,
            "risk_acc": risk_acc,
            "classification_mean_acc": mean_acc,
            "all_class_exact": exact,
            "summary_template_slot_acc": 1.0,
            "summary_factuality": 1.0,
            "confusion_labels": ["Moderate", "Strong", "Severe"],
            "confusion_matrix": [[77, 0, 0], [0, 16, 0], [0, 0, 7]],
        },
        "raw_outputs": ["{}"],
    }


def test_aggregate_seed_runs_mean_and_std():
    runs = [
        _make_seed_run(42, 0.94, 0.38, 0.864),
        _make_seed_run(123, 0.96, 0.40, 0.870),
        _make_seed_run(456, 0.92, 0.36, 0.858),
    ]
    agg = aggregate_seed_runs(runs)
    assert agg["n_seeds"] == 3
    assert agg["seeds"] == [42, 123, 456]
    assert set(agg["per_seed"].keys()) == {"42", "123", "456"}
    assert "raw_outputs" not in agg["per_seed"]["42"]

    assert np.isclose(agg["metrics"]["risk_acc"], 0.94)
    assert np.isclose(agg["metrics_std"]["risk_acc"], np.std([0.94, 0.96, 0.92], ddof=1))
    assert np.isclose(agg["metrics"]["all_class_exact"], 0.38)
    assert np.isclose(agg["metrics_std"]["all_class_exact"], np.std([0.38, 0.40, 0.36], ddof=1))
    assert np.isclose(agg["metrics"]["classification_mean_acc"], 0.864)
    assert agg["metrics"]["confusion_matrix"] == [[77, 0, 0], [0, 16, 0], [0, 0, 7]]
    assert len(agg["train_loss_curve"]) == 3


def test_episode_stratified_subsamples_for_scaling():
    train_path = REPO_ROOT / "data" / "mhw_diagnostics_train.jsonl"
    train_rows = [json.loads(line) for line in train_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    for n_target in (60, 120):
        sub = episode_stratified_sample(train_rows, n_target=n_target, max_per_episode=3, seed=42)
        assert len(sub) == n_target
        cats = {r["target"]["hobday_category"] for r in sub}
        assert {"Moderate", "Strong", "Severe"}.issubset(cats)
        ep_counts = Counter(str(r["telemetry"]["episode_id"]) for r in sub)
        assert max(ep_counts.values()) <= 3


def test_multiseed_and_scaling_plots_render(tmp_path: Path):
    base_metrics = _make_seed_run(42, 0.94, 0.38, 0.864)["metrics"]
    overview_payload = {
        "conditions": {
            "Rule-Based (Python)": {"n_seeds": 1, "metrics": base_metrics, "metrics_std": {}},
            "DecisionTree (Tabular)": {
                "n_seeds": 3,
                "metrics": base_metrics,
                "metrics_std": {k: 0.01 for k in ("json_valid_rate", "classification_mean_acc", "risk_acc", "all_class_exact", "summary_template_slot_acc")},
            },
            "LoRA (r=8)": {
                "n_seeds": 3,
                "metrics": base_metrics,
                "metrics_std": {k: 0.02 for k in ("json_valid_rate", "classification_mean_acc", "risk_acc", "all_class_exact", "summary_template_slot_acc")},
            },
        }
    }
    out1 = plot_ablation_overview(overview_payload, tmp_path / "overview.png")
    assert out1.exists() and out1.stat().st_size > 1024

    scaling_payload = {
        "lora_rank": 16,
        "dora_rank": 8,
        "full_train_size": 240,
        "sample_size_curve": {
            "decision_tree": {
                "60": {"trainable_params": 40, "metrics": {**base_metrics, "classification_mean_acc": 0.90}},
                "120": {"trainable_params": 60, "metrics": {**base_metrics, "classification_mean_acc": 0.93}},
                "240": {"trainable_params": 85, "metrics": {**base_metrics, "classification_mean_acc": 0.95}},
            },
            "lora_r16": {
                "60": {"trainable_params": 8798208, "metrics": {**base_metrics, "classification_mean_acc": 0.78, "risk_acc": 0.76}},
                "120": {"trainable_params": 8798208, "metrics": {**base_metrics, "classification_mean_acc": 0.84, "risk_acc": 0.89}},
                "240": {"trainable_params": 8798208, "metrics": {**base_metrics, "classification_mean_acc": 0.868, "risk_acc": 0.96}},
            },
        },
        "lora_vs_dora": {
            "LoRA (r=8)": {"trainable_params": 4399104, "trainable_pct": 0.8826, "metrics": base_metrics},
            "DoRA (r=8)": {"trainable_params": 4703232, "trainable_pct": 0.9430, "metrics": {**base_metrics, "risk_acc": 0.95, "all_class_exact": 0.39}},
        },
    }
    out2 = plot_scaling_and_dora(scaling_payload, tmp_path / "scaling_dora.png")
    assert out2.exists() and out2.stat().st_size > 1024
