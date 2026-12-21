"""Unit tests for non-LLM baselines (Rule-Based and DecisionTree)."""

from __future__ import annotations

import json
from pathlib import Path

from ocean_peft.baselines import DecisionTreeBaseline, RuleBasedBaseline, run_non_llm_baselines
from ocean_peft.evaluator import evaluate_predictions, extract_json_object
from ocean_peft.schema import REQUIRED_KEYS, build_diagnostic_target


REPO_ROOT = Path(__file__).resolve().parents[1]


def _load_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def test_rule_based_baseline_reaches_100_percent():
    rows = _load_jsonl(REPO_ROOT / "data" / "mhw_diagnostics_test.jsonl")[:20]
    res = run_non_llm_baselines(rows, rows, seed=42)
    rule_metrics = res["Rule-Based (Python)"]["metrics"]
    for key in (
        "json_valid_rate",
        "category_acc",
        "tier_acc",
        "persistence_acc",
        "asymmetry_acc",
        "risk_acc",
        "classification_mean_acc",
        "all_class_exact",
        "summary_template_slot_acc",
    ):
        assert rule_metrics[key] == 1.0

    # Also check raw JSON output directly on a synthetic edge event
    tel = dict(rows[0]["telemetry"])
    raw = RuleBasedBaseline().predict_raw_json([{"telemetry": tel}])[0]
    parsed = extract_json_object(raw)
    assert parsed == build_diagnostic_target(tel)


def test_decision_tree_baseline_fits_and_predicts_valid_json():
    train_rows = _load_jsonl(REPO_ROOT / "data" / "mhw_diagnostics_train.jsonl")
    test_rows = _load_jsonl(REPO_ROOT / "data" / "mhw_diagnostics_test.jsonl")

    tree = DecisionTreeBaseline(seed=42).fit(train_rows)
    assert tree.total_nodes > 0
    raws = tree.predict_raw_json(test_rows[:5])
    for raw in raws:
        parsed = extract_json_object(raw)
        assert parsed is not None
        assert all(k in parsed for k in REQUIRED_KEYS)

    res = run_non_llm_baselines(train_rows, test_rows, seed=42)
    dt_metrics = res["DecisionTree (Tabular)"]["metrics"]
    assert dt_metrics["json_valid_rate"] == 1.0
    assert dt_metrics["category_acc"] >= 0.95
    assert dt_metrics["persistence_acc"] >= 0.95


def test_decision_tree_with_precomputed_ratio_improves_asymmetry():
    train_rows = _load_jsonl(REPO_ROOT / "data" / "mhw_diagnostics_train.jsonl")
    test_rows = _load_jsonl(REPO_ROOT / "data" / "mhw_diagnostics_test.jsonl")
    test_tels = [r["telemetry"] for r in test_rows]
    test_tgts = [r["target"] for r in test_rows]

    tree_ratio = DecisionTreeBaseline(seed=42, include_onset_decline_ratio=True).fit(train_rows)
    raws = tree_ratio.predict_raw_json(test_rows)
    metrics = evaluate_predictions(test_tels, test_tgts, raws)
    assert metrics["json_valid_rate"] == 1.0
    assert metrics["asymmetry_acc"] >= 0.95
