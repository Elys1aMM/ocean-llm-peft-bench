"""Non-LLM baselines (deterministic Python rule engine and tabular DecisionTree)."""

from __future__ import annotations

import time
from typing import Dict, List, Optional, Sequence

import numpy as np
from sklearn.tree import DecisionTreeClassifier

from ocean_peft.evaluator import evaluate_predictions
from ocean_peft.schema import (
    build_diagnostic_target,
    compute_onset_decline_ratio,
    format_target_json,
)

FEATURE_COLS = (
    "duration_days",
    "intensity_max_c",
    "intensity_mean_c",
    "intensity_cumulative_c_days",
    "category_ratio",
    "onset_rate_c_per_day",
    "decline_rate_c_per_day",
    "pre_onset_7d_ssta_c",
)

CLASS_FIELDS = (
    "hobday_category",
    "severity_tier",
    "persistence_class",
    "asymmetry_profile",
    "operational_risk",
)


def _rows_to_matrix(
    rows: Sequence[Dict[str, object]],
    include_onset_decline_ratio: bool = False,
) -> np.ndarray:
    """Convert telemetry dictionaries into a float64 feature array."""
    matrix = []
    for r in rows:
        tel = r["telemetry"]
        feats = [float(tel[col]) for col in FEATURE_COLS]
        if include_onset_decline_ratio:
            feats.append(compute_onset_decline_ratio(tel))
        matrix.append(feats)
    return np.array(matrix, dtype=np.float64)


class RuleBasedBaseline:
    """Deterministic Python Hobday rubric baseline (100% oracle upper bound)."""

    def predict_raw_json(self, rows: Sequence[Dict[str, object]]) -> List[str]:
        return [format_target_json(build_diagnostic_target(r["telemetry"])) for r in rows]


class DecisionTreeBaseline:
    """Per-field DecisionTreeClassifier trained on raw numeric telemetry."""

    def __init__(
        self,
        seed: int = 42,
        max_depth: Optional[int] = None,
        include_onset_decline_ratio: bool = False,
    ) -> None:
        self.seed = int(seed)
        self.max_depth = max_depth
        self.include_onset_decline_ratio = bool(include_onset_decline_ratio)
        self.trees: Dict[str, DecisionTreeClassifier] = {}

    @property
    def total_nodes(self) -> int:
        return int(sum(int(clf.tree_.node_count) for clf in self.trees.values()))

    def fit(self, train_rows: Sequence[Dict[str, object]]) -> "DecisionTreeBaseline":
        x_train = _rows_to_matrix(
            train_rows, include_onset_decline_ratio=self.include_onset_decline_ratio
        )
        self.trees = {}
        for idx, field in enumerate(CLASS_FIELDS):
            y_train = [str(r["target"][field]) for r in train_rows]
            clf = DecisionTreeClassifier(random_state=self.seed + idx, max_depth=self.max_depth)
            clf.fit(x_train, y_train)
            self.trees[field] = clf
        return self

    def predict_raw_json(self, rows: Sequence[Dict[str, object]]) -> List[str]:
        if not self.trees:
            raise RuntimeError("DecisionTreeBaseline must be fitted before calling predict_raw_json.")
        x_test = _rows_to_matrix(
            rows, include_onset_decline_ratio=self.include_onset_decline_ratio
        )
        preds_by_field = {field: self.trees[field].predict(x_test) for field in CLASS_FIELDS}

        raw_outputs: List[str] = []
        for idx, row in enumerate(rows):
            tel = row["telemetry"]
            cat = str(preds_by_field["hobday_category"][idx])
            tier = str(preds_by_field["severity_tier"][idx])
            summary = (
                f"A {int(tel['duration_days'])}-day {tier} ({cat}) marine heatwave during {tel['season']} "
                f"in {tel['subregion']} ({float(tel['lat_deg']):.2f}N, {float(tel['lon_deg']):.2f}E) "
                f"peaked at +{float(tel['intensity_max_c']):.2f} C ({float(tel['category_ratio']):.2f}x threshold) "
                f"with {float(tel['intensity_cumulative_c_days']):.2f} C-days cumulative intensity."
            )
            obj = {
                "hobday_category": cat,
                "severity_tier": tier,
                "persistence_class": str(preds_by_field["persistence_class"][idx]),
                "asymmetry_profile": str(preds_by_field["asymmetry_profile"][idx]),
                "operational_risk": str(preds_by_field["operational_risk"][idx]),
                "diagnostic_summary": summary,
            }
            raw_outputs.append(format_target_json(obj))
        return raw_outputs


def run_non_llm_baselines(
    train_rows: Sequence[Dict[str, object]],
    test_rows: Sequence[Dict[str, object]],
    seed: int = 42,
) -> Dict[str, Dict[str, object]]:
    """Evaluate Rule-Based and DecisionTree baselines using the shared diagnostic evaluator."""
    test_tels = [r["telemetry"] for r in test_rows]
    test_tgts = [r["target"] for r in test_rows]
    results: Dict[str, Dict[str, object]] = {}

    rule = RuleBasedBaseline()
    t0 = time.perf_counter()
    rule_raw = rule.predict_raw_json(test_rows)
    rule_eval_s = time.perf_counter() - t0
    rule_metrics = evaluate_predictions(test_tels, test_tgts, rule_raw)
    results["Rule-Based (Python)"] = {
        "model_family": "non_llm",
        "trainable_params": 0,
        "trainable_pct": 0.0,
        "train_time_sec": 0.0,
        "eval_time_sec": float(rule_eval_s),
        "train_loss_curve": [],
        "val_loss_curve": [],
        "best_epoch": 0,
        "metrics": {k: v for k, v in rule_metrics.items() if k != "parsed_predictions"},
    }

    tree = DecisionTreeBaseline(seed=seed)
    t_fit0 = time.perf_counter()
    tree.fit(train_rows)
    tree_fit_s = time.perf_counter() - t_fit0
    t_eval0 = time.perf_counter()
    tree_raw = tree.predict_raw_json(test_rows)
    tree_eval_s = time.perf_counter() - t_eval0
    tree_metrics = evaluate_predictions(test_tels, test_tgts, tree_raw)
    results["DecisionTree (Tabular)"] = {
        "model_family": "non_llm",
        "trainable_params": tree.total_nodes,
        "trainable_pct": 0.0,
        "train_time_sec": float(tree_fit_s),
        "eval_time_sec": float(tree_eval_s),
        "train_loss_curve": [],
        "val_loss_curve": [],
        "best_epoch": 0,
        "metrics": {k: v for k, v in tree_metrics.items() if k != "parsed_predictions"},
    }
    return results
