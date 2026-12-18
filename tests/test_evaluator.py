"""Unit tests for JSON extraction and diagnostic evaluation metrics."""

from __future__ import annotations

import json

from ocean_peft.evaluator import evaluate_predictions, extract_json_object
from ocean_peft.schema import build_diagnostic_target


def _make_pair(ratio: float, duration: int, imax: float):
    tel = {
        "event_uid": "SCS_14.12_114.12_20220101_1",
        "lat_deg": 14.125,
        "lon_deg": 114.125,
        "subregion": "Central SCS",
        "start_date": "2022-01-01",
        "end_date": "2022-01-10",
        "peak_date": "2022-01-05",
        "season": "DJF Winter",
        "duration_days": duration,
        "intensity_max_c": imax,
        "intensity_mean_c": 1.0,
        "intensity_cumulative_c_days": float(duration),
        "category_ratio": ratio,
        "pre_onset_7d_ssta_c": 0.3,
        "onset_rate_c_per_day": 0.05,
        "decline_rate_c_per_day": 0.05,
    }
    return tel, build_diagnostic_target(tel)


def test_extract_json_object_handles_fences_and_noise():
    raw = 'Here is the result:\n```json\n{"a": 1, "b": "ok"}\n```'
    assert extract_json_object(raw) == {"a": 1, "b": "ok"}
    assert extract_json_object("not valid json") is None


def test_evaluate_predictions_perfect_and_broken():
    tel1, t1 = _make_pair(1.50, 8, 1.20)   # Moderate, Short, Low
    tel2, t2 = _make_pair(2.50, 20, 2.00)  # Strong, Extended, High
    raws = [json.dumps(t1), "corrupt output"]

    res = evaluate_predictions([tel1, tel2], [t1, t2], raws)
    assert res["json_valid_rate"] == 0.5
    assert res["category_acc"] == 0.5
    assert res["classification_mean_acc"] == 0.5
    assert res["all_class_exact"] == 0.5
    assert res["summary_template_slot_acc"] == 0.5
    assert res["summary_factuality"] == res["summary_template_slot_acc"]
    assert 0.0 <= res["asymmetry_macro_f1"] <= 1.0
