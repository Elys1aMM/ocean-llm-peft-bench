"""Unit tests for deterministic MHW diagnostic rubric and prompt formatting."""

from __future__ import annotations

from ocean_peft.schema import (
    REQUIRED_KEYS,
    SYSTEM_PROMPT,
    SYSTEM_PROMPT_WITH_RATIO,
    build_diagnostic_target,
    build_few_shot_messages,
    classify_season,
    classify_subregion,
    compute_onset_decline_ratio,
    format_user_prompt,
)


def _sample_telemetry(**overrides):
    base = {
        "event_uid": "SCS_16.12_115.12_20230918_1",
        "lat_deg": 16.125,
        "lon_deg": 115.125,
        "subregion": classify_subregion(16.125),
        "start_date": "2023-09-18",
        "end_date": "2023-10-20",
        "peak_date": "2023-10-02",
        "season": classify_season(10),
        "duration_days": 33,
        "intensity_max_c": 1.75,
        "intensity_mean_c": 1.15,
        "intensity_cumulative_c_days": 37.95,
        "category_ratio": 2.50,
        "pre_onset_7d_ssta_c": 0.42,
        "onset_rate_c_per_day": 0.08,
        "decline_rate_c_per_day": 0.04,
    }
    base.update(overrides)
    return base


def test_target_builder_strong_prolonged_critical():
    tel = _sample_telemetry()
    tgt = build_diagnostic_target(tel)
    assert set(tgt.keys()) == set(REQUIRED_KEYS)
    assert tgt["hobday_category"] == "Strong"
    assert tgt["severity_tier"] == "Category II"
    assert tgt["persistence_class"] == "Prolonged"
    assert tgt["asymmetry_profile"] == "Rapid-Onset / Slow-Decline"
    assert tgt["operational_risk"] == "Critical"


def test_target_builder_moderate_short_low():
    tel = _sample_telemetry(
        duration_days=7,
        intensity_max_c=1.05,
        category_ratio=1.50,
        intensity_cumulative_c_days=6.30,
        onset_rate_c_per_day=0.05,
        decline_rate_c_per_day=0.05,
    )
    tgt = build_diagnostic_target(tel)
    assert tgt["hobday_category"] == "Moderate"
    assert tgt["severity_tier"] == "Category I"
    assert tgt["persistence_class"] == "Short"
    assert tgt["asymmetry_profile"] == "Symmetric"
    assert tgt["operational_risk"] == "Low"


def test_few_shot_message_structure():
    tel = _sample_telemetry()
    tgt = build_diagnostic_target(tel)
    msgs = build_few_shot_messages([{"telemetry": tel, "target": tgt}], tel)
    assert [m["role"] for m in msgs] == ["system", "user", "assistant", "user"]
    assert msgs[0]["content"] == SYSTEM_PROMPT


def test_precomputed_ratio_prompt_formatting():
    tel = _sample_telemetry(onset_rate_c_per_day=0.08, decline_rate_c_per_day=0.04)
    tgt = build_diagnostic_target(tel)
    assert compute_onset_decline_ratio(tel) == 2.0

    raw_prompt = format_user_prompt(tel, include_onset_decline_ratio=False)
    ratio_prompt = format_user_prompt(tel, include_onset_decline_ratio=True)
    assert "onset_decline_ratio=" not in raw_prompt
    assert "onset_decline_ratio=2.000" in ratio_prompt

    msgs = build_few_shot_messages(
        [{"telemetry": tel, "target": tgt}],
        tel,
        include_onset_decline_ratio=True,
    )
    assert msgs[0]["content"] == SYSTEM_PROMPT_WITH_RATIO
    assert "onset_decline_ratio=2.000" in msgs[1]["content"]
    assert "onset_decline_ratio=2.000" in msgs[3]["content"]
