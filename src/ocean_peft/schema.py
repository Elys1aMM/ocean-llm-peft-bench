"""Deterministic Hobday (2016, 2018) scientific diagnostic schema and prompting."""

from __future__ import annotations

import json
from typing import Dict, List

REQUIRED_KEYS = [
    "hobday_category",
    "severity_tier",
    "persistence_class",
    "asymmetry_profile",
    "operational_risk",
    "diagnostic_summary",
]

HOBDAY_CATEGORIES = ["Moderate", "Strong", "Severe", "Extreme"]
SEVERITY_TIERS = ["Category I", "Category II", "Category III", "Category IV"]
PERSISTENCE_CLASSES = ["Short", "Extended", "Prolonged"]
ASYMMETRY_PROFILES = [
    "Rapid-Onset / Slow-Decline",
    "Slow-Onset / Rapid-Decline",
    "Symmetric",
]
RISK_LEVELS = ["Low", "Elevated", "High", "Critical"]

SYSTEM_PROMPT = (
    "You are an oceanographer producing structured Marine Heatwave (MHW) diagnostics. "
    "Return ONLY a valid JSON object with these 6 exact keys: "
    "\"hobday_category\" (Moderate if ratio<2.0, Strong if 2.0<=ratio<3.0, Severe if 3.0<=ratio<4.0, Extreme if >=4.0), "
    "\"severity_tier\" (Category I/II/III/IV matching hobday_category), "
    "\"persistence_class\" (Short: 5-13d, Extended: 14-29d, Prolonged: >=30d), "
    "\"asymmetry_profile\" (Rapid-Onset / Slow-Decline if onset>1.15*decline; "
    "Slow-Onset / Rapid-Decline if decline>1.15*onset; else Symmetric), "
    "\"operational_risk\" (Critical: Severe/Extreme or Strong+Prolonged; "
    "High: Strong+Short/Extended or Moderate+Prolonged; Elevated: Moderate+Extended; Low: Moderate+Short), "
    "\"diagnostic_summary\" (one scientific sentence citing duration, severity_tier, hobday_category, "
    "season, subregion, intensity_max_c, category_ratio, and intensity_cumulative_c_days)."
)

SYSTEM_PROMPT_WITH_RATIO = (
    "You are an oceanographer producing structured Marine Heatwave (MHW) diagnostics. "
    "Return ONLY a valid JSON object with these 6 exact keys: "
    "\"hobday_category\" (Moderate if ratio<2.0, Strong if 2.0<=ratio<3.0, Severe if 3.0<=ratio<4.0, Extreme if >=4.0), "
    "\"severity_tier\" (Category I/II/III/IV matching hobday_category), "
    "\"persistence_class\" (Short: 5-13d, Extended: 14-29d, Prolonged: >=30d), "
    "\"asymmetry_profile\" (Rapid-Onset / Slow-Decline if onset_decline_ratio>1.150; "
    "Slow-Onset / Rapid-Decline if onset_decline_ratio<0.870; else Symmetric), "
    "\"operational_risk\" (Critical: Severe/Extreme or Strong+Prolonged; "
    "High: Strong+Short/Extended or Moderate+Prolonged; Elevated: Moderate+Extended; Low: Moderate+Short), "
    "\"diagnostic_summary\" (one scientific sentence citing duration, severity_tier, hobday_category, "
    "season, subregion, intensity_max_c, category_ratio, and intensity_cumulative_c_days)."
)


def compute_onset_decline_ratio(telemetry: Dict[str, object]) -> float:
    """Compute pre-computed onset_rate / decline_rate ratio with zero-division protection."""
    return float(telemetry["onset_rate_c_per_day"]) / max(
        float(telemetry["decline_rate_c_per_day"]), 1e-6
    )


def get_system_prompt(include_onset_decline_ratio: bool = False) -> str:
    return SYSTEM_PROMPT_WITH_RATIO if include_onset_decline_ratio else SYSTEM_PROMPT


def classify_subregion(lat_deg: float) -> str:
    if lat_deg >= 15.5:
        return "Northern SCS"
    if lat_deg >= 12.5:
        return "Central SCS"
    return "Southern SCS"


def classify_season(month: int) -> str:
    if month in (12, 1, 2):
        return "DJF Winter"
    if month in (3, 4, 5):
        return "MAM Spring"
    if month in (6, 7, 8):
        return "JJA Summer"
    return "SON Autumn"


def build_diagnostic_target(telemetry: Dict[str, object]) -> Dict[str, object]:
    """Compute deterministic scientific diagnostic JSON from MHW physical telemetry."""
    i_max = float(telemetry["intensity_max_c"])
    i_cum = float(telemetry["intensity_cumulative_c_days"])
    ratio = float(telemetry["category_ratio"])
    duration = int(telemetry["duration_days"])
    onset_rate = float(telemetry["onset_rate_c_per_day"])
    decline_rate = float(telemetry["decline_rate_c_per_day"])

    if ratio < 2.0:
        cat, tier = "Moderate", "Category I"
    elif ratio < 3.0:
        cat, tier = "Strong", "Category II"
    elif ratio < 4.0:
        cat, tier = "Severe", "Category III"
    else:
        cat, tier = "Extreme", "Category IV"

    if duration <= 13:
        pers = "Short"
    elif duration <= 29:
        pers = "Extended"
    else:
        pers = "Prolonged"

    if onset_rate > 1.15 * decline_rate:
        asym = "Rapid-Onset / Slow-Decline"
    elif decline_rate > 1.15 * onset_rate:
        asym = "Slow-Onset / Rapid-Decline"
    else:
        asym = "Symmetric"

    if cat in {"Severe", "Extreme"} or (cat == "Strong" and pers == "Prolonged"):
        risk = "Critical"
    elif (cat == "Strong" and pers in {"Short", "Extended"}) or (cat == "Moderate" and pers == "Prolonged"):
        risk = "High"
    elif cat == "Moderate" and pers == "Extended":
        risk = "Elevated"
    else:
        risk = "Low"

    summary = (
        f"A {duration}-day {tier} ({cat}) marine heatwave during {telemetry['season']} "
        f"in {telemetry['subregion']} ({telemetry['lat_deg']:.2f}N, {telemetry['lon_deg']:.2f}E) "
        f"peaked at +{i_max:.2f} C ({ratio:.2f}x threshold) with {i_cum:.2f} C-days cumulative intensity."
    )

    return {
        "hobday_category": cat,
        "severity_tier": tier,
        "persistence_class": pers,
        "asymmetry_profile": asym,
        "operational_risk": risk,
        "diagnostic_summary": summary,
    }


def format_user_prompt(
    telemetry: Dict[str, object],
    include_onset_decline_ratio: bool = False,
) -> str:
    """Format physical MHW telemetry into a compact structured prompt."""
    ratio_suffix = ""
    if include_onset_decline_ratio:
        ratio_suffix = f", onset_decline_ratio={compute_onset_decline_ratio(telemetry):.3f}"
    return (
        f"Region: {telemetry['subregion']} ({telemetry['lat_deg']:.2f}N, {telemetry['lon_deg']:.2f}E) | "
        f"Season: {telemetry['season']}\n"
        f"Dates: {telemetry['start_date']} to {telemetry['end_date']} | Duration: {telemetry['duration_days']}d\n"
        f"Intensity: max=+{telemetry['intensity_max_c']:.2f}C, mean=+{telemetry['intensity_mean_c']:.2f}C, "
        f"cum={telemetry['intensity_cumulative_c_days']:.2f}C-days, ratio={telemetry['category_ratio']:.2f}x\n"
        f"Dynamics: onset={telemetry['onset_rate_c_per_day']:.3f}C/d, "
        f"decline={telemetry['decline_rate_c_per_day']:.3f}C/d, "
        f"pre7d_ssta={telemetry['pre_onset_7d_ssta_c']:.2f}C{ratio_suffix}\n"
        f"Return ONLY a valid JSON object."
    )


def format_target_json(target: Dict[str, object]) -> str:
    return json.dumps(target, separators=(",", ":"))


def build_few_shot_messages(
    examples: List[Dict[str, object]],
    telemetry: Dict[str, object],
    include_onset_decline_ratio: bool = False,
) -> List[Dict[str, str]]:
    """Build chat messages for Zero-shot (examples=[]) or Few-shot evaluation."""
    messages = [{"role": "system", "content": get_system_prompt(include_onset_decline_ratio)}]
    for ex in examples:
        messages.append(
            {
                "role": "user",
                "content": format_user_prompt(
                    ex["telemetry"],
                    include_onset_decline_ratio=include_onset_decline_ratio,
                ),
            }
        )
        messages.append({"role": "assistant", "content": format_target_json(ex["target"])})
    messages.append(
        {
            "role": "user",
            "content": format_user_prompt(
                telemetry,
                include_onset_decline_ratio=include_onset_decline_ratio,
            ),
        }
    )
    return messages
