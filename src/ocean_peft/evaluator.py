"""JSON extraction and deterministic evaluation metrics for MHW diagnostics."""

from __future__ import annotations

import json
import re
from typing import Dict, List, Optional, Tuple

import numpy as np

from ocean_peft.schema import REQUIRED_KEYS

_FENCE_RE = re.compile(r"```(?:json)?\s*(\{.*?\})\s*```", re.DOTALL)
_BRACE_RE = re.compile(r"\{.*\}", re.DOTALL)

CONFUSION_LABELS = ["Moderate", "Strong", "Severe"]


def extract_json_object(text: str) -> Optional[dict]:
    """Extract and parse the first valid JSON dictionary from model output."""
    if not text:
        return None
    cleaned = text.strip()
    try:
        obj = json.loads(cleaned)
        if isinstance(obj, dict):
            return obj
    except Exception:
        pass

    for pattern in (_FENCE_RE, _BRACE_RE):
        m = pattern.search(cleaned)
        if m:
            candidate = m.group(1) if m.lastindex else m.group(0)
            try:
                obj = json.loads(candidate)
                if isinstance(obj, dict):
                    return obj
            except Exception:
                continue
    return None


def _macro_weighted_f1(y_true: List[str], y_pred: List[Optional[str]], labels: List[str]) -> Tuple[float, float]:
    f1s = []
    supports = []
    for lbl in labels:
        tp = sum(1 for t, p in zip(y_true, y_pred) if t == lbl and p == lbl)
        fp = sum(1 for t, p in zip(y_true, y_pred) if t != lbl and p == lbl)
        fn = sum(1 for t, p in zip(y_true, y_pred) if t == lbl and p != lbl)
        sup = sum(1 for t in y_true if t == lbl)
        if sup == 0:
            continue
        f1 = (2 * tp) / (2 * tp + fp + fn) if (2 * tp + fp + fn) > 0 else 0.0
        f1s.append(f1)
        supports.append(sup)
    if not f1s:
        return 0.0, 0.0
    macro = float(np.mean(f1s))
    weighted = float(np.average(f1s, weights=supports))
    return macro, weighted


def _is_template_slot_match(summary: object, tel: Dict[str, object], tgt: Dict[str, object]) -> bool:
    """Verify fixed-template numeric and label slot copying in `diagnostic_summary`.

    Note: this checks deterministic slot fidelity rather than open-ended physical reasoning.
    """
    if not isinstance(summary, str) or not summary.strip():
        return False
    low = summary.lower()
    dur_ok = str(tel["duration_days"]) in summary
    cat_ok = str(tgt["hobday_category"]).lower() in low

    imax = float(tel["intensity_max_c"])
    imax_ok = (f"{imax:.2f}" in summary) or (f"{imax:.1f}" in summary)

    rat = float(tel["category_ratio"])
    rat_ok = (f"{rat:.2f}" in summary) or (f"{rat:.1f}" in summary)

    return dur_ok and cat_ok and imax_ok and rat_ok


_is_summary_factual = _is_template_slot_match


def evaluate_predictions(
    telemetries: List[Dict[str, object]],
    targets: List[Dict[str, object]],
    raw_outputs: List[str],
) -> Dict[str, object]:
    """Compute structural formatting, 5-field rule classification, and template slot metrics."""
    n = len(targets)
    if n == 0 or len(raw_outputs) != n or len(telemetries) != n:
        raise ValueError(f"Mismatched lengths: tel={len(telemetries)}, tgt={n}, out={len(raw_outputs)}")

    valid_json_count = 0
    cat_hits = 0
    tier_hits = 0
    pers_hits = 0
    asym_hits = 0
    risk_hits = 0
    all_class_hits = 0
    summary_slot_hits = 0

    y_true_cats: List[str] = []
    y_pred_cats: List[Optional[str]] = []
    y_true_asyms: List[str] = []
    y_pred_asyms: List[Optional[str]] = []

    conf_mat = np.zeros((len(CONFUSION_LABELS), len(CONFUSION_LABELS)), dtype=int)
    lbl_to_idx = {lbl: idx for idx, lbl in enumerate(CONFUSION_LABELS)}

    parsed_list: List[Optional[dict]] = []
    for tel, tgt, raw in zip(telemetries, targets, raw_outputs):
        parsed = extract_json_object(raw)
        parsed_list.append(parsed)
        has_all_keys = parsed is not None and all(k in parsed for k in REQUIRED_KEYS)
        if has_all_keys:
            valid_json_count += 1

        true_cat = str(tgt["hobday_category"])
        true_asym = str(tgt["asymmetry_profile"])
        y_true_cats.append(true_cat)
        y_true_asyms.append(true_asym)

        if parsed is None:
            y_pred_cats.append(None)
            y_pred_asyms.append(None)
            continue

        pred_cat = str(parsed.get("hobday_category", "")).strip()
        pred_tier = str(parsed.get("severity_tier", "")).strip()
        pred_pers = str(parsed.get("persistence_class", "")).strip()
        pred_asym = str(parsed.get("asymmetry_profile", "")).strip()
        pred_risk = str(parsed.get("operational_risk", "")).strip()
        y_pred_cats.append(pred_cat)
        y_pred_asyms.append(pred_asym)

        c_ok = pred_cat == true_cat
        t_ok = pred_tier == str(tgt["severity_tier"])
        p_ok = pred_pers == str(tgt["persistence_class"])
        a_ok = pred_asym == true_asym
        r_ok = pred_risk == str(tgt["operational_risk"])

        cat_hits += int(c_ok)
        tier_hits += int(t_ok)
        pers_hits += int(p_ok)
        asym_hits += int(a_ok)
        risk_hits += int(r_ok)
        if c_ok and t_ok and p_ok and a_ok and r_ok:
            all_class_hits += 1

        if true_cat in lbl_to_idx and pred_cat in lbl_to_idx:
            conf_mat[lbl_to_idx[true_cat], lbl_to_idx[pred_cat]] += 1

        if _is_template_slot_match(parsed.get("diagnostic_summary"), tel, tgt):
            summary_slot_hits += 1

    cat_labels = sorted(set(y_true_cats))
    macro_f1, weighted_f1 = _macro_weighted_f1(y_true_cats, y_pred_cats, cat_labels)
    asym_labels = sorted(set(y_true_asyms))
    asym_macro_f1, _ = _macro_weighted_f1(y_true_asyms, y_pred_asyms, asym_labels)

    cat_acc = float(cat_hits / n)
    tier_acc = float(tier_hits / n)
    pers_acc = float(pers_hits / n)
    asym_acc = float(asym_hits / n)
    risk_acc = float(risk_hits / n)
    classification_mean_acc = float(np.mean([cat_acc, tier_acc, pers_acc, asym_acc, risk_acc]))
    template_slot_acc = float(summary_slot_hits / n)

    return {
        "n_samples": n,
        "json_valid_rate": float(valid_json_count / n),
        "category_acc": cat_acc,
        "category_macro_f1": macro_f1,
        "category_weighted_f1": weighted_f1,
        "tier_acc": tier_acc,
        "persistence_acc": pers_acc,
        "asymmetry_acc": asym_acc,
        "asymmetry_macro_f1": asym_macro_f1,
        "risk_acc": risk_acc,
        "classification_mean_acc": classification_mean_acc,
        "all_class_exact": float(all_class_hits / n),
        "summary_template_slot_acc": template_slot_acc,
        "summary_factuality": template_slot_acc,
        "confusion_labels": CONFUSION_LABELS,
        "confusion_matrix": conf_mat.tolist(),
        "parsed_predictions": parsed_list,
    }
