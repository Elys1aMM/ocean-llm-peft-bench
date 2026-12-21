"""Unit tests for synthetic Hobday event extraction, episode grouping, and sampling."""

from __future__ import annotations

from collections import Counter
import json
from pathlib import Path

import numpy as np
import pandas as pd

from ocean_peft.dataset_builder import (
    assign_regional_episodes,
    episode_stratified_sample,
    extract_cell_events,
    stratified_sample,
)
from ocean_peft.schema import build_diagnostic_target, classify_season, classify_subregion

REPO_ROOT = Path(__file__).resolve().parents[1]


def _make_synthetic_event(uid: str, lat: float, lon: float, start: str, end: str, cat_ratio: float) -> dict:
    tel = {
        "event_uid": uid,
        "lat_deg": lat,
        "lon_deg": lon,
        "subregion": classify_subregion(lat),
        "start_date": start,
        "end_date": end,
        "peak_date": start,
        "season": classify_season(int(start.split("-")[1])),
        "duration_days": (pd.Timestamp(end) - pd.Timestamp(start)).days + 1,
        "intensity_max_c": 1.8,
        "intensity_mean_c": 1.2,
        "intensity_cumulative_c_days": 10.0,
        "category_ratio": cat_ratio,
        "pre_onset_7d_ssta_c": 0.3,
        "onset_rate_c_per_day": 0.08,
        "decline_rate_c_per_day": 0.05,
    }
    return {"telemetry": tel, "target": build_diagnostic_target(tel)}


def test_extract_cell_events_and_stratified_sample():
    dates = pd.date_range("2022-01-01", periods=80, freq="D")
    t_clim = np.full(80, 26.0, dtype=np.float32)
    t_thresh = np.full(80, 27.0, dtype=np.float32)
    sst = np.full(80, 26.2, dtype=np.float32)

    # Event 1: Moderate (ratio = 1.5)
    sst[5:13] = 27.5
    # Event 2: Strong (ratio = 2.4)
    sst[25:35] = 28.4
    # Event 3: Severe (ratio = 3.3)
    sst[50:62] = 29.3

    recs = extract_cell_events(dates, sst, t_clim, t_thresh, lat=15.125, lon=114.125)
    assert [r["target"]["hobday_category"] for r in recs] == ["Moderate", "Strong", "Severe"]

    # Stratified sample must preserve rare Severe event when subsampling
    sub = stratified_sample(recs, n_target=2, seed=42)
    assert len(sub) == 2
    assert any(r["target"]["hobday_category"] == "Severe" for r in sub)


def test_assign_regional_episodes_and_cap():
    recs = [
        _make_synthetic_event("E1", 15.125, 114.125, "2022-06-01", "2022-06-10", 1.5),
        # 8-neighbor and overlapping within gap <= 2d -> same episode as E1
        _make_synthetic_event("E2", 16.125, 115.125, "2022-06-12", "2022-06-20", 1.6),
        # 8-neighbor chained off E2 -> still same episode
        _make_synthetic_event("E3", 17.125, 115.125, "2022-06-18", "2022-06-28", 1.7),
        # Spatially distant -> separate episode
        _make_synthetic_event("E4", 10.125, 111.125, "2022-06-05", "2022-06-15", 2.2),
        # Temporally separated (> 2d gap) -> separate episode
        _make_synthetic_event("E5", 15.125, 114.125, "2022-07-05", "2022-07-12", 1.4),
    ]
    meta = assign_regional_episodes(recs, max_gap_days=2, grid_step_deg=1.0)
    ep_map = {r["telemetry"]["event_uid"]: r["telemetry"]["episode_id"] for r in recs}

    assert ep_map["E1"] == ep_map["E2"] == ep_map["E3"]
    assert ep_map["E4"] != ep_map["E1"]
    assert ep_map["E5"] != ep_map["E1"]
    assert ep_map["E4"] != ep_map["E5"]
    assert len(meta) == 3

    sampled = episode_stratified_sample(recs, n_target=4, max_per_episode=2, seed=42)
    counts = Counter(r["telemetry"]["episode_id"] for r in sampled)
    assert len(sampled) == 4
    assert max(counts.values()) <= 2


def test_committed_splits_episode_disjoint_and_capped():
    split_eps = {}
    for split in ("train", "val", "test"):
        path = REPO_ROOT / "data" / f"mhw_diagnostics_{split}.jsonl"
        rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
        assert all("episode_id" in r["telemetry"] for r in rows)
        counts = Counter(str(r["telemetry"]["episode_id"]) for r in rows)
        assert max(counts.values()) <= 3
        split_eps[split] = set(counts.keys())

    assert split_eps["train"].isdisjoint(split_eps["val"])
    assert split_eps["train"].isdisjoint(split_eps["test"])
    assert split_eps["val"].isdisjoint(split_eps["test"])
