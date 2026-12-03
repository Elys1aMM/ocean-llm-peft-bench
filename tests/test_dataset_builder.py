"""Unit tests for synthetic Hobday event extraction and stratified sampling."""

from __future__ import annotations

import numpy as np
import pandas as pd

from ocean_peft.dataset_builder import extract_cell_events, stratified_sample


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
