"""Build leak-free chronological MHW diagnostic JSONL splits from NOAA OISST v2.1."""

from __future__ import annotations

from collections import Counter
import json
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import xarray as xr

from ocean_peft.schema import build_diagnostic_target, classify_season, classify_subregion


def _dates_to_doy366(dates: pd.DatetimeIndex) -> np.ndarray:
    doy = dates.day_of_year.to_numpy().copy()
    is_leap = dates.is_leap_year
    doy[(~is_leap) & (doy >= 60)] += 1
    return doy


def _circular_moving_average(arr: np.ndarray, window: int) -> np.ndarray:
    if window <= 1:
        return arr.copy()
    half = window // 2
    n = arr.shape[0]
    padded = np.concatenate([arr[n - half :], arr, arr[:half]], axis=0)
    out = np.empty_like(arr, dtype=np.float64)
    for idx in range(n):
        out[idx] = np.nanmean(padded[idx : idx + 2 * half + 1], axis=0)
    return out


def compute_hobday_grid(
    dates: pd.DatetimeIndex,
    sst: np.ndarray,
    clim_start: str = "2002-01-01",
    clim_end: str = "2017-12-31",
    window_half_width: int = 5,
    smooth_window: int = 31,
    percentile: float = 90.0,
) -> Tuple[np.ndarray, np.ndarray]:
    """Compute Hobday et al. (2016) 3D `(T, H, W)` climatology and 90th-percentile threshold."""
    sst_flat = sst.reshape(sst.shape[0], -1).astype(np.float64)
    n_total, n_cells = sst_flat.shape
    clim_mask = (dates >= pd.Timestamp(clim_start)) & (dates <= pd.Timestamp(clim_end))
    doy366_all = _dates_to_doy366(dates)

    nonleap_doys = np.array([d for d in range(1, 367) if d != 60], dtype=int)
    doy_to_365 = {int(d): i for i, d in enumerate(nonleap_doys)}

    clim_sst = sst_flat[clim_mask]
    clim_doy366 = doy366_all[clim_mask]
    valid_cells = ~np.all(np.isnan(clim_sst), axis=0)

    nonleap_mask = clim_doy366 != 60
    pool_sst = clim_sst[nonleap_mask][:, valid_cells]
    pool_idx365 = np.array([doy_to_365[int(d)] for d in clim_doy366[nonleap_mask]], dtype=int)

    raw_clim_365 = np.full((365, n_cells), np.nan, dtype=np.float64)
    raw_thresh_365 = np.full((365, n_cells), np.nan, dtype=np.float64)
    for d_idx in range(365):
        dist = np.abs(pool_idx365 - d_idx)
        circ_dist = np.minimum(dist, 365 - dist)
        sample = pool_sst[circ_dist <= window_half_width]
        raw_clim_365[d_idx, valid_cells] = np.nanmean(sample, axis=0)
        raw_thresh_365[d_idx, valid_cells] = np.nanpercentile(sample, percentile, axis=0)

    smooth_clim_365 = np.full((365, n_cells), np.nan, dtype=np.float64)
    smooth_thresh_365 = np.full((365, n_cells), np.nan, dtype=np.float64)
    smooth_clim_365[:, valid_cells] = _circular_moving_average(raw_clim_365[:, valid_cells], smooth_window)
    smooth_thresh_365[:, valid_cells] = _circular_moving_average(raw_thresh_365[:, valid_cells], smooth_window)

    t_clim_doy = np.full((366, n_cells), np.nan, dtype=np.float64)
    t_thresh_doy = np.full((366, n_cells), np.nan, dtype=np.float64)
    t_clim_doy[nonleap_doys - 1] = smooth_clim_365
    t_thresh_doy[nonleap_doys - 1] = smooth_thresh_365
    t_clim_doy[59] = 0.5 * (t_clim_doy[58] + t_clim_doy[60])
    t_thresh_doy[59] = 0.5 * (t_thresh_doy[58] + t_thresh_doy[60])

    t_clim = t_clim_doy[doy366_all - 1].reshape(n_total, *sst.shape[1:]).astype(np.float32)
    t_thresh = t_thresh_doy[doy366_all - 1].reshape(n_total, *sst.shape[1:]).astype(np.float32)
    return t_clim, t_thresh


def extract_cell_events(
    dates: pd.DatetimeIndex,
    sst_1d: np.ndarray,
    t_clim_1d: np.ndarray,
    t_thresh_1d: np.ndarray,
    lat: float,
    lon: float,
    min_duration: int = 5,
    max_gap: int = 2,
) -> List[Dict[str, object]]:
    """Extract MHW telemetry + deterministic diagnostic target dicts for one ocean cell."""
    exceed = np.isfinite(sst_1d) & np.isfinite(t_thresh_1d) & (sst_1d > t_thresh_1d)
    n = len(exceed)
    raw_runs: List[Tuple[int, int]] = []
    i = 0
    while i < n:
        if exceed[i]:
            s = i
            while i + 1 < n and exceed[i + 1]:
                i += 1
            if (i - s + 1) >= min_duration:
                raw_runs.append((s, i))
        i += 1

    merged: List[Tuple[int, int]] = []
    for s, e in raw_runs:
        if merged and (s - merged[-1][1] - 1) <= max_gap:
            merged[-1] = (merged[-1][0], e)
        else:
            merged.append((s, e))

    records: List[Dict[str, object]] = []
    ssta_1d = sst_1d - t_clim_1d
    thresh_anom_1d = t_thresh_1d - t_clim_1d
    for idx, (s, e) in enumerate(merged, start=1):
        anom_seg = ssta_1d[s : e + 1]
        thresh_seg = thresh_anom_1d[s : e + 1]
        peak_rel = int(np.argmax(anom_seg))
        peak_idx = s + peak_rel

        pre_start = max(0, s - 7)
        pre_ssta = float(np.mean(ssta_1d[pre_start:s])) if s > 0 else float(anom_seg[0])

        onset_days = max(1, peak_idx - s)
        decline_days = max(1, e - peak_idx)
        onset_rate = max(0.01, float((anom_seg[peak_rel] - anom_seg[0]) / onset_days))
        decline_rate = max(0.01, float((anom_seg[peak_rel] - anom_seg[-1]) / decline_days))

        i_max = float(np.max(anom_seg))
        i_mean = float(np.mean(anom_seg))
        i_cum = float(np.sum(anom_seg))
        cat_ratio = float(np.max(anom_seg / np.maximum(thresh_seg, 1e-6)))

        peak_ts = dates[peak_idx]
        telemetry = {
            "event_uid": f"SCS_{lat:.2f}_{lon:.2f}_{dates[s].strftime('%Y%m%d')}_{idx}",
            "lat_deg": round(float(lat), 3),
            "lon_deg": round(float(lon), 3),
            "subregion": classify_subregion(float(lat)),
            "start_date": dates[s].strftime("%Y-%m-%d"),
            "end_date": dates[e].strftime("%Y-%m-%d"),
            "peak_date": peak_ts.strftime("%Y-%m-%d"),
            "season": classify_season(int(peak_ts.month)),
            "duration_days": int(e - s + 1),
            "intensity_max_c": round(i_max, 2),
            "intensity_mean_c": round(i_mean, 2),
            "intensity_cumulative_c_days": round(i_cum, 2),
            "category_ratio": round(cat_ratio, 2),
            "pre_onset_7d_ssta_c": round(pre_ssta, 2),
            "onset_rate_c_per_day": round(onset_rate, 3),
            "decline_rate_c_per_day": round(decline_rate, 3),
        }
        target = build_diagnostic_target(telemetry)
        records.append({"telemetry": telemetry, "target": target})
    return records


def stratified_sample(
    records: List[Dict[str, object]],
    n_target: int,
    seed: int = 42,
) -> List[Dict[str, object]]:
    """Stratified sampling keeping all rare Severe/Extreme events and balancing Moderate/Strong (~48%/48%)."""
    if len(records) <= n_target:
        return list(records)

    rng = np.random.default_rng(seed)
    by_cat: Dict[str, List[Dict[str, object]]] = {}
    for rec in records:
        cat = str(rec["target"]["hobday_category"])
        by_cat.setdefault(cat, []).append(rec)

    selected: List[Dict[str, object]] = []
    for rare in ("Extreme", "Severe"):
        selected.extend(by_cat.get(rare, []))

    remaining = max(0, n_target - len(selected))
    mod_pool = list(by_cat.get("Moderate", []))
    str_pool = list(by_cat.get("Strong", []))
    rng.shuffle(mod_pool)
    rng.shuffle(str_pool)

    n_strong = min(len(str_pool), int(round(0.48 * n_target)), remaining)
    n_mod = min(len(mod_pool), remaining - n_strong)
    if n_mod + n_strong < remaining:
        n_strong = min(len(str_pool), remaining - n_mod)

    selected.extend(str_pool[:n_strong])
    selected.extend(mod_pool[:n_mod])
    rng.shuffle(selected)
    return selected[:n_target]


def _portable_source_path(nc_path: str | Path, base_dir: Path | None = None) -> str:
    """Return a repo-relative POSIX path when inside the repo, else the bare filename."""
    p = Path(nc_path)
    if not p.is_absolute():
        return p.as_posix()
    resolved = p.resolve()
    roots: list[Path] = []
    if base_dir is not None:
        roots.append(base_dir)
    roots.extend([Path.cwd(), Path(__file__).resolve().parents[2]])
    for root in roots:
        try:
            return resolved.relative_to(root.resolve()).as_posix()
        except ValueError:
            continue
    return p.name


def build_datasets_from_netcdf(
    nc_path: str | Path,
    out_dir: str | Path,
    train_size: int = 240,
    val_size: int = 60,
    test_size: int = 100,
    seed: int = 42,
) -> dict:
    """Extract chronological train/val/test JSONL diagnostics from NOAA OISST v2.1 cube."""
    with xr.open_dataset(nc_path) as ds:
        dates = pd.DatetimeIndex(pd.to_datetime(ds["time"].values).normalize())
        lats = ds["latitude"].values.astype(np.float32)
        lons = ds["longitude"].values.astype(np.float32)
        sst = ds["sst"].values.astype(np.float32)
        ocean_mask = ds["ocean_mask"].values.astype(bool)

    t_clim, t_thresh = compute_hobday_grid(dates, sst, clim_start="2002-01-01", clim_end="2017-12-31")

    train_all: List[Dict[str, object]] = []
    val_all: List[Dict[str, object]] = []
    test_all: List[Dict[str, object]] = []

    for r in range(len(lats)):
        for c in range(len(lons)):
            if not ocean_mask[r, c]:
                continue
            cell_recs = extract_cell_events(
                dates, sst[:, r, c], t_clim[:, r, c], t_thresh[:, r, c], float(lats[r]), float(lons[c])
            )
            for rec in cell_recs:
                s_d = rec["telemetry"]["start_date"]
                e_d = rec["telemetry"]["end_date"]
                if e_d <= "2017-12-31":
                    train_all.append(rec)
                elif s_d >= "2018-01-01" and e_d <= "2020-12-31":
                    val_all.append(rec)
                elif s_d >= "2021-01-01":
                    test_all.append(rec)

    train_sampled = stratified_sample(train_all, train_size, seed=seed)
    val_sampled = stratified_sample(val_all, val_size, seed=seed + 1)
    test_sampled = stratified_sample(test_all, test_size, seed=seed + 2)

    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    for split_name, rows in [("train", train_sampled), ("val", val_sampled), ("test", test_sampled)]:
        with open(out_path / f"mhw_diagnostics_{split_name}.jsonl", "w", encoding="utf-8") as f:
            for row in rows:
                f.write(json.dumps(row) + "\n")

    def _dist(rows: List[Dict[str, object]], field: str) -> dict:
        return dict(Counter(str(r["target"][field]) for r in rows))

    stats = {
        "source_nc": _portable_source_path(nc_path),
        "raw_event_counts": {"train": len(train_all), "val": len(val_all), "test": len(test_all)},
        "sampled_counts": {"train": len(train_sampled), "val": len(val_sampled), "test": len(test_sampled)},
        "category_distribution": {
            "train": _dist(train_sampled, "hobday_category"),
            "val": _dist(val_sampled, "hobday_category"),
            "test": _dist(test_sampled, "hobday_category"),
        },
        "risk_distribution": {
            "train": _dist(train_sampled, "operational_risk"),
            "val": _dist(val_sampled, "operational_risk"),
            "test": _dist(test_sampled, "operational_risk"),
        },
    }
    with open(out_path / "dataset_stats.json", "w", encoding="utf-8") as f:
        json.dump(stats, f, indent=2)
    return stats
