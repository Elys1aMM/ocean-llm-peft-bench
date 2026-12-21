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


def assign_regional_episodes(
    records: List[Dict[str, object]],
    max_gap_days: int = 2,
    grid_step_deg: float = 1.0,
) -> Dict[str, Dict[str, object]]:
    """Cluster 8-neighbor overlapping cell events into regional MHW episodes via Union-Find.

    Assigns `rec["telemetry"]["episode_id"]` in place (`EP_0001`, ...) sorted deterministically
    by `(min_start_date, max_end_date, min_event_uid)` and returns per-episode metadata.
    """
    n = len(records)
    if n == 0:
        return {}

    parent = list(range(n))

    def _find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def _union(a: int, b: int) -> None:
        ra, rb = _find(a), _find(b)
        if ra != rb:
            parent[ra] = rb

    tol = 1.01 * float(grid_step_deg)
    starts = [pd.Timestamp(str(r["telemetry"]["start_date"])).toordinal() for r in records]
    ends = [pd.Timestamp(str(r["telemetry"]["end_date"])).toordinal() for r in records]
    lats = [float(r["telemetry"]["lat_deg"]) for r in records]
    lons = [float(r["telemetry"]["lon_deg"]) for r in records]

    # Spatial bucket by rounded grid index to avoid O(N^2) comparisons across the whole basin.
    by_cell: Dict[Tuple[int, int], List[int]] = {}
    for i in range(n):
        gr = int(round(lats[i] / grid_step_deg))
        gc = int(round(lons[i] / grid_step_deg))
        by_cell.setdefault((gr, gc), []).append(i)

    for (gr, gc), idxs in by_cell.items():
        for dr in (-1, 0, 1):
            for dc in (-1, 0, 1):
                nbrs = by_cell.get((gr + dr, gc + dc))
                if not nbrs:
                    continue
                for i in idxs:
                    si, ei = starts[i], ends[i]
                    li, loi = lats[i], lons[i]
                    for j in nbrs:
                        if j <= i:
                            continue
                        if abs(li - lats[j]) <= tol and abs(loi - lons[j]) <= tol:
                            if starts[j] <= ei + max_gap_days and si <= ends[j] + max_gap_days:
                                _union(i, j)

    comps: Dict[int, List[int]] = {}
    for i in range(n):
        comps.setdefault(_find(i), []).append(i)

    ordered_comps = []
    for idxs in comps.values():
        min_start = min(str(records[i]["telemetry"]["start_date"]) for i in idxs)
        max_end = max(str(records[i]["telemetry"]["end_date"]) for i in idxs)
        min_uid = min(str(records[i]["telemetry"]["event_uid"]) for i in idxs)
        ordered_comps.append((min_start, max_end, min_uid, idxs))
    ordered_comps.sort()

    episode_meta: Dict[str, Dict[str, object]] = {}
    for ep_idx, (min_start, max_end, _, idxs) in enumerate(ordered_comps, start=1):
        ep_id = f"EP_{ep_idx:04d}"
        for i in idxs:
            records[i]["telemetry"]["episode_id"] = ep_id
        episode_meta[ep_id] = {
            "start_date": min_start,
            "end_date": max_end,
            "n_cells": len(idxs),
        }
    return episode_meta


def episode_stratified_sample(
    records: List[Dict[str, object]],
    n_target: int,
    max_per_episode: int = 3,
    seed: int = 42,
) -> List[Dict[str, object]]:
    """Round-robin episode-capped stratified sampler preserving rare classes & diversity."""
    if n_target <= 0 or not records:
        return []
    rng = np.random.default_rng(seed)
    ep_counts: Counter = Counter()
    selected: List[Dict[str, object]] = []
    used_uids: set[str] = set()

    def _pick_from_pool(pool: List[Dict[str, object]], quota: int) -> int:
        if quota <= 0 or not pool:
            return 0
        by_ep: Dict[str, List[Dict[str, object]]] = {}
        for rec in pool:
            uid = str(rec["telemetry"]["event_uid"])
            if uid in used_uids:
                continue
            ep_id = str(rec["telemetry"]["episode_id"])
            by_ep.setdefault(ep_id, []).append(rec)
        for lst in by_ep.values():
            rng.shuffle(lst)
        ep_keys = list(by_ep.keys())
        rng.shuffle(ep_keys)

        picked = 0
        while picked < quota:
            ep_keys.sort(key=lambda k: ep_counts[k])
            progressed = False
            for k in ep_keys:
                if picked >= quota:
                    break
                if ep_counts[k] >= max_per_episode:
                    continue
                if by_ep[k]:
                    rec = by_ep[k].pop()
                    selected.append(rec)
                    used_uids.add(str(rec["telemetry"]["event_uid"]))
                    ep_counts[k] += 1
                    picked += 1
                    progressed = True
            if not progressed:
                break
        return picked

    # 1. Rare categories (Extreme, Severe) first
    rares = [r for r in records if r["target"]["hobday_category"] in ("Extreme", "Severe")]
    _pick_from_pool(rares, min(len(rares), max(0, n_target - len(selected))))

    # 2. Prolonged persistence floor (~12% of target)
    prolonged_pool = [r for r in records if r["target"]["persistence_class"] == "Prolonged"]
    _pick_from_pool(prolonged_pool, min(int(round(0.12 * n_target)), max(0, n_target - len(selected))))

    # 3. Elevated operational risk (Moderate + Extended) floor (~15% of target)
    elevated_pool = [r for r in records if r["target"]["operational_risk"] == "Elevated"]
    _pick_from_pool(elevated_pool, min(int(round(0.15 * n_target)), max(0, n_target - len(selected))))

    # 4. Balance Strong up to ~45% of n_target total
    cur_strong = sum(1 for r in selected if r["target"]["hobday_category"] == "Strong")
    str_target = max(0, int(round(0.45 * n_target)) - cur_strong)
    str_pool = [r for r in records if r["target"]["hobday_category"] == "Strong"]
    _pick_from_pool(str_pool, min(str_target, max(0, n_target - len(selected))))

    # 5. Fill remaining with Moderate across under-sampled episodes
    mod_pool = [r for r in records if r["target"]["hobday_category"] == "Moderate"]
    _pick_from_pool(mod_pool, max(0, n_target - len(selected)))

    # 6. Fallback from any remaining eligible events if still short
    if len(selected) < n_target:
        _pick_from_pool(records, n_target - len(selected))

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
    max_per_episode: int = 3,
) -> dict:
    """Extract episode-grouped chronological train/val/test JSONL diagnostics from NOAA OISST v2.1."""
    with xr.open_dataset(nc_path) as ds:
        dates = pd.DatetimeIndex(pd.to_datetime(ds["time"].values).normalize())
        lats = ds["latitude"].values.astype(np.float32)
        lons = ds["longitude"].values.astype(np.float32)
        sst = ds["sst"].values.astype(np.float32)
        ocean_mask = ds["ocean_mask"].values.astype(bool)

    t_clim, t_thresh = compute_hobday_grid(dates, sst, clim_start="2002-01-01", clim_end="2017-12-31")

    all_recs: List[Dict[str, object]] = []
    for r in range(len(lats)):
        for c in range(len(lons)):
            if not ocean_mask[r, c]:
                continue
            cell_recs = extract_cell_events(
                dates, sst[:, r, c], t_clim[:, r, c], t_thresh[:, r, c], float(lats[r]), float(lons[c])
            )
            all_recs.extend(cell_recs)

    episode_meta = assign_regional_episodes(all_recs, max_gap_days=2, grid_step_deg=1.0)

    train_all: List[Dict[str, object]] = []
    val_all: List[Dict[str, object]] = []
    test_all: List[Dict[str, object]] = []
    boundary_all: List[Dict[str, object]] = []
    ep_counts_raw = {"train": 0, "val": 0, "test": 0, "boundary_excluded": 0}

    recs_by_ep: Dict[str, List[Dict[str, object]]] = {}
    for rec in all_recs:
        ep_id = str(rec["telemetry"]["episode_id"])
        recs_by_ep.setdefault(ep_id, []).append(rec)

    for ep_id, meta in episode_meta.items():
        ep_start = str(meta["start_date"])
        ep_end = str(meta["end_date"])
        ep_recs = recs_by_ep[ep_id]
        if ep_end <= "2017-12-31":
            train_all.extend(ep_recs)
            ep_counts_raw["train"] += 1
        elif ep_start >= "2018-01-01" and ep_end <= "2020-12-31":
            val_all.extend(ep_recs)
            ep_counts_raw["val"] += 1
        elif ep_start >= "2021-01-01":
            test_all.extend(ep_recs)
            ep_counts_raw["test"] += 1
        else:
            boundary_all.extend(ep_recs)
            ep_counts_raw["boundary_excluded"] += 1

    train_sampled = episode_stratified_sample(
        train_all, train_size, max_per_episode=max_per_episode, seed=seed
    )
    val_sampled = episode_stratified_sample(
        val_all, val_size, max_per_episode=max_per_episode, seed=seed + 1
    )
    test_sampled = episode_stratified_sample(
        test_all, test_size, max_per_episode=max_per_episode, seed=seed + 2
    )

    tr_eps = {str(r["telemetry"]["episode_id"]) for r in train_sampled}
    va_eps = {str(r["telemetry"]["episode_id"]) for r in val_sampled}
    te_eps = {str(r["telemetry"]["episode_id"]) for r in test_sampled}
    assert tr_eps.isdisjoint(va_eps), "Episode leakage between train and val!"
    assert tr_eps.isdisjoint(te_eps), "Episode leakage between train and test!"
    assert va_eps.isdisjoint(te_eps), "Episode leakage between val and test!"

    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    for split_name, rows in [("train", train_sampled), ("val", val_sampled), ("test", test_sampled)]:
        with open(out_path / f"mhw_diagnostics_{split_name}.jsonl", "w", encoding="utf-8") as f:
            for row in rows:
                f.write(json.dumps(row) + "\n")

    def _dist(rows: List[Dict[str, object]], field: str) -> dict:
        return dict(Counter(str(r["target"][field]) for r in rows))

    def _max_per_ep(rows: List[Dict[str, object]]) -> int:
        if not rows:
            return 0
        return int(max(Counter(str(r["telemetry"]["episode_id"]) for r in rows).values()))

    stats = {
        "source_nc": _portable_source_path(nc_path),
        "splitting_protocol": "spatiotemporal_episode_grouped",
        "max_per_episode": int(max_per_episode),
        "raw_event_counts": {
            "train": len(train_all),
            "val": len(val_all),
            "test": len(test_all),
            "boundary_excluded": len(boundary_all),
        },
        "raw_episode_counts": ep_counts_raw,
        "sampled_counts": {
            "train": len(train_sampled),
            "val": len(val_sampled),
            "test": len(test_sampled),
        },
        "sampled_unique_episodes": {
            "train": len(tr_eps),
            "val": len(va_eps),
            "test": len(te_eps),
        },
        "max_cells_per_sampled_episode": {
            "train": _max_per_ep(train_sampled),
            "val": _max_per_ep(val_sampled),
            "test": _max_per_ep(test_sampled),
        },
        "category_distribution": {
            "train": _dist(train_sampled, "hobday_category"),
            "val": _dist(val_sampled, "hobday_category"),
            "test": _dist(test_sampled, "hobday_category"),
        },
        "persistence_distribution": {
            "train": _dist(train_sampled, "persistence_class"),
            "val": _dist(val_sampled, "persistence_class"),
            "test": _dist(test_sampled, "persistence_class"),
        },
        "asymmetry_distribution": {
            "train": _dist(train_sampled, "asymmetry_profile"),
            "val": _dist(val_sampled, "asymmetry_profile"),
            "test": _dist(test_sampled, "asymmetry_profile"),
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
