"""Tests ensuring dataset metadata never leaks host-specific absolute paths."""

from __future__ import annotations

import json
from pathlib import Path

from ocean_peft.dataset_builder import _portable_source_path


REPO_ROOT = Path(__file__).resolve().parents[1]


def test_portable_source_path_inside_repo() -> None:
    target = REPO_ROOT / "data" / "oisst_scs_2002_2024.nc"
    assert _portable_source_path(target, base_dir=REPO_ROOT) == "data/oisst_scs_2002_2024.nc"


def test_portable_source_path_outside_repo_falls_back_to_name() -> None:
    external = Path("/Users/someone/other_repo/data/raw/oisst_scs_2002_2024.nc")
    assert _portable_source_path(external, base_dir=REPO_ROOT) == "oisst_scs_2002_2024.nc"


def test_dataset_stats_has_no_local_paths() -> None:
    stats_path = REPO_ROOT / "data" / "dataset_stats.json"
    payload = json.loads(stats_path.read_text(encoding="utf-8"))
    source_nc = payload["source_nc"]
    assert not source_nc.startswith("/")
    assert "/Users/" not in source_nc
