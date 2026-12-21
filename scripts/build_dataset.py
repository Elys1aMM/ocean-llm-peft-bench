"""Build chronological MHW scientific diagnostic JSONL splits from NOAA OISST v2.1."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import yaml

from ocean_peft.dataset_builder import build_datasets_from_netcdf


def main() -> None:
    parser = argparse.ArgumentParser(description="Build MHW diagnostic JSONL splits.")
    parser.add_argument(
        "--nc",
        type=Path,
        default=Path(__file__).resolve().parents[2]
        / "mhw-forecast-bench"
        / "data"
        / "raw"
        / "oisst_scs_2002_2024.nc",
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "configs" / "qwen25_lora_ablation.yaml",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "data",
    )
    args = parser.parse_args()

    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    ds_cfg = cfg["dataset"]

    stats = build_datasets_from_netcdf(
        nc_path=args.nc,
        out_dir=args.out_dir,
        train_size=int(ds_cfg["train_size"]),
        val_size=int(ds_cfg["val_size"]),
        test_size=int(ds_cfg["test_size"]),
        seed=int(ds_cfg["seed"]),
        max_per_episode=int(ds_cfg.get("max_per_episode", 3)),
    )
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
