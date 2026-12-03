# ocean-llm-peft-bench

[![CI](https://github.com/Elys1aMM/ocean-llm-peft-bench/actions/workflows/ci.yml/badge.svg)](https://github.com/Elys1aMM/ocean-llm-peft-bench/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-1f2937.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-1f2937.svg)](pyproject.toml)

A controlled **PEFT / LoRA rank ablation** benchmark (`Zero-Shot` vs. `3-Shot` vs. `LoRA r=4, 8, 16`) evaluating **Qwen2.5-0.5B-Instruct** on structured **Marine Heatwave (MHW) scientific diagnostics** derived from real **NOAA OISST v2.1** South China Sea observations (`2002–2024`).

> Companion repository to [`Elys1aMM/mhw-forecast-bench`](https://github.com/Elys1aMM/mhw-forecast-bench): while `mhw-forecast-bench` benchmarks continuous SST anomaly and MHW event forecasting, `ocean-llm-peft-bench` takes the real Hobday-detected South China Sea MHW events and benchmarks parameter-efficient adaptation of compact LLMs for multi-rule scientific classification and grounded diagnostic reporting.

---

## Task & Dataset Protocol

Using the **Hobday et al. (2016, 2018)** climatology (`2002–2017` baseline) across all `80` valid `1.0° × 1.0°` South China Sea ocean cells (`10.125°N–18.125°N`, `111.125°E–119.125°E`), **5,415** discrete grid-cell MHW events are extracted (`2,809` train `2002–2017` · `856` val `2018–2020` · `1,750` test `2021–2024`).

To prevent majority-class collapse and preserve rare Category III (`Severe`) events, stratified sampling constructs strict chronological splits committed under [`data/`](data/):
- **Train (`240` events, `2002–2017`)**: `121` Moderate, `115` Strong, `4` Severe (`98` Low, `22` Elevated, `99` High, `21` Critical)
- **Val (`60` events, `2018–2020`)**: `23` Moderate, `29` Strong, `8` Severe (`17` Low, `5` Elevated, `14` High, `24` Critical)
- **Test (`100` events, `2021–2024`)**: `45` Moderate, `48` Strong, `7` Severe (`28` Low, `14` Elevated, `30` High, `28` Critical)

Given structured physical event telemetry (subregion, season, dates, duration, `intensity_max_c`, `intensity_mean_c`, `intensity_cumulative_c_days`, `category_ratio`, onset/decline rates, pre-onset SSTA), the model must emit a valid 6-key JSON diagnostic object:
1. `hobday_category` (`Moderate` / `Strong` / `Severe` / `Extreme`)
2. `severity_tier` (`Category I`–`IV`)
3. `persistence_class` (`Short` `5–13d` / `Extended` `14–29d` / `Prolonged` `≥30d`)
4. `asymmetry_profile` (`Rapid-Onset / Slow-Decline` / `Slow-Onset / Rapid-Decline` / `Symmetric`)
5. `operational_risk` (`Low` / `Elevated` / `High` / `Critical`, composed jointly from `hobday_category` and `persistence_class`)
6. `diagnostic_summary` (one grounded scientific sentence citing duration, category, peak anomaly, and threshold multiple)

---

## Ablation Results (`Qwen/Qwen2.5-0.5B-Instruct`, Test `n = 100`)

All LoRA models adapt attention + MLP projections (`q_proj`, `k_proj`, `v_proj`, `o_proj`, `gate_proj`, `up_proj`, `down_proj`) with `lora_alpha = 2r`, `dropout = 0.05`, assistant-only cross-entropy loss masking (`max_seq_len = 576`, zero truncation), `epochs = 3`, `batch_size = 8`, `lr = 3e-4` on Apple M1 Max MPS (`bfloat16`). Best score per column is in **bold**.

| Condition | Trainable Params | % Params | Train Time | JSON Valid | Hobday Cat Acc | Cat Macro-F1 | Tier Acc | Persist Acc | Asym Acc | Risk Acc | All-Class Exact | Summary Factuality |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Zero-Shot** | 0 | 0.00% | — | 99.0% | 44.0% | 0.2037 | 0.0% | 41.0% | **59.0%** | 30.0% | 0.0% | 5.0% |
| **3-Shot** | 0 | 0.00% | — | **100.0%** | 45.0% | 0.2069 | 29.0% | 31.0% | 30.0% | 34.0% | 8.0% | 45.0% |
| **LoRA (`r=4`)** | 2,199,552 | 0.44% | 532.5s | **100.0%** | 99.0% | 0.9928 | 99.0% | **100.0%** | **59.0%** | 94.0% | 56.0% | 99.0% |
| **LoRA (`r=8`)** | 4,399,104 | 0.88% | 557.6s | **100.0%** | **100.0%** | **1.0000** | **100.0%** | 83.0% | **59.0%** | 82.0% | 50.0% | **100.0%** |
| **LoRA (`r=16`)** | 8,798,208 | 1.75% | 535.4s | **100.0%** | **100.0%** | **1.0000** | **100.0%** | 99.0% | **59.0%** | **97.0%** | **57.0%** | **100.0%** |

### Key Empirical Findings

1. **Prompting alone fails multi-rule scientific synthesis on 0.5B models**: Both `Zero-Shot` (`44.0%`) and `3-Shot` (`45.0%`) collapse almost entirely to predicting `Moderate` (`macro-F1 ≈ 0.20–0.21`), misclassifying all `48` Strong and `7` Severe test events, and `Zero-Shot` achieves only `5.0%` summary factuality.
2. **Ultra-low-rank LoRA (`r=4`, `0.44%` trainable parameters) unlocks domain rule execution**: Training on just `240` examples boosts `Hobday Category` accuracy from `45.0%` to `99.0%`, `Persistence` to `100.0%`, `Operational Risk` to `94.0%`, and `Summary Factuality` to `99.0%`.
3. **Rank scaling (`r=4 → 16`) vs. multiplicative arithmetic bottleneck**: `LoRA (r=16)` reaches **100.0%** on `Hobday Category`, `Severity Tier`, and `Summary Factuality` (including `7/7` rare Severe events) and `97.0%` on `Operational Risk`. Across all ranks, `asymmetry_profile` plateaus at `59.0%` because evaluating `onset_rate > 1.15 * decline_rate` over 3-decimal floats requires explicit multiplicative arithmetic that token-level LoRA on a 0.5B backbone does not reliably learn without tool/code execution or pre-computed ratio flags.

---

## Qualitative Example (Test Event `SCS_11.12_112.12_20231011_56`)

**Input**: `46`-day event in `Southern SCS` (`11.12N, 112.12E`, `SON Autumn`), `max=+2.85C`, `cum=67.99C-days`, `ratio=3.73x`, `onset=0.068C/d`, `decline=0.103C/d`.

| Method | Category / Tier | Persistence / Asymmetry | Risk | Summary Factuality |
| :--- | :--- | :--- | :--- | :--- |
| **Ground Truth** | `Severe` (`Category III`) | `Prolonged` / `Slow-Onset / Rapid-Decline` | `Critical` | `46`-day `Category III (Severe)`, `+2.85 C`, `3.73x` |
| **Zero-Shot** | `Moderate` (`I`) ❌ | `Extended` ❌ / `Slow-Onset / Rapid-Decline` ✅ | `High` ❌ | Hallucinated *"lasting for 3 days"* ❌ |
| **3-Shot** | `Moderate` (`Category IV`) ❌ | `Short` ❌ / `Rapid-Onset / Slow-Decline` ❌ | `High` ❌ | Misstated category tier ❌ |
| **LoRA (`r=16`)** | **`Severe` (`Category III`) ✅** | **`Prolonged` ✅ / `Slow-Onset / Rapid-Decline` ✅** | **`Critical` ✅** | **Exact match on all figures & terms ✅** |

---

## Visualizations

### Overall Benchmark Comparison
![Ablation overview](figures/ablation_overview.png)

### LoRA Convergence Across Ranks (`r = 4, 8, 16`)
![Training and validation loss curves](figures/training_curves.png)

### Per-Field Accuracy & Hobday Confusion Matrix (`LoRA r=16`)
![Error breakdown and confusion matrix](figures/error_breakdown.png)

---

## Quick Start

```bash
git clone https://github.com/Elys1aMM/ocean-llm-peft-bench.git
cd ocean-llm-peft-bench

python -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"

# 1. Run unit tests (synthetic events, no model download required)
pytest -v

# 2. Reproduce full Zero-Shot, 3-Shot, and LoRA r=4, 8, 16 ablation
#    using the committed chronological JSONL splits in data/
python scripts/run_ablation.py
```

*(Optional: to regenerate `data/mhw_diagnostics_{train,val,test}.jsonl` from scratch, point `scripts/build_dataset.py --nc <path-to-oisst_scs_2002_2024.nc>` at the NetCDF cube produced by [`mhw-forecast-bench`](https://github.com/Elys1aMM/mhw-forecast-bench).)*

---

## Repository Structure

```text
ocean-llm-peft-bench/
├── .github/workflows/ci.yml               # Automated pytest CI (Python 3.11 & 3.12)
├── configs/qwen25_lora_ablation.yaml      # Model, LoRA ranks, training & decoding config
├── data/
│   ├── dataset_stats.json                 # Exact split sizes and class distributions
│   ├── mhw_diagnostics_train.jsonl        # 240 chronological train events (2002-2017)
│   ├── mhw_diagnostics_val.jsonl          # 60 chronological val events (2018-2020)
│   └── mhw_diagnostics_test.jsonl         # 100 chronological test events (2021-2024)
├── figures/                               # Generated publication-grade PNG charts
├── results/
│   ├── ablation_metrics.json              # Full metrics, loss curves, confusion matrices
│   ├── ablation_summary.csv               # Tabular summary across all 5 conditions
│   └── sample_predictions.json            # Side-by-side test outputs across categories
├── scripts/
│   ├── build_dataset.py                   # Extracts Hobday MHW JSONL splits from OISST NetCDF
│   └── run_ablation.py                    # End-to-end evaluation, LoRA training & plotting
├── src/ocean_peft/
│   ├── dataset_builder.py                 # Hobday grid extraction & stratified sampling
│   ├── evaluator.py                       # JSON extraction, F1, exact match & factuality
│   ├── lora_runner.py                     # Prompt masking, MPS/CUDA LoRA loop & generation
│   ├── plotting.py                        # Matplotlib visualizations
│   └── schema.py                          # Deterministic rubric & compact prompt formatter
└── tests/                                 # Unit tests for schema, evaluator, and sampler
```

---

## References

- **Hu et al. (2022)**. *LoRA: Low-Rank Adaptation of Large Language Models*. ICLR.
- **Qwen Team (2024)**. *Qwen2.5 Technical Report*. arXiv:2412.15115.
- **Hobday et al. (2016)**. *A hierarchical approach to defining marine heatwaves*. Progress in Oceanography, 141, 227–238.
- **Hobday et al. (2018)**. *Categorizing and naming marine heatwaves*. Oceanography, 31(2), 162–173.
