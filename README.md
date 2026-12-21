# ocean-llm-peft-bench

[![CI](https://github.com/Elys1aMM/ocean-llm-peft-bench/actions/workflows/ci.yml/badge.svg)](https://github.com/Elys1aMM/ocean-llm-peft-bench/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-1f2937.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-1f2937.svg)](pyproject.toml)

A controlled study of **compact-LLM (`0.5B`) PEFT / LoRA adaptation** (`Zero-Shot` vs. `3-Shot` vs. `LoRA r=4, 8, 16`) evaluating **Qwen2.5-0.5B-Instruct** on structured **Marine Heatwave (MHW) scientific diagnostic JSON reporting** derived from real **NOAA OISST v2.1** South China Sea observations (`2002–2024`).

> **Scope & Companion Context**: Companion repository to [`Elys1aMM/mhw-forecast-bench`](https://github.com/Elys1aMM/mhw-forecast-bench). Because the target diagnostic fields follow deterministic Hobday rules over the input telemetry, a pure Python rule function achieves `100%` accuracy by construction (`Rule-Based (Python)` and `DecisionTree (Tabular)` baselines are included directly in the benchmark table). Rather than claiming compact LLMs outperform rule or tree models on clean tabular features, this study isolates how parameter-efficient adaptation improves multi-rule structured JSON compliance on `0.5B` LLMs and where token-level fine-tuning still falls short.

---

## Task & Dataset Protocol

Using the **Hobday et al. (2016, 2018)** climatology (`2002–2017` baseline) across all `80` valid `1.0° × 1.0°` South China Sea ocean cells (`10.125°N–18.125°N`, `111.125°E–119.125°E`), **5,420** discrete grid-cell MHW events are extracted and clustered into **432** spatially coherent regional MHW episodes (8-neighbor spatial adjacency + `≤ 2d` temporal overlap via Union-Find).

Strict episode-level chronological assignment ensures **zero regional episode overlap** across splits: `319` train (`2002–2017`, `2,809` cell events), `53` val (`2018–2020`, `846` cell events), and `56` test (`2021–2024`, `1,749` cell events) regional episodes. **`4` boundary-crossing episodes** (`16` cell events spanning `2020-12-16` to `2021-01-08`) are excluded so no episode spans two splits.

Round-robin episode-capped stratified sampling (`max_per_episode = 3`) constructs the committed splits under [`data/`](data/):
- **Train (`240` events across `164` unique episodes, `2002–2017`)**: `128` Moderate, `108` Strong, `4` Severe (`83` Low, `36` Elevated, `106` High, `15` Critical; asymmetry: `118` Rapid-Onset, `102` Slow-Onset, `20` Symmetric)
- **Val (`60` events across `45` unique episodes, `2018–2020`)**: `40` Moderate, `14` Strong, `6` Severe (`29` Low, `9` Elevated, `15` High, `7` Critical; asymmetry: `27` Rapid-Onset, `26` Slow-Onset, `7` Symmetric)
- **Test (`100` events across all `56/56` unique episodes, `2021–2024`)**: `77` Moderate, `16` Strong, `7` Severe (`54` Low, `15` Elevated, `20` High, `11` Critical; asymmetry: `46` Rapid-Onset, `43` Slow-Onset, `11` Symmetric)

Given structured physical event telemetry (subregion, season, dates, duration, `intensity_max_c`, `intensity_mean_c`, `intensity_cumulative_c_days`, `category_ratio`, onset/decline rates, pre-onset SSTA), the model must emit a valid 6-key JSON diagnostic object:
1. `hobday_category` (`Moderate` / `Strong` / `Severe` / `Extreme`)
2. `severity_tier` (`Category I`–`IV`)
3. `persistence_class` (`Short` `5–13d` / `Extended` `14–29d` / `Prolonged` `≥30d`)
4. `asymmetry_profile` (`Rapid-Onset / Slow-Decline` / `Slow-Onset / Rapid-Decline` / `Symmetric`)
5. `operational_risk` (`Low` / `Elevated` / `High` / `Critical`, composed jointly from `hobday_category` and `persistence_class`)
6. `diagnostic_summary` (one grounded scientific sentence citing duration, category, peak anomaly, and threshold multiple)

---

## Ablation Results (Episode-Grouped Splits, Raw Rates Prompt, Test `n = 100`)

All LoRA models adapt attention + MLP projections (`q_proj`, `k_proj`, `v_proj`, `o_proj`, `gate_proj`, `up_proj`, `down_proj`) with `lora_alpha = 2r`, `dropout = 0.05`, assistant-only cross-entropy loss masking (`max_seq_len = 576`, `max_seq_seen = 548`, zero truncation), `epochs = 3`, `batch_size = 8`, `lr = 3e-4` on Apple M1 Max MPS (`bfloat16`). Best score among the **compact-LLM conditions** is in **bold** (`Rule-Based` is the `100%` deterministic oracle; `DecisionTree` fits 5 per-field trees totaling `85` nodes on the `240` training events).

| Condition | Params / Nodes | Train Time | JSON Valid | Hobday Cat Acc | Cat Macro-F1 | Tier Acc | Persist Acc | Asym Acc | Risk Acc | Rule Mean Acc | All-Class Exact | Template Slot Copy* |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| *Rule-Based (Python)* | *0* | *—* | *100.0%* | *100.0%* | *1.0000* | *100.0%* | *100.0%* | *100.0%* | *100.0%* | *100.0%* | *100.0%* | *100.0%* |
| *DecisionTree (Tabular)* | *85 nodes* | *0.008s* | *100.0%* | *100.0%* | *1.0000* | *100.0%* | *100.0%* | *80.0%* | *95.0%* | *95.0%* | *76.0%* | *100.0%* |
| **Zero-Shot** | 0 | — | **100.0%** | 77.0% | 0.2900 | 0.0% | 24.0% | **43.0%** | 20.0% | 32.8% | 0.0% | 8.0% |
| **3-Shot** | 0 | — | **100.0%** | 77.0% | 0.2900 | 42.0% | 60.0% | 25.0% | 47.0% | 50.2% | 2.0% | 77.0% |
| **LoRA (`r=4`)** | 2,199,552 (0.44%) | 591.4s | **100.0%** | 99.0% | 0.9877 | 99.0% | **96.0%** | **43.0%** | 93.0% | 86.0% | 37.0% | 99.0% |
| **LoRA (`r=8`)** | 4,399,104 (0.88%) | 610.6s | **100.0%** | **100.0%** | **1.0000** | **100.0%** | 95.0% | **43.0%** | 94.0% | 86.4% | **38.0%** | **100.0%** |
| **LoRA (`r=16`)** | 8,798,208 (1.75%) | 552.1s | **100.0%** | **100.0%** | **1.0000** | **100.0%** | 95.0% | **43.0%** | **96.0%** | **86.8%** | **38.0%** | **100.0%** |

*\*Metric Separation*: **`JSON Valid`** checks JSON syntax and required keys; **`Rule Mean Acc`** (mean of the 5 classification fields) and **`All-Class Exact`** measure multi-rule classification accuracy; **`Template Slot Copy*`** (`summary_template_slot_acc`) verifies only deterministic copying of input numbers and category labels into the fixed `diagnostic_summary` template rather than open-ended physical reasoning.

### Key Empirical Findings

1. **Non-LLM baselines anchor the true task ceiling**: When structured numeric telemetry is already extracted, `Rule-Based (Python)` achieves `100.0%` across every metric (`0.0004s`), and a lightweight 85-node `DecisionTree (Tabular)` reaches `95.0%` 5-field mean accuracy (`100.0%` on category, tier, and persistence; `95.0%` on risk; `80.0%` on asymmetry with `Macro-F1 = 0.6447`; `76.0%` all-class exact in `0.008s`), outperforming every raw-rate `0.5B` LLM condition.
2. **Prompting alone fails multi-rule synthesis on 0.5B models**: Both `Zero-Shot` (`32.8%` 5-field mean, `77.0%` category acc) and `3-Shot` (`50.2%` 5-field mean, `77.0%` category acc) collapse almost entirely to predicting the majority `Moderate` category (`77/100` in test, `macro-F1 = 0.2900`), while `Zero-Shot` achieves only `8.0%` template slot-copy accuracy.
3. **Low-rank LoRA progresses monotonically across ranks on 4 of 5 rules**: Training on `240` episode-grouped examples lifts 5-field mean accuracy monotonically from `86.0%` (`r=4`) → `86.4%` (`r=8`) → `86.8%` (`r=16`), and `Operational Risk` accuracy from `93.0%` → `94.0%` → `96.0%` (`100.0%` category, tier, and template slot-copy at `r=8` and `r=16`). However, under raw onset/decline rates, **every LoRA rank collapses to a single class on `asymmetry_profile` (`43.0%`, `Macro-F1 = 0.2005`)**, matching the `43/100` `Slow-Onset / Rapid-Decline` test prevalence and keeping `All-Class Exact` capped at `37%–38%`.

---

## Controlled Asymmetry Ablation (Raw Rates vs. Pre-Computed Ratio)

To test whether the raw-rate `asymmetry_profile` collapse stems from cross-field multiplicative arithmetic (`onset > 1.15 * decline`), we run a paired control on the **identical episode-grouped splits** (`seed = 42`, `max_seq_len = 640`, `max_seq_seen = 561`), changing only the prompt/feature input to include the pre-computed scalar **`onset_decline_ratio = onset_rate / max(decline_rate, 1e-6)`** with explicit thresholds (`> 1.150` / `< 0.870`). Test majority-class prevalence is **`46.0%`** (`46` Rapid-Onset, `43` Slow-Onset, `11` Symmetric).

| Condition | Raw Asym Acc | +Ratio Asym Acc | Δ Asym Acc | Raw Asym Macro-F1 | +Ratio Asym Macro-F1 | Raw Rule Mean | +Ratio Rule Mean | Raw All-Class Exact | +Ratio All-Class Exact | Δ Exact |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| *DecisionTree (Tabular)* | *80.0%* | *99.0%* | *+19.0 pp* | *0.6447* | *0.9805* | *95.0%* | *99.6%* | *76.0%* | *98.0%* | *+22.0 pp* |
| **Zero-Shot** | 43.0% | 38.0% | -5.0 pp | 0.2005 | 0.1877 | 32.8% | 30.6% | 0.0% | 0.0% | +0.0 pp |
| **3-Shot** | 25.0% | 27.0% | +2.0 pp | 0.2565 | 0.2468 | 50.2% | 51.4% | 2.0% | 2.0% | +0.0 pp |
| **LoRA (`r=16`)** | 43.0% | **89.0%** | **+46.0 pp** | 0.2005 | **0.7593** | 86.8% | **91.6%** | 38.0% | **74.0%** | **+36.0 pp** |

*(Note: `Zero-Shot (+Ratio)` JSON validity dropped from `100.0%` to `96.0%`; all other conditions maintained `100.0%` JSON validity.)*

![Asymmetry control](figures/asymmetry_control.png)

**Empirical takeaway**:
1. **Cross-field multiplicative comparison is a genuine bottleneck for `0.5B` LoRA**: Under raw rates, `LoRA (r=16)` collapses to single-class prediction (`43.0%`, `Macro-F1 = 0.2005`). Supplying the pre-computed `onset_decline_ratio` breaks that collapse, lifting `Asymmetry Acc` to **`89.0%` (`+46.0 pp`)**, `Asymmetry Macro-F1` to **`0.7593` (`+0.5589`)**, and **`All-Class Exact` from `38.0%` to `74.0%` (`+36.0 pp`)**.
2. **Pre-computing the ratio alone is not enough without fine-tuning**: `Zero-Shot (+Ratio)` (`38.0%`, `Macro-F1 = 0.1877`) and `3-Shot (+Ratio)` (`27.0%`, `Macro-F1 = 0.2468`) still fail even with the scalar ratio exposed, confirming that **both scalar feature pre-computation and PEFT adaptation** are required at `0.5B` scale. The same ratio feature also boosts the tabular `DecisionTree` from `80.0%` to `99.0%` asymmetry accuracy (`98.0%` all-class exact).

---

## Qualitative Example (Test Event `SCS_15.12_113.12_20220829_55`, Episode `EP_0408`)

**Input**: `31`-day event in `Central SCS` (`15.12N, 113.12E`, `SON Autumn`), `max=+2.69C`, `cum=50.85C-days`, `ratio=3.11x`, `onset=0.085C/d`, `decline=0.142C/d`.

| Method | Category / Tier | Persistence / Asymmetry | Risk | Template Slot Copy |
| :--- | :--- | :--- | :--- | :--- |
| **Ground Truth** | `Severe` (`Category III`) | `Prolonged` / `Slow-Onset / Rapid-Decline` | `Critical` | `31`-day `Category III (Severe)`, `+2.69 C`, `3.11x` |
| **Zero-Shot** | `Moderate` (`I`) ❌ | `Extended` ❌ / `Slow-Onset / Rapid-Decline` ✅ | `High` ❌ | Misstated category as `moderate` ❌ |
| **3-Shot** | `Moderate` (`Category I`) ❌ | `Short` ❌ / `Fast-Onset / Slow-Decline` ❌ | `Low` ❌ | Misstated category tier ❌ |
| **LoRA (`r=8`)** | **`Severe` (`Category III`) ✅** | **`Prolonged` ✅ / `Slow-Onset / Rapid-Decline` ✅** | **`Critical` ✅** | **Exact match on all figures & terms ✅** |

---

## Visualizations

### Overall Benchmark Comparison (Episode-Grouped Splits)
![Ablation overview](figures/ablation_overview.png)

### LoRA Convergence Across Ranks (`r = 4, 8, 16`)
![Training and validation loss curves](figures/training_curves.png)

### Per-Field Accuracy & Hobday Confusion Matrix (`LoRA (r=8)`)
![Error breakdown and confusion matrix](figures/error_breakdown.png)

---

## Limitations

- **Deterministic rubric**: All diagnostic fields are deterministic functions of the structured telemetry (`Rule-Based (Python)` achieves `100%`, and `DecisionTree` reaches `95.0%` raw / `99.6%` with pre-computed ratio rule mean accuracy); this benchmark evaluates structured output adaptation in compact LLMs rather than claiming LLMs beat deterministic rules or tabular trees.
- **Fixed-template summary evaluation**: `diagnostic_summary` follows a rigid template, so `99%–100%` `Template Slot Copy*` (`summary_template_slot_acc`) verifies faithful number/label copying rather than open-ended physical reasoning.
- **Small test set (`n = 100`) & single random seed**: Each `1%` equals a single test event, and small differences between LoRA ranks (`r=4`, `8`, `16`) reflect single-seed runs (3-seed `mean ± std` evaluation tracked in `#5`).
- **Scarce `Severe` training episodes**: Although splits are strictly disjoint across regional MHW episodes (`max_per_episode = 3`), the `2002–2017` training pool contains only `4` `Severe` (Category III) episodes and `0` `Extreme` (Category IV) episodes.
- **Single compact backbone & loose forecast coupling**: Currently evaluates only `Qwen2.5-0.5B-Instruct` with standard LoRA (`0.5B`) and shares only the OISST dataset with `mhw-forecast-bench`; sample-size/DoRA ablations are tracked in `#5`, while larger backbones (`1.5B`/`7B`) and live `mhw-forecast-bench` tool-calling integration remain future work.

---

## Quick Start

```bash
git clone https://github.com/Elys1aMM/ocean-llm-peft-bench.git
cd ocean-llm-peft-bench

python -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"

# 1. Run unit tests (synthetic events + split hygiene, no model download required)
pytest -v

# 2. Reproduce full non-LLM baselines, Zero-Shot, 3-Shot, and LoRA r=4, 8, 16 ablation
#    using the committed episode-grouped JSONL splits in data/
python scripts/run_ablation.py

# 3. Reproduce the controlled Raw Rates vs. Pre-Computed Ratio asymmetry ablation
python scripts/run_asymmetry_control.py

# (Or run only the fast non-LLM baselines and merge with saved LLM results)
python scripts/run_ablation.py --baselines-only
```

*(Optional: to regenerate `data/mhw_diagnostics_{train,val,test}.jsonl` from scratch, point `scripts/build_dataset.py --nc <path-to-oisst_scs_2002_2024.nc>` at the NetCDF cube produced by [`mhw-forecast-bench`](https://github.com/Elys1aMM/mhw-forecast-bench).)*

---

## Repository Structure

```text
ocean-llm-peft-bench/
├── .github/workflows/ci.yml               # Automated pytest CI (Python 3.11 & 3.12)
├── configs/qwen25_lora_ablation.yaml      # Model, episode cap, LoRA ranks, training & decoding config
├── data/
│   ├── dataset_stats.json                 # Exact episode-grouped split sizes and class distributions
│   ├── mhw_diagnostics_train.jsonl        # 240 episode-grouped train events (164 episodes, 2002-2017)
│   ├── mhw_diagnostics_val.jsonl          # 60 episode-grouped val events (45 episodes, 2018-2020)
│   └── mhw_diagnostics_test.jsonl         # 100 episode-grouped test events (56 episodes, 2021-2024)
├── figures/                               # Generated benchmark & control PNG charts
│   ├── ablation_overview.png
│   ├── asymmetry_control.png
│   ├── error_breakdown.png
│   └── training_curves.png
├── results/
│   ├── ablation_metrics.json              # Full metrics, loss curves, confusion matrices
│   ├── ablation_summary.csv               # Tabular summary across all 7 conditions
│   ├── asymmetry_control.json             # Paired Raw Rates vs. +Ratio control results
│   ├── asymmetry_control_summary.csv      # Tabular delta summary for asymmetry control
│   └── sample_predictions.json            # Side-by-side test outputs across categories
├── scripts/
│   ├── build_dataset.py                   # Extracts episode-grouped MHW JSONL splits from OISST NetCDF
│   ├── run_ablation.py                    # End-to-end evaluation, LoRA training & plotting
│   └── run_asymmetry_control.py           # Controlled Raw Rates vs. Pre-Computed Ratio ablation
├── src/ocean_peft/
│   ├── baselines.py                       # Rule-Based (Python) & DecisionTree (Tabular) baselines
│   ├── dataset_builder.py                 # Hobday extraction, Union-Find episode grouping & sampling
│   ├── evaluator.py                       # JSON extraction, rule metrics, & template slot-copy checks
│   ├── lora_runner.py                     # Prompt masking, MPS/CUDA LoRA loop & control runner
│   ├── plotting.py                        # Matplotlib visualizations
│   └── schema.py                          # Deterministic rubric, ratio helper & prompt formatter
└── tests/                                 # Unit tests for baselines, episodes, schema, evaluator, and path hygiene
```

---

## References

- **Hu et al. (2022)**. *LoRA: Low-Rank Adaptation of Large Language Models*. ICLR.
- **Qwen Team (2024)**. *Qwen2.5 Technical Report*. arXiv:2412.15115.
- **Hobday et al. (2016)**. *A hierarchical approach to defining marine heatwaves*. Progress in Oceanography, 141, 227–238.
- **Hobday et al. (2018)**. *Categorizing and naming marine heatwaves*. Oceanography, 31(2), 162–173.
