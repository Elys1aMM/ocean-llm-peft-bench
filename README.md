# ocean-llm-peft-bench

[![CI](https://github.com/Elys1aMM/ocean-llm-peft-bench/actions/workflows/ci.yml/badge.svg)](https://github.com/Elys1aMM/ocean-llm-peft-bench/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-1f2937.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-1f2937.svg)](pyproject.toml)

A controlled study of **compact-LLM (`0.5B`) PEFT / LoRA adaptation** (`Zero-Shot` vs. `3-Shot` vs. `LoRA r=4, 8, 16`) evaluating **Qwen2.5-0.5B-Instruct** on structured **Marine Heatwave (MHW) scientific diagnostic JSON reporting** derived from real **NOAA OISST v2.1** South China Sea observations (`2002–2024`).

> **Scope & Companion Context**: Companion repository to [`Elys1aMM/mhw-forecast-bench`](https://github.com/Elys1aMM/mhw-forecast-bench). Because the target diagnostic fields follow deterministic Hobday rules over the input telemetry, a pure Python rule function achieves `100%` accuracy by construction (`Rule-Based (Python)` and `DecisionTree (Tabular)` baselines are included directly in the benchmark table). Rather than claiming compact LLMs outperform rule or tree models on clean tabular features, this study isolates how parameter-efficient adaptation improves multi-rule structured JSON compliance on `0.5B` LLMs and where token-level fine-tuning still falls short.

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

## Ablation Results (Non-LLM Baselines vs. `Qwen/Qwen2.5-0.5B-Instruct`, Test `n = 100`)

All LoRA models adapt attention + MLP projections (`q_proj`, `k_proj`, `v_proj`, `o_proj`, `gate_proj`, `up_proj`, `down_proj`) with `lora_alpha = 2r`, `dropout = 0.05`, assistant-only cross-entropy loss masking (`max_seq_len = 576`, zero truncation), `epochs = 3`, `batch_size = 8`, `lr = 3e-4` on Apple M1 Max MPS (`bfloat16`). Best score among the **compact-LLM conditions** is in **bold** (`Rule-Based` is the `100%` deterministic oracle; `DecisionTree` fits 5 per-field trees totaling `67` nodes on the `240` training events).

| Condition | Params / Nodes | Train Time | JSON Valid | Hobday Cat Acc | Cat Macro-F1 | Tier Acc | Persist Acc | Asym Acc | Risk Acc | Rule Mean Acc | All-Class Exact | Template Slot Copy* |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| *Rule-Based (Python)* | *0* | *—* | *100.0%* | *100.0%* | *1.0000* | *100.0%* | *100.0%* | *100.0%* | *100.0%* | *100.0%* | *100.0%* | *100.0%* |
| *DecisionTree (Tabular)* | *67 nodes* | *0.007s* | *100.0%* | *100.0%* | *1.0000* | *100.0%* | *100.0%* | *80.0%* | *100.0%* | *96.0%* | *80.0%* | *100.0%* |
| **Zero-Shot** | 0 | — | 99.0% | 44.0% | 0.2037 | 0.0% | 41.0% | **59.0%** | 30.0% | 34.8% | 0.0% | 5.0% |
| **3-Shot** | 0 | — | **100.0%** | 45.0% | 0.2069 | 29.0% | 31.0% | 30.0% | 34.0% | 33.8% | 8.0% | 45.0% |
| **LoRA (`r=4`)** | 2,199,552 (0.44%) | 532.5s | **100.0%** | 99.0% | 0.9928 | 99.0% | **100.0%** | **59.0%** | 94.0% | 90.2% | 56.0% | 99.0% |
| **LoRA (`r=8`)** | 4,399,104 (0.88%) | 557.6s | **100.0%** | **100.0%** | **1.0000** | **100.0%** | 83.0% | **59.0%** | 82.0% | 84.8% | 50.0% | **100.0%** |
| **LoRA (`r=16`)** | 8,798,208 (1.75%) | 535.4s | **100.0%** | **100.0%** | **1.0000** | **100.0%** | 99.0% | **59.0%** | **97.0%** | **91.0%** | **57.0%** | **100.0%** |

*\*Metric Separation*: **`JSON Valid`** checks JSON syntax and required keys; **`Rule Mean Acc`** (mean of the 5 classification fields) and **`All-Class Exact`** measure multi-rule classification accuracy; **`Template Slot Copy*`** (`summary_template_slot_acc`) verifies only deterministic copying of input numbers and category labels into the fixed `diagnostic_summary` template rather than open-ended physical reasoning.

### Key Empirical Findings

1. **Non-LLM baselines anchor the true task ceiling**: When structured numeric telemetry is already extracted, `Rule-Based (Python)` achieves `100.0%` across every metric (`0.0004s`), and a lightweight 67-node `DecisionTree (Tabular)` reaches `96.0%` 5-field mean accuracy (`100.0%` on category, tier, persistence, and risk; `80.0%` on asymmetry with `Macro-F1 = 0.7036`; `80.0%` all-class exact in `0.0067s`), outperforming every `0.5B` LLM condition.
2. **Prompting alone fails multi-rule synthesis on 0.5B models**: Both `Zero-Shot` (`34.8%` 5-field mean, `44.0%` category acc) and `3-Shot` (`33.8%` 5-field mean, `45.0%` category acc) collapse almost entirely to predicting `Moderate` (`macro-F1 ≈ 0.20–0.21`), misclassifying all `48` Strong and `7` Severe test events, while `Zero-Shot` achieves only `5.0%` template slot-copy accuracy.
3. **Low-rank LoRA (`r=4` → `r=16`) closes 4 of 5 rule gaps while lagging tabular trees on `asymmetry_profile`**: Training on `240` examples lifts 5-field mean accuracy from `33.8%–34.8%` to `90.2%–91.0%` (`100.0%` category/tier/template slot-copy at `r=16`). However, on `n = 100` (`1% = 1` event), rank differences such as `Operational Risk` (`94.0%` at `r=4` vs `82.0%` at `r=8`) reflect single-seed variance (3-seed `mean ± std` tracked in `#5`). Meanwhile, all LLM runs stay at `59.0%` on `asymmetry_profile` (behind `DecisionTree`'s `80.0%`): in test, `Slow-Onset / Rapid-Decline` is `59/100` (`30` Rapid-Onset, `11` Symmetric), whereas train (`n = 240`) has `120` Rapid-Onset vs `102` Slow-Onset vs `18` Symmetric, consistent with majority-class collapse pending the pre-computed ratio prompt ablation in `#4`.

---

## Qualitative Example (Test Event `SCS_11.12_112.12_20231011_56`)

**Input**: `46`-day event in `Southern SCS` (`11.12N, 112.12E`, `SON Autumn`), `max=+2.85C`, `cum=67.99C-days`, `ratio=3.73x`, `onset=0.068C/d`, `decline=0.103C/d`.

| Method | Category / Tier | Persistence / Asymmetry | Risk | Template Slot Copy |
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

## Limitations

- **Deterministic rubric**: All diagnostic fields are deterministic functions of the structured telemetry (`Rule-Based (Python)` achieves `100%`, and `DecisionTree` reaches `96.0%` rule mean accuracy); this benchmark evaluates structured output adaptation in compact LLMs rather than claiming LLMs beat deterministic rules or tabular trees.
- **Fixed-template summary evaluation**: `diagnostic_summary` follows a rigid template, so `99%–100%` `Template Slot Copy*` (`summary_template_slot_acc`) verifies faithful number/label copying rather than open-ended physical reasoning.
- **Small test set (`n = 100`) & single random seed**: Each `1%` equals a single test event, and non-monotonic rank differences (`r=4` `94.0%` vs `r=8` `82.0%` Risk) reflect single-seed variance (3-seed `mean ± std` evaluation tracked in `#5`).
- **Spatial autocorrelation across grid-cell events & scarce `Severe` training cases**: Adjacent grid cells from the same regional MHW episode can appear across splits, reducing effective sample independence, and `train` includes only `4` `Severe` events (episode-grouped splitting tracked in `#4`).
- **Unisolated `asymmetry_profile` (`59%`) bottleneck**: Exact `59.0%` accuracy matches test-set majority-class prevalence under train→test distribution shift (`120` Rapid-Onset in train vs `59` Slow-Onset in test); a controlled prompt ablation supplying the pre-computed `onset / decline` ratio is tracked in `#4`.
- **Single compact backbone & loose forecast coupling**: Currently evaluates only `Qwen2.5-0.5B-Instruct` with standard LoRA (`0.5B`) and shares only the OISST dataset with `mhw-forecast-bench`; sample-size/DoRA ablations are tracked in `#5`, while larger backbones (`1.5B`/`7B`) and live `mhw-forecast-bench` tool-calling integration remain future work.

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

# 2. Reproduce full non-LLM baselines, Zero-Shot, 3-Shot, and LoRA r=4, 8, 16 ablation
#    using the committed chronological JSONL splits in data/
python scripts/run_ablation.py

# (Or run only the fast non-LLM baselines and merge with saved LLM results)
python scripts/run_ablation.py --baselines-only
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
├── figures/                               # Generated benchmark PNG charts
├── results/
│   ├── ablation_metrics.json              # Full metrics, loss curves, confusion matrices
│   ├── ablation_summary.csv               # Tabular summary across all 7 conditions
│   └── sample_predictions.json            # Side-by-side test outputs across categories
├── scripts/
│   ├── build_dataset.py                   # Extracts Hobday MHW JSONL splits from OISST NetCDF
│   └── run_ablation.py                    # End-to-end evaluation, LoRA training & plotting
├── src/ocean_peft/
│   ├── baselines.py                       # Rule-Based (Python) & DecisionTree (Tabular) baselines
│   ├── dataset_builder.py                 # Hobday grid extraction & stratified sampling
│   ├── evaluator.py                       # JSON extraction, rule metrics, & template slot-copy checks
│   ├── lora_runner.py                     # Prompt masking, MPS/CUDA LoRA loop & generation
│   ├── plotting.py                        # Matplotlib visualizations
│   └── schema.py                          # Deterministic rubric & compact prompt formatter
└── tests/                                 # Unit tests for baselines, schema, evaluator, sampler, and path hygiene
```

---

## References

- **Hu et al. (2022)**. *LoRA: Low-Rank Adaptation of Large Language Models*. ICLR.
- **Qwen Team (2024)**. *Qwen2.5 Technical Report*. arXiv:2412.15115.
- **Hobday et al. (2016)**. *A hierarchical approach to defining marine heatwaves*. Progress in Oceanography, 141, 227–238.
- **Hobday et al. (2018)**. *Categorizing and naming marine heatwaves*. Oceanography, 31(2), 162–173.
