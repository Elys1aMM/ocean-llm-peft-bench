"""Zero-shot, Few-shot, and LoRA rank ablation runner on Apple Silicon MPS / CUDA / CPU."""

from __future__ import annotations

from collections import Counter
import copy
import json
import random
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
from peft import LoraConfig, TaskType, get_peft_model
import torch
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModelForCausalLM, AutoTokenizer, get_cosine_schedule_with_warmup

from ocean_peft.baselines import DecisionTreeBaseline, RuleBasedBaseline, run_non_llm_baselines
from ocean_peft.dataset_builder import episode_stratified_sample
from ocean_peft.evaluator import evaluate_predictions
from ocean_peft.schema import (
    SYSTEM_PROMPT,
    build_few_shot_messages,
    format_target_json,
    format_user_prompt,
    get_system_prompt,
)


def set_seed(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def select_device_and_dtype() -> Tuple[torch.device, torch.dtype]:
    """Select best compute device and safe dtype with quick backward check."""
    if torch.cuda.is_available():
        return torch.device("cuda"), torch.bfloat16
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        for dt in (torch.bfloat16, torch.float32):
            try:
                x = torch.randn(4, 4, device="mps", dtype=dt, requires_grad=True)
                y = (x @ x.T).sum()
                y.backward()
                return torch.device("mps"), dt
            except Exception:
                continue
    return torch.device("cpu"), torch.float32


def load_jsonl(path: str | Path) -> List[Dict[str, object]]:
    rows: List[Dict[str, object]] = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def select_few_shot_examples(train_rows: List[Dict[str, object]]) -> List[Dict[str, object]]:
    """Pick 3 diverse training examples: Low/Moderate, High/Strong, Critical/Severe."""
    wanted = [
        ("Moderate", "Low"),
        ("Strong", "High"),
        ("Severe", "Critical"),
    ]
    picked = []
    for cat, risk in wanted:
        match = next(
            (
                r
                for r in train_rows
                if r["target"]["hobday_category"] == cat and r["target"]["operational_risk"] == risk
            ),
            None,
        )
        if match is None:
            match = next((r for r in train_rows if r["target"]["hobday_category"] == cat), train_rows[0])
        picked.append(match)
    return picked


class SupervisedMHWDataset(Dataset):
    """Tokenized prompt+target dataset with -100 masking on prompt tokens."""

    def __init__(
        self,
        records: List[Dict[str, object]],
        tokenizer,
        max_seq_len: int = 512,
        include_onset_decline_ratio: bool = False,
    ) -> None:
        self.samples: List[Dict[str, torch.Tensor]] = []
        max_seen_len = 0
        sys_prompt = get_system_prompt(include_onset_decline_ratio)
        for rec in records:
            prompt_msgs = [
                {"role": "system", "content": sys_prompt},
                {
                    "role": "user",
                    "content": format_user_prompt(
                        rec["telemetry"],
                        include_onset_decline_ratio=include_onset_decline_ratio,
                    ),
                },
            ]
            full_msgs = prompt_msgs + [
                {"role": "assistant", "content": format_target_json(rec["target"])}
            ]

            prompt_ids = tokenizer.apply_chat_template(
                prompt_msgs, tokenize=True, add_generation_prompt=True
            )
            full_ids = tokenizer.apply_chat_template(
                full_msgs, tokenize=True, add_generation_prompt=False
            )
            if isinstance(prompt_ids, dict) or hasattr(prompt_ids, "input_ids"):
                prompt_ids = list(prompt_ids["input_ids"])
            if isinstance(full_ids, dict) or hasattr(full_ids, "input_ids"):
                full_ids = list(full_ids["input_ids"])

            max_seen_len = max(max_seen_len, len(full_ids))
            if len(full_ids) > max_seq_len:
                full_ids = full_ids[:max_seq_len]
            p_len = min(len(prompt_ids), len(full_ids))
            labels = [-100] * p_len + list(full_ids[p_len:])

            self.samples.append(
                {
                    "input_ids": torch.tensor(full_ids, dtype=torch.long),
                    "attention_mask": torch.ones(len(full_ids), dtype=torch.long),
                    "labels": torch.tensor(labels, dtype=torch.long),
                }
            )
        self.max_seen_len = max_seen_len

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        return self.samples[idx]


def _collate_sft(batch: List[Dict[str, torch.Tensor]], pad_token_id: int) -> Dict[str, torch.Tensor]:
    max_len = max(item["input_ids"].shape[0] for item in batch)
    bs = len(batch)
    input_ids = torch.full((bs, max_len), pad_token_id, dtype=torch.long)
    attention_mask = torch.zeros((bs, max_len), dtype=torch.long)
    labels = torch.full((bs, max_len), -100, dtype=torch.long)
    for i, item in enumerate(batch):
        seq_len = item["input_ids"].shape[0]
        input_ids[i, :seq_len] = item["input_ids"]
        attention_mask[i, :seq_len] = item["attention_mask"]
        labels[i, :seq_len] = item["labels"]
    return {"input_ids": input_ids, "attention_mask": attention_mask, "labels": labels}


def generate_responses(
    model,
    tokenizer,
    records: List[Dict[str, object]],
    few_shot_examples: List[Dict[str, object]],
    device: torch.device,
    batch_size: int = 16,
    max_new_tokens: int = 192,
    include_onset_decline_ratio: bool = False,
) -> Tuple[List[str], float]:
    """Run batched deterministic greedy generation on test records."""
    model.eval()
    old_side = tokenizer.padding_side
    tokenizer.padding_side = "left"

    prompts: List[str] = []
    for rec in records:
        msgs = build_few_shot_messages(
            few_shot_examples,
            rec["telemetry"],
            include_onset_decline_ratio=include_onset_decline_ratio,
        )
        txt = tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        prompts.append(txt)

    outputs: List[str] = []
    t0 = time.perf_counter()
    with torch.no_grad():
        for i in range(0, len(prompts), batch_size):
            batch_prompts = prompts[i : i + batch_size]
            enc = tokenizer(batch_prompts, return_tensors="pt", padding=True).to(device)
            prompt_len = enc["input_ids"].shape[1]
            gen = model.generate(
                **enc,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                pad_token_id=tokenizer.pad_token_id,
                eos_token_id=tokenizer.eos_token_id,
            )
            for row in gen:
                new_tokens = row[prompt_len:]
                outputs.append(tokenizer.decode(new_tokens, skip_special_tokens=True).strip())
    elapsed = time.perf_counter() - t0
    tokenizer.padding_side = old_side
    return outputs, float(elapsed)


def _eval_sft_loss(model, loader: DataLoader, device: torch.device) -> float:
    model.eval()
    total = 0.0
    steps = 0
    with torch.no_grad():
        for batch in loader:
            batch_dev = {k: v.to(device) for k, v in batch.items()}
            out = model(**batch_dev)
            total += float(out.loss.item())
            steps += 1
    return total / max(1, steps)


SCALAR_METRIC_KEYS = (
    "json_valid_rate",
    "category_acc",
    "category_macro_f1",
    "category_weighted_f1",
    "tier_acc",
    "persistence_acc",
    "asymmetry_acc",
    "asymmetry_macro_f1",
    "risk_acc",
    "classification_mean_acc",
    "all_class_exact",
    "summary_template_slot_acc",
    "summary_factuality",
)


def _strip_parsed_predictions(metrics: Dict[str, object]) -> Dict[str, object]:
    return {k: v for k, v in metrics.items() if k != "parsed_predictions"}


def _train_eval_peft_single_run(
    *,
    model_name: str,
    tokenizer,
    train_ds: SupervisedMHWDataset,
    val_ds: SupervisedMHWDataset,
    test_rows: List[Dict[str, object]],
    test_telemetries: List[Dict[str, object]],
    test_targets: List[Dict[str, object]],
    rank: int,
    lora_cfg: dict,
    tr_cfg: dict,
    gen_cfg: dict,
    device: torch.device,
    dtype: torch.dtype,
    seed: int,
    use_dora: bool = False,
    include_onset_decline_ratio: bool = False,
    label: str | None = None,
) -> Dict[str, object]:
    """Train and greedily evaluate a single LoRA or DoRA run, capturing all trainable params."""
    method_name = "DoRA" if use_dora else "LoRA"
    run_label = label or f"{method_name} (r={rank}, seed={seed})"
    set_seed(seed)
    print(f"[peft] Training {run_label}...", flush=True)

    collate_fn = lambda b: _collate_sft(b, tokenizer.pad_token_id)
    val_loader = DataLoader(
        val_ds, batch_size=int(tr_cfg["batch_size"]), shuffle=False, collate_fn=collate_fn
    )

    model_base = AutoModelForCausalLM.from_pretrained(model_name, dtype=dtype).to(device)
    peft_config = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=int(rank),
        lora_alpha=int(rank) * int(lora_cfg["alpha_multiplier"]),
        lora_dropout=float(lora_cfg["dropout"]),
        target_modules=list(lora_cfg["target_modules"]),
        bias="none",
        use_dora=bool(use_dora),
    )
    model = get_peft_model(model_base, peft_config).to(device)
    trainable_keys = {k for k, p in model.named_parameters() if p.requires_grad}
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total_params = sum(p.numel() for p in model.parameters())
    trainable_pct = 100.0 * trainable_params / total_params

    g = torch.Generator()
    g.manual_seed(seed)
    train_loader = DataLoader(
        train_ds,
        batch_size=int(tr_cfg["batch_size"]),
        shuffle=True,
        generator=g,
        collate_fn=collate_fn,
    )

    epochs = int(tr_cfg["epochs"])
    grad_accum = int(tr_cfg["grad_accum"])
    total_opt_steps = max(1, (len(train_loader) * epochs + grad_accum - 1) // grad_accum)
    warmup_steps = int(round(float(tr_cfg["warmup_ratio"]) * total_opt_steps))

    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=float(tr_cfg["lr"]),
        weight_decay=float(tr_cfg["weight_decay"]),
    )
    scheduler = get_cosine_schedule_with_warmup(optimizer, warmup_steps, total_opt_steps)

    best_val = float("inf")
    best_epoch = 0
    best_adapter_state = None
    train_loss_curve: List[float] = []
    val_loss_curve: List[float] = []

    t0 = time.perf_counter()
    for ep in range(1, epochs + 1):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        running_loss = 0.0
        n_batches = 0
        for step_idx, batch in enumerate(train_loader, start=1):
            batch_dev = {k: v.to(device) for k, v in batch.items()}
            out = model(**batch_dev)
            loss = out.loss / grad_accum
            loss.backward()
            running_loss += float(out.loss.item())
            n_batches += 1

            if step_idx % grad_accum == 0 or step_idx == len(train_loader):
                torch.nn.utils.clip_grad_norm_(
                    [p for p in model.parameters() if p.requires_grad], max_norm=1.0
                )
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)

            if step_idx % 10 == 0 or step_idx == len(train_loader):
                print(
                    f"    epoch {ep}/{epochs} step {step_idx}/{len(train_loader)}: "
                    f"loss={running_loss/n_batches:.4f} ({time.perf_counter()-t0:.1f}s)",
                    flush=True,
                )

        tr_loss = running_loss / max(1, n_batches)
        va_loss = _eval_sft_loss(model, val_loader, device)
        train_loss_curve.append(tr_loss)
        val_loss_curve.append(va_loss)
        print(
            f"  epoch {ep}/{epochs}: train_loss={tr_loss:.4f}, val_loss={va_loss:.4f} "
            f"({time.perf_counter()-t0:.1f}s)",
            flush=True,
        )

        if va_loss < best_val:
            best_val = va_loss
            best_epoch = ep
            best_adapter_state = {
                k: v.detach().cpu().clone()
                for k, v in model.state_dict().items()
                if k in trainable_keys
            }

    train_time_sec = time.perf_counter() - t0
    if best_adapter_state is not None:
        model.load_state_dict(best_adapter_state, strict=False)

    raw_out, eval_s = generate_responses(
        model,
        tokenizer,
        test_rows,
        [],
        device=device,
        batch_size=int(gen_cfg["eval_batch_size"]),
        max_new_tokens=int(gen_cfg["max_new_tokens"]),
        include_onset_decline_ratio=include_onset_decline_ratio,
    )
    metrics = _strip_parsed_predictions(evaluate_predictions(test_telemetries, test_targets, raw_out))
    print(
        f"  -> {run_label}: params={trainable_params:,} ({trainable_pct:.2f}%), "
        f"valid_json={metrics['json_valid_rate']:.3f}, cat_acc={metrics['category_acc']:.3f}, "
        f"pers_acc={metrics['persistence_acc']:.3f}, asym_acc={metrics['asymmetry_acc']:.3f}, "
        f"risk_acc={metrics['risk_acc']:.3f}, mean={metrics['classification_mean_acc']:.3f}, "
        f"exact={metrics['all_class_exact']:.3f}",
        flush=True,
    )

    del model, model_base, optimizer, scheduler
    if device.type == "mps":
        torch.mps.empty_cache()

    return {
        "seed": int(seed),
        "rank": int(rank),
        "use_dora": bool(use_dora),
        "trainable_params": int(trainable_params),
        "total_params": int(total_params),
        "trainable_pct": float(trainable_pct),
        "train_time_sec": float(train_time_sec),
        "eval_time_sec": float(eval_s),
        "train_loss_curve": train_loss_curve,
        "val_loss_curve": val_loss_curve,
        "best_epoch": int(best_epoch),
        "metrics": metrics,
        "raw_outputs": raw_out,
    }


def aggregate_seed_runs(seed_runs: List[Dict[str, object]]) -> Dict[str, object]:
    """Aggregate one or more per-seed run dicts into mean ± sample std (ddof=1)."""
    if not seed_runs:
        raise ValueError("seed_runs must be non-empty.")

    first = seed_runs[0]
    n_seeds = len(seed_runs)
    ddof = 1 if n_seeds > 1 else 0

    metrics_mean: Dict[str, object] = {}
    metrics_std: Dict[str, float] = {}
    for key in SCALAR_METRIC_KEYS:
        if all(key in r["metrics"] and r["metrics"][key] is not None for r in seed_runs):
            vals = np.array([float(r["metrics"][key]) for r in seed_runs], dtype=np.float64)
            metrics_mean[key] = float(np.mean(vals))
            metrics_std[key] = float(np.std(vals, ddof=ddof)) if n_seeds > 1 else 0.0

    for passthrough in ("n_samples", "confusion_labels", "confusion_matrix"):
        if passthrough in first["metrics"]:
            metrics_mean[passthrough] = first["metrics"][passthrough]

    train_curves = [r.get("train_loss_curve", []) for r in seed_runs if r.get("train_loss_curve")]
    val_curves = [r.get("val_loss_curve", []) for r in seed_runs if r.get("val_loss_curve")]
    avg_train_curve = (
        np.mean(np.array(train_curves, dtype=np.float64), axis=0).tolist() if train_curves else []
    )
    avg_val_curve = (
        np.mean(np.array(val_curves, dtype=np.float64), axis=0).tolist() if val_curves else []
    )

    per_seed: Dict[str, Dict[str, object]] = {}
    for r in seed_runs:
        clean_r = {k: v for k, v in r.items() if k != "raw_outputs"}
        per_seed[str(int(r["seed"]))] = clean_r

    agg: Dict[str, object] = {
        "trainable_params": int(first["trainable_params"]),
        "trainable_pct": float(first.get("trainable_pct", 0.0)),
        "train_time_sec": float(np.mean([float(r["train_time_sec"]) for r in seed_runs])),
        "eval_time_sec": float(np.mean([float(r["eval_time_sec"]) for r in seed_runs])),
        "train_loss_curve": avg_train_curve,
        "val_loss_curve": avg_val_curve,
        "best_epoch": int(round(float(np.mean([float(r.get("best_epoch", 0)) for r in seed_runs])))),
        "n_seeds": n_seeds,
        "seeds": [int(r["seed"]) for r in seed_runs],
        "metrics": metrics_mean,
        "metrics_std": metrics_std,
        "per_seed": per_seed,
    }
    for opt_key in ("rank", "total_params", "model_family", "use_dora"):
        if opt_key in first:
            agg[opt_key] = first[opt_key]
    return agg


def _extract_existing_seed_runs(entry: Dict[str, object], fallback_seed: int) -> Dict[int, Dict[str, object]]:
    """Read per-seed records from an existing ablation_metrics.json condition entry."""
    found: Dict[int, Dict[str, object]] = {}
    if isinstance(entry.get("per_seed"), dict):
        for s_str, s_run in entry["per_seed"].items():
            if isinstance(s_run, dict) and "metrics" in s_run:
                found[int(s_str)] = {**s_run, "seed": int(s_run.get("seed", int(s_str)))}
    elif "metrics" in entry:
        found[int(fallback_seed)] = {
            "seed": int(fallback_seed),
            "rank": entry.get("rank"),
            "use_dora": bool(entry.get("use_dora", False)),
            "trainable_params": entry["trainable_params"],
            "total_params": entry.get("total_params"),
            "trainable_pct": entry.get("trainable_pct", 0.0),
            "train_time_sec": entry.get("train_time_sec", 0.0),
            "eval_time_sec": entry.get("eval_time_sec", 0.0),
            "train_loss_curve": entry.get("train_loss_curve", []),
            "val_loss_curve": entry.get("val_loss_curve", []),
            "best_epoch": entry.get("best_epoch", 0),
            "metrics": _strip_parsed_predictions(entry["metrics"]),
        }
    return found


def _write_ablation_payload(
    results_dir: Path,
    model_name: str,
    device: torch.device,
    dtype: torch.dtype,
    seeds: List[int],
    all_conditions: Dict[str, Dict[str, object]],
) -> Dict[str, object]:
    results_dir.mkdir(parents=True, exist_ok=True)
    clean_conditions = {}
    for cname, info in all_conditions.items():
        m_copy = _strip_parsed_predictions(info["metrics"])
        clean_conditions[cname] = {**info, "metrics": m_copy}

    lora_names = [c for c in clean_conditions if c.startswith("LoRA")]
    best_lora = (
        max(
            lora_names,
            key=lambda c: (
                float(clean_conditions[c]["metrics"]["all_class_exact"]),
                float(clean_conditions[c]["metrics"]["classification_mean_acc"]),
                float(clean_conditions[c]["metrics"]["summary_template_slot_acc"]),
            ),
        )
        if lora_names
        else ""
    )
    payload = {
        "model_name": model_name,
        "device": str(device),
        "dtype": str(dtype),
        "seeds": [int(s) for s in seeds],
        "best_lora_condition": best_lora,
        "conditions": clean_conditions,
    }
    with open(results_dir / "ablation_metrics.json", "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    return payload


def run_ablation_suite(
    cfg: dict,
    data_dir: Path,
    results_dir: Path,
    reuse_existing_seeds: bool = True,
) -> Dict[str, object]:
    """Run non-LLM baselines, Zero-Shot, 3-Shot, and multi-seed LoRA r=4, 8, 16 ablation."""
    tr_cfg = cfg["training"]
    gen_cfg = cfg["generation"]
    lora_cfg = cfg["lora"]
    default_seed = int(tr_cfg["seed"])
    seeds = [int(s) for s in tr_cfg.get("seeds", [default_seed])]

    set_seed(default_seed)
    device, dtype = select_device_and_dtype()
    model_name = str(cfg["model_name"])
    print(f"[ablation] Model={model_name}, device={device}, dtype={dtype}, seeds={seeds}", flush=True)

    ablation_path = results_dir / "ablation_metrics.json"
    existing_conds: Dict[str, Dict[str, object]] = {}
    if reuse_existing_seeds and ablation_path.exists():
        existing_payload = json.loads(ablation_path.read_text(encoding="utf-8"))
        existing_conds = existing_payload.get("conditions", {})
        print(f"[ablation] Loaded existing conditions from {ablation_path}: {list(existing_conds.keys())}", flush=True)

    train_rows = load_jsonl(data_dir / "mhw_diagnostics_train.jsonl")
    val_rows = load_jsonl(data_dir / "mhw_diagnostics_val.jsonl")
    test_rows = load_jsonl(data_dir / "mhw_diagnostics_test.jsonl")
    test_telemetries = [r["telemetry"] for r in test_rows]
    test_targets = [r["target"] for r in test_rows]
    few_shot_ex = select_few_shot_examples(train_rows)

    all_conditions: Dict[str, Dict[str, object]] = {}
    sample_outputs: Dict[str, List[str]] = {}

    # 0. Non-LLM baselines: Rule-Based (once) & DecisionTree (multi-seed)
    rule = RuleBasedBaseline()
    t0 = time.perf_counter()
    rule_raw = rule.predict_raw_json(test_rows)
    rule_eval_s = time.perf_counter() - t0
    rule_metrics = _strip_parsed_predictions(evaluate_predictions(test_telemetries, test_targets, rule_raw))
    all_conditions["Rule-Based (Python)"] = aggregate_seed_runs(
        [
            {
                "seed": default_seed,
                "model_family": "non_llm",
                "trainable_params": 0,
                "trainable_pct": 0.0,
                "train_time_sec": 0.0,
                "eval_time_sec": float(rule_eval_s),
                "train_loss_curve": [],
                "val_loss_curve": [],
                "best_epoch": 0,
                "metrics": rule_metrics,
            }
        ]
    )

    dt_runs = []
    for s in seeds:
        tree = DecisionTreeBaseline(seed=s)
        t_fit0 = time.perf_counter()
        tree.fit(train_rows)
        dt_fit_s = time.perf_counter() - t_fit0
        t_eval0 = time.perf_counter()
        dt_raw = tree.predict_raw_json(test_rows)
        dt_eval_s = time.perf_counter() - t_eval0
        dt_metrics = _strip_parsed_predictions(evaluate_predictions(test_telemetries, test_targets, dt_raw))
        dt_runs.append(
            {
                "seed": s,
                "model_family": "non_llm",
                "trainable_params": tree.total_nodes,
                "trainable_pct": 0.0,
                "train_time_sec": float(dt_fit_s),
                "eval_time_sec": float(dt_eval_s),
                "train_loss_curve": [],
                "val_loss_curve": [],
                "best_epoch": 0,
                "metrics": dt_metrics,
            }
        )
    all_conditions["DecisionTree (Tabular)"] = aggregate_seed_runs(dt_runs)

    # 1. Zero-Shot & 3-Shot (deterministic greedy decoding)
    need_prompt_eval = [
        (cname, ex_list)
        for cname, ex_list in [("Zero-Shot", []), ("3-Shot", few_shot_ex)]
        if not (reuse_existing_seeds and cname in existing_conds)
    ]

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    if need_prompt_eval:
        base_model = AutoModelForCausalLM.from_pretrained(model_name, dtype=dtype).to(device)
        total_base_params = sum(p.numel() for p in base_model.parameters())
        for cond_name, ex_list in need_prompt_eval:
            print(f"[ablation] Evaluating {cond_name}...", flush=True)
            raw_out, eval_s = generate_responses(
                base_model,
                tokenizer,
                test_rows,
                ex_list,
                device=device,
                batch_size=int(gen_cfg["eval_batch_size"]),
                max_new_tokens=int(gen_cfg["max_new_tokens"]),
            )
            metrics = _strip_parsed_predictions(evaluate_predictions(test_telemetries, test_targets, raw_out))
            sample_outputs[cond_name] = raw_out
            all_conditions[cond_name] = {
                "trainable_params": 0,
                "total_params": int(total_base_params),
                "trainable_pct": 0.0,
                "train_time_sec": 0.0,
                "eval_time_sec": float(eval_s),
                "train_loss_curve": [],
                "val_loss_curve": [],
                "best_epoch": 0,
                "n_seeds": 1,
                "seeds": [default_seed],
                "metrics": metrics,
                "metrics_std": {k: 0.0 for k in SCALAR_METRIC_KEYS if k in metrics},
            }
        del base_model
        if device.type == "mps":
            torch.mps.empty_cache()

    for cname in ("Zero-Shot", "3-Shot"):
        if cname not in all_conditions and cname in existing_conds:
            ec = existing_conds[cname]
            all_conditions[cname] = {
                **ec,
                "n_seeds": int(ec.get("n_seeds", 1)),
                "seeds": ec.get("seeds", [default_seed]),
                "metrics": _strip_parsed_predictions(ec["metrics"]),
                "metrics_std": ec.get("metrics_std", {k: 0.0 for k in SCALAR_METRIC_KEYS if k in ec["metrics"]}),
            }
            print(f"[ablation] Reused cached {cname}", flush=True)

    # 2. Multi-seed LoRA rank ablation (r = 4, 8, 16)
    train_ds = SupervisedMHWDataset(train_rows, tokenizer, max_seq_len=int(tr_cfg["max_seq_len"]))
    val_ds = SupervisedMHWDataset(val_rows, tokenizer, max_seq_len=int(tr_cfg["max_seq_len"]))
    max_seq_seen = max(train_ds.max_seen_len, val_ds.max_seen_len)
    if max_seq_seen > int(tr_cfg["max_seq_len"]):
        raise ValueError(
            f"max_seq_seen={max_seq_seen} exceeds max_seq_len={tr_cfg['max_seq_len']}; "
            "increase max_seq_len to avoid truncating assistant targets."
        )
    print(
        f"[ablation] Tokenized train={len(train_ds)}, val={len(val_ds)}, test={len(test_rows)}, "
        f"max_seq_seen={max_seq_seen}",
        flush=True,
    )

    # Carry forward any existing LoRA entries so incremental saves never drop untouched ranks.
    for rank in [int(r) for r in lora_cfg["ranks"]]:
        cond_name = f"LoRA (r={rank})"
        if reuse_existing_seeds and cond_name in existing_conds:
            all_conditions[cond_name] = existing_conds[cond_name]

    for rank in [int(r) for r in lora_cfg["ranks"]]:
        cond_name = f"LoRA (r={rank})"
        cached_by_seed = (
            _extract_existing_seed_runs(existing_conds[cond_name], fallback_seed=default_seed)
            if (reuse_existing_seeds and cond_name in existing_conds)
            else {}
        )
        seed_runs: List[Dict[str, object]] = []
        for s in seeds:
            if s in cached_by_seed:
                print(f"[ablation] Reusing cached {cond_name} seed={s}", flush=True)
                seed_runs.append(cached_by_seed[s])
                continue
            run_out = _train_eval_peft_single_run(
                model_name=model_name,
                tokenizer=tokenizer,
                train_ds=train_ds,
                val_ds=val_ds,
                test_rows=test_rows,
                test_telemetries=test_telemetries,
                test_targets=test_targets,
                rank=rank,
                lora_cfg=lora_cfg,
                tr_cfg=tr_cfg,
                gen_cfg=gen_cfg,
                device=device,
                dtype=dtype,
                seed=s,
                use_dora=False,
                label=f"{cond_name}, seed={s}",
            )
            if cond_name not in sample_outputs:
                sample_outputs[cond_name] = run_out["raw_outputs"]
            seed_runs.append(run_out)
            # Save incrementally after every completed seed run for crash safety.
            all_conditions[cond_name] = aggregate_seed_runs(seed_runs)
            _write_ablation_payload(results_dir, model_name, device, dtype, seeds, all_conditions)

        all_conditions[cond_name] = aggregate_seed_runs(seed_runs)
        _write_ablation_payload(results_dir, model_name, device, dtype, seeds, all_conditions)

    payload = _write_ablation_payload(results_dir, model_name, device, dtype, seeds, all_conditions)
    best_lora = str(payload["best_lora_condition"])

    # Update sample_predictions.json only when all three raw output sets were freshly generated
    if all(k in sample_outputs for k in ("Zero-Shot", "3-Shot", best_lora)):
        picked_indices = []
        for cat in ("Moderate", "Strong", "Severe"):
            idx = next((i for i, r in enumerate(test_rows) if r["target"]["hobday_category"] == cat), None)
            if idx is not None:
                picked_indices.append(idx)
        examples_out = []
        for idx in picked_indices:
            examples_out.append(
                {
                    "event_uid": test_rows[idx]["telemetry"]["event_uid"],
                    "telemetry": test_rows[idx]["telemetry"],
                    "ground_truth": test_rows[idx]["target"],
                    "predictions": {
                        "Zero-Shot": sample_outputs["Zero-Shot"][idx],
                        "3-Shot": sample_outputs["3-Shot"][idx],
                        best_lora: sample_outputs[best_lora][idx],
                    },
                }
            )
        with open(results_dir / "sample_predictions.json", "w", encoding="utf-8") as f:
            json.dump(examples_out, f, indent=2)

    return payload


def run_scaling_and_dora_ablation(
    cfg: dict,
    data_dir: Path,
    results_dir: Path,
    reuse_existing: bool = True,
) -> Dict[str, object]:
    """Run sample-size scaling (LoRA r=16 vs. DecisionTree) and LoRA vs. DoRA (r=8)."""
    ablation_path = results_dir / "ablation_metrics.json"
    if not ablation_path.exists():
        raise FileNotFoundError(
            f"Expected main benchmark metrics at {ablation_path}; run scripts/run_ablation.py first."
        )
    ablation_payload = json.loads(ablation_path.read_text(encoding="utf-8"))
    ab_conds = ablation_payload["conditions"]

    scaling_cfg = cfg["scaling"]
    tr_cfg = cfg["training"]
    gen_cfg = cfg["generation"]
    lora_cfg = cfg["lora"]

    sample_sizes = [int(n) for n in scaling_cfg["sample_sizes"]]
    lora_rank = int(scaling_cfg["lora_rank"])
    dora_rank = int(scaling_cfg["dora_rank"])
    seed = int(scaling_cfg["seed"])
    max_per_ep = int(cfg["dataset"].get("max_per_episode", 3))
    model_name = str(cfg["model_name"])

    device, dtype = select_device_and_dtype()
    train_rows = load_jsonl(data_dir / "mhw_diagnostics_train.jsonl")
    val_rows = load_jsonl(data_dir / "mhw_diagnostics_val.jsonl")
    test_rows = load_jsonl(data_dir / "mhw_diagnostics_test.jsonl")
    test_telemetries = [r["telemetry"] for r in test_rows]
    test_targets = [r["target"] for r in test_rows]
    full_train_size = len(train_rows)

    out_path = results_dir / "scaling_dora_ablation.json"
    existing_data: Dict[str, object] = {}
    if reuse_existing and out_path.exists():
        existing_data = json.loads(out_path.read_text(encoding="utf-8"))

    dt_curve: Dict[str, Dict[str, object]] = dict(
        existing_data.get("sample_size_curve", {}).get("decision_tree", {})
    )
    lora_curve: Dict[str, Dict[str, object]] = dict(
        existing_data.get("sample_size_curve", {}).get("lora_r16", {})
    )
    lora_vs_dora: Dict[str, Dict[str, object]] = dict(existing_data.get("lora_vs_dora", {}))

    def _save_progress() -> Dict[str, object]:
        payload_local: Dict[str, object] = {
            "model_name": model_name,
            "device": str(device),
            "dtype": str(dtype),
            "seed": seed,
            "lora_rank": lora_rank,
            "dora_rank": dora_rank,
            "full_train_size": full_train_size,
            "sample_size_curve": {
                "decision_tree": dt_curve,
                "lora_r16": lora_curve,
            },
            "lora_vs_dora": lora_vs_dora,
        }
        results_dir.mkdir(parents=True, exist_ok=True)
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(payload_local, f, indent=2)
        return payload_local

    def _get_seed_entry(cond_name: str) -> Dict[str, object]:
        entry = ab_conds[cond_name]
        per_seed = _extract_existing_seed_runs(entry, fallback_seed=seed)
        if seed in per_seed:
            return per_seed[seed]
        return next(iter(per_seed.values()))

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    val_ds = SupervisedMHWDataset(val_rows, tokenizer, max_seq_len=int(tr_cfg["max_seq_len"]))

    # Part A: Sample-size scaling curve (N in {60, 120, 240})
    for n_sub in sample_sizes:
        n_key = str(n_sub)
        sub_rows = (
            train_rows
            if n_sub >= full_train_size
            else episode_stratified_sample(train_rows, n_target=n_sub, max_per_episode=max_per_ep, seed=seed)
        )
        uniq_eps = len({str(r["telemetry"]["episode_id"]) for r in sub_rows})
        cat_dist = dict(Counter(str(r["target"]["hobday_category"]) for r in sub_rows))

        tree = DecisionTreeBaseline(seed=seed)
        t_fit0 = time.perf_counter()
        tree.fit(sub_rows)
        dt_fit_s = time.perf_counter() - t_fit0
        t_eval0 = time.perf_counter()
        dt_raw = tree.predict_raw_json(test_rows)
        dt_eval_s = time.perf_counter() - t_eval0
        dt_metrics = _strip_parsed_predictions(evaluate_predictions(test_telemetries, test_targets, dt_raw))
        dt_curve[n_key] = {
            "sample_size": n_sub,
            "unique_episodes": uniq_eps,
            "category_distribution": cat_dist,
            "trainable_params": tree.total_nodes,
            "train_time_sec": float(dt_fit_s),
            "eval_time_sec": float(dt_eval_s),
            "metrics": dt_metrics,
        }

        if n_key in lora_curve and reuse_existing:
            print(f"[scaling] Reusing cached LoRA (r={lora_rank}, N={n_sub})", flush=True)
        elif n_sub >= full_train_size:
            full_entry = _get_seed_entry(f"LoRA (r={lora_rank})")
            lora_curve[n_key] = {
                "sample_size": n_sub,
                "unique_episodes": uniq_eps,
                "category_distribution": cat_dist,
                "trainable_params": int(full_entry["trainable_params"]),
                "trainable_pct": float(full_entry.get("trainable_pct", 0.0)),
                "train_time_sec": float(full_entry["train_time_sec"]),
                "eval_time_sec": float(full_entry["eval_time_sec"]),
                "best_epoch": int(full_entry.get("best_epoch", 0)),
                "train_loss_curve": full_entry.get("train_loss_curve", []),
                "val_loss_curve": full_entry.get("val_loss_curve", []),
                "metrics": _strip_parsed_predictions(full_entry["metrics"]),
            }
            print(f"[scaling] Reused LoRA (r={lora_rank}, seed={seed}) for N={n_sub}", flush=True)
        else:
            train_sub_ds = SupervisedMHWDataset(sub_rows, tokenizer, max_seq_len=int(tr_cfg["max_seq_len"]))
            run_out = _train_eval_peft_single_run(
                model_name=model_name,
                tokenizer=tokenizer,
                train_ds=train_sub_ds,
                val_ds=val_ds,
                test_rows=test_rows,
                test_telemetries=test_telemetries,
                test_targets=test_targets,
                rank=lora_rank,
                lora_cfg=lora_cfg,
                tr_cfg=tr_cfg,
                gen_cfg=gen_cfg,
                device=device,
                dtype=dtype,
                seed=seed,
                use_dora=False,
                label=f"LoRA (r={lora_rank}, N={n_sub}, seed={seed})",
            )
            lora_curve[n_key] = {
                "sample_size": n_sub,
                "unique_episodes": uniq_eps,
                "category_distribution": cat_dist,
                "trainable_params": int(run_out["trainable_params"]),
                "trainable_pct": float(run_out["trainable_pct"]),
                "train_time_sec": float(run_out["train_time_sec"]),
                "eval_time_sec": float(run_out["eval_time_sec"]),
                "best_epoch": int(run_out["best_epoch"]),
                "train_loss_curve": run_out["train_loss_curve"],
                "val_loss_curve": run_out["val_loss_curve"],
                "metrics": run_out["metrics"],
            }
        _save_progress()

    # Part B: LoRA vs. DoRA (r=8, N=240, seed=42)
    lora_label = f"LoRA (r={dora_rank})"
    dora_label = f"DoRA (r={dora_rank})"
    lora_seed_entry = _get_seed_entry(lora_label)
    lora_vs_dora[lora_label] = {
        "seed": seed,
        "rank": dora_rank,
        "use_dora": False,
        "trainable_params": int(lora_seed_entry["trainable_params"]),
        "trainable_pct": float(lora_seed_entry.get("trainable_pct", 0.0)),
        "train_time_sec": float(lora_seed_entry["train_time_sec"]),
        "eval_time_sec": float(lora_seed_entry["eval_time_sec"]),
        "best_epoch": int(lora_seed_entry.get("best_epoch", 0)),
        "train_loss_curve": lora_seed_entry.get("train_loss_curve", []),
        "val_loss_curve": lora_seed_entry.get("val_loss_curve", []),
        "metrics": _strip_parsed_predictions(lora_seed_entry["metrics"]),
        "three_seed_mean_metrics": _strip_parsed_predictions(ab_conds[lora_label]["metrics"]),
        "three_seed_std_metrics": ab_conds[lora_label].get("metrics_std", {}),
    }

    if dora_label in lora_vs_dora and reuse_existing:
        print(f"[dora] Reusing cached {dora_label}", flush=True)
    else:
        full_train_ds = SupervisedMHWDataset(train_rows, tokenizer, max_seq_len=int(tr_cfg["max_seq_len"]))
        dora_out = _train_eval_peft_single_run(
            model_name=model_name,
            tokenizer=tokenizer,
            train_ds=full_train_ds,
            val_ds=val_ds,
            test_rows=test_rows,
            test_telemetries=test_telemetries,
            test_targets=test_targets,
            rank=dora_rank,
            lora_cfg=lora_cfg,
            tr_cfg=tr_cfg,
            gen_cfg=gen_cfg,
            device=device,
            dtype=dtype,
            seed=seed,
            use_dora=True,
            label=f"{dora_label} (N={full_train_size}, seed={seed})",
        )
        lora_vs_dora[dora_label] = {
            k: v for k, v in dora_out.items() if k != "raw_outputs"
        }

    lm = lora_vs_dora[lora_label]["metrics"]
    dm = lora_vs_dora[dora_label]["metrics"]
    lora_vs_dora["deltas"] = {
        "persistence_acc_delta": float(dm["persistence_acc"] - lm["persistence_acc"]),
        "risk_acc_delta": float(dm["risk_acc"] - lm["risk_acc"]),
        "classification_mean_acc_delta": float(
            dm["classification_mean_acc"] - lm["classification_mean_acc"]
        ),
        "all_class_exact_delta": float(dm["all_class_exact"] - lm["all_class_exact"]),
        "summary_template_slot_acc_delta": float(
            dm["summary_template_slot_acc"] - lm["summary_template_slot_acc"]
        ),
        "trainable_params_delta": int(
            lora_vs_dora[dora_label]["trainable_params"] - lora_vs_dora[lora_label]["trainable_params"]
        ),
    }
    return _save_progress()


def run_asymmetry_control_ablation(
    cfg: dict,
    data_dir: Path,
    results_dir: Path,
    control_rank: int = 16,
) -> Dict[str, object]:
    """Run controlled Raw Rates vs. Pre-Computed Ratio ablation on identical episode-grouped splits."""
    ablation_path = results_dir / "ablation_metrics.json"
    if not ablation_path.exists():
        raise FileNotFoundError(
            f"Expected main benchmark metrics at {ablation_path}; run scripts/run_ablation.py first."
        )
    raw_payload = json.loads(ablation_path.read_text(encoding="utf-8"))
    raw_conds = raw_payload["conditions"]

    seed = int(cfg["training"]["seed"])
    set_seed(seed)
    device, dtype = select_device_and_dtype()
    model_name = str(cfg["model_name"])
    lora_label = f"LoRA (r={int(control_rank)})"
    target_labels = ["DecisionTree (Tabular)", "Zero-Shot", "3-Shot", lora_label]
    for lbl in target_labels:
        if lbl not in raw_conds:
            raise KeyError(f"Condition {lbl!r} missing from {ablation_path}")

    train_rows = load_jsonl(data_dir / "mhw_diagnostics_train.jsonl")
    val_rows = load_jsonl(data_dir / "mhw_diagnostics_val.jsonl")
    test_rows = load_jsonl(data_dir / "mhw_diagnostics_test.jsonl")
    test_telemetries = [r["telemetry"] for r in test_rows]
    test_targets = [r["target"] for r in test_rows]
    few_shot_ex = select_few_shot_examples(train_rows)

    asym_counts = dict(Counter(str(t["asymmetry_profile"]) for t in test_targets))
    test_majority_baseline = float(max(asym_counts.values()) / len(test_targets))

    def _strip_parsed(metrics: Dict[str, object]) -> Dict[str, object]:
        return {k: v for k, v in metrics.items() if k != "parsed_predictions"}

    ratio_conds: Dict[str, Dict[str, object]] = {}

    # 1. DecisionTree (+Ratio)
    dt_ratio = DecisionTreeBaseline(seed=seed, include_onset_decline_ratio=True)
    t_fit0 = time.perf_counter()
    dt_ratio.fit(train_rows)
    dt_fit_s = time.perf_counter() - t_fit0
    t_eval0 = time.perf_counter()
    dt_raw = dt_ratio.predict_raw_json(test_rows)
    dt_eval_s = time.perf_counter() - t_eval0
    dt_metrics = evaluate_predictions(test_telemetries, test_targets, dt_raw)
    ratio_conds["DecisionTree (Tabular)"] = {
        "trainable_params": dt_ratio.total_nodes,
        "trainable_pct": 0.0,
        "train_time_sec": float(dt_fit_s),
        "eval_time_sec": float(dt_eval_s),
        "metrics": _strip_parsed(dt_metrics),
    }
    print(
        f"[asym-control] DecisionTree (+Ratio): asym_acc={dt_metrics['asymmetry_acc']:.3f}, "
        f"asym_f1={dt_metrics['asymmetry_macro_f1']:.3f}, exact={dt_metrics['all_class_exact']:.3f}",
        flush=True,
    )

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    tr_cfg = cfg["training"]
    gen_cfg = cfg["generation"]
    lora_cfg = cfg["lora"]
    max_seq_len = max(int(tr_cfg["max_seq_len"]), 640)

    train_ds = SupervisedMHWDataset(
        train_rows, tokenizer, max_seq_len=max_seq_len, include_onset_decline_ratio=True
    )
    val_ds = SupervisedMHWDataset(
        val_rows, tokenizer, max_seq_len=max_seq_len, include_onset_decline_ratio=True
    )
    max_seq_seen = max(train_ds.max_seen_len, val_ds.max_seen_len)
    if max_seq_seen > max_seq_len:
        raise ValueError(
            f"max_seq_seen={max_seq_seen} exceeds max_seq_len={max_seq_len} in +Ratio control."
        )
    print(
        f"[asym-control] Model={model_name}, device={device}, dtype={dtype}, "
        f"max_seq_seen={max_seq_seen}/{max_seq_len}",
        flush=True,
    )

    # 2. Zero-Shot & 3-Shot (+Ratio)
    base_model = AutoModelForCausalLM.from_pretrained(model_name, dtype=dtype).to(device)
    total_base_params = sum(p.numel() for p in base_model.parameters())
    for cond_name, ex_list in [("Zero-Shot", []), ("3-Shot", few_shot_ex)]:
        print(f"[asym-control] Evaluating {cond_name} (+Ratio)...", flush=True)
        raw_out, eval_s = generate_responses(
            base_model,
            tokenizer,
            test_rows,
            ex_list,
            device=device,
            batch_size=int(gen_cfg["eval_batch_size"]),
            max_new_tokens=int(gen_cfg["max_new_tokens"]),
            include_onset_decline_ratio=True,
        )
        metrics = evaluate_predictions(test_telemetries, test_targets, raw_out)
        ratio_conds[cond_name] = {
            "trainable_params": 0,
            "total_params": int(total_base_params),
            "trainable_pct": 0.0,
            "train_time_sec": 0.0,
            "eval_time_sec": float(eval_s),
            "metrics": _strip_parsed(metrics),
        }
        print(
            f"  -> asym_acc={metrics['asymmetry_acc']:.3f}, asym_f1={metrics['asymmetry_macro_f1']:.3f}, "
            f"exact={metrics['all_class_exact']:.3f}, json_valid={metrics['json_valid_rate']:.3f}",
            flush=True,
        )

    del base_model
    if device.type == "mps":
        torch.mps.empty_cache()

    # 3. LoRA (r=control_rank, +Ratio)
    set_seed(seed)
    print(f"[asym-control] Training {lora_label} (+Ratio)...", flush=True)
    collate_fn = lambda b: _collate_sft(b, tokenizer.pad_token_id)
    val_loader = DataLoader(val_ds, batch_size=int(tr_cfg["batch_size"]), shuffle=False, collate_fn=collate_fn)

    model_base = AutoModelForCausalLM.from_pretrained(model_name, dtype=dtype).to(device)
    peft_config = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=int(control_rank),
        lora_alpha=int(control_rank) * int(lora_cfg["alpha_multiplier"]),
        lora_dropout=float(lora_cfg["dropout"]),
        target_modules=list(lora_cfg["target_modules"]),
        bias="none",
    )
    model = get_peft_model(model_base, peft_config).to(device)
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total_params = sum(p.numel() for p in model.parameters())
    trainable_pct = 100.0 * trainable_params / total_params

    g = torch.Generator()
    g.manual_seed(seed)
    train_loader = DataLoader(
        train_ds,
        batch_size=int(tr_cfg["batch_size"]),
        shuffle=True,
        generator=g,
        collate_fn=collate_fn,
    )

    epochs = int(tr_cfg["epochs"])
    grad_accum = int(tr_cfg["grad_accum"])
    total_opt_steps = max(1, (len(train_loader) * epochs + grad_accum - 1) // grad_accum)
    warmup_steps = int(round(float(tr_cfg["warmup_ratio"]) * total_opt_steps))
    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=float(tr_cfg["lr"]),
        weight_decay=float(tr_cfg["weight_decay"]),
    )
    scheduler = get_cosine_schedule_with_warmup(optimizer, warmup_steps, total_opt_steps)

    best_val = float("inf")
    best_epoch = 0
    best_adapter_state = None
    train_loss_curve: List[float] = []
    val_loss_curve: List[float] = []

    t0 = time.perf_counter()
    for ep in range(1, epochs + 1):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        running_loss = 0.0
        n_batches = 0
        for step_idx, batch in enumerate(train_loader, start=1):
            batch_dev = {k: v.to(device) for k, v in batch.items()}
            out = model(**batch_dev)
            loss = out.loss / grad_accum
            loss.backward()
            running_loss += float(out.loss.item())
            n_batches += 1

            if step_idx % grad_accum == 0 or step_idx == len(train_loader):
                torch.nn.utils.clip_grad_norm_(
                    [p for p in model.parameters() if p.requires_grad], max_norm=1.0
                )
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)

            if step_idx % 10 == 0:
                print(
                    f"    epoch {ep}/{epochs} step {step_idx}/{len(train_loader)}: loss={running_loss/n_batches:.4f} ({time.perf_counter()-t0:.1f}s)",
                    flush=True,
                )

        tr_loss = running_loss / max(1, n_batches)
        va_loss = _eval_sft_loss(model, val_loader, device)
        train_loss_curve.append(tr_loss)
        val_loss_curve.append(va_loss)
        print(
            f"  epoch {ep}/{epochs}: train_loss={tr_loss:.4f}, val_loss={va_loss:.4f} ({time.perf_counter()-t0:.1f}s)",
            flush=True,
        )
        if va_loss < best_val:
            best_val = va_loss
            best_epoch = ep
            best_adapter_state = {
                k: v.detach().cpu().clone()
                for k, v in model.state_dict().items()
                if "lora_" in k
            }

    train_time_sec = time.perf_counter() - t0
    if best_adapter_state is not None:
        model.load_state_dict(best_adapter_state, strict=False)

    raw_out, eval_s = generate_responses(
        model,
        tokenizer,
        test_rows,
        [],
        device=device,
        batch_size=int(gen_cfg["eval_batch_size"]),
        max_new_tokens=int(gen_cfg["max_new_tokens"]),
        include_onset_decline_ratio=True,
    )
    metrics = evaluate_predictions(test_telemetries, test_targets, raw_out)
    ratio_conds[lora_label] = {
        "rank": int(control_rank),
        "trainable_params": int(trainable_params),
        "total_params": int(total_params),
        "trainable_pct": float(trainable_pct),
        "train_time_sec": float(train_time_sec),
        "eval_time_sec": float(eval_s),
        "train_loss_curve": train_loss_curve,
        "val_loss_curve": val_loss_curve,
        "best_epoch": best_epoch,
        "metrics": _strip_parsed(metrics),
    }
    print(
        f"  -> {lora_label} (+Ratio): asym_acc={metrics['asymmetry_acc']:.3f}, "
        f"asym_f1={metrics['asymmetry_macro_f1']:.3f}, exact={metrics['all_class_exact']:.3f}, "
        f"json_valid={metrics['json_valid_rate']:.3f}",
        flush=True,
    )

    del model, model_base, optimizer, scheduler
    if device.type == "mps":
        torch.mps.empty_cache()

    comparisons: Dict[str, Dict[str, object]] = {}
    for lbl in target_labels:
        rm = raw_conds[lbl]["metrics"]
        pm = ratio_conds[lbl]["metrics"]
        comparisons[lbl] = {
            "raw_rates": _strip_parsed(rm),
            "precomputed_ratio": pm,
            "deltas": {
                "asymmetry_acc_delta": float(pm["asymmetry_acc"] - rm["asymmetry_acc"]),
                "asymmetry_macro_f1_delta": float(
                    pm["asymmetry_macro_f1"] - rm["asymmetry_macro_f1"]
                ),
                "all_class_exact_delta": float(pm["all_class_exact"] - rm["all_class_exact"]),
                "classification_mean_acc_delta": float(
                    pm["classification_mean_acc"] - rm["classification_mean_acc"]
                ),
            },
        }

    payload = {
        "model_name": model_name,
        "device": str(device),
        "dtype": str(dtype),
        "control_rank": int(control_rank),
        "max_seq_len": int(max_seq_len),
        "test_asymmetry_distribution": asym_counts,
        "test_majority_class_baseline": test_majority_baseline,
        "comparisons": comparisons,
        "precomputed_ratio_runs": ratio_conds,
    }
    results_dir.mkdir(parents=True, exist_ok=True)
    with open(results_dir / "asymmetry_control.json", "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    return payload
