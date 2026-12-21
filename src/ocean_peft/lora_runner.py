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

from ocean_peft.baselines import DecisionTreeBaseline, run_non_llm_baselines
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


def run_ablation_suite(
    cfg: dict,
    data_dir: Path,
    results_dir: Path,
) -> Dict[str, object]:
    """Run Zero-Shot, 3-Shot, and LoRA r=4, 8, 16 ablation experiments."""
    set_seed(int(cfg["training"]["seed"]))
    device, dtype = select_device_and_dtype()
    model_name = str(cfg["model_name"])
    print(f"[ablation] Model={model_name}, device={device}, dtype={dtype}", flush=True)

    train_rows = load_jsonl(data_dir / "mhw_diagnostics_train.jsonl")
    val_rows = load_jsonl(data_dir / "mhw_diagnostics_val.jsonl")
    test_rows = load_jsonl(data_dir / "mhw_diagnostics_test.jsonl")
    test_telemetries = [r["telemetry"] for r in test_rows]
    test_targets = [r["target"] for r in test_rows]
    few_shot_ex = select_few_shot_examples(train_rows)

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    train_ds = SupervisedMHWDataset(train_rows, tokenizer, max_seq_len=int(cfg["training"]["max_seq_len"]))
    val_ds = SupervisedMHWDataset(val_rows, tokenizer, max_seq_len=int(cfg["training"]["max_seq_len"]))
    max_seq_seen = max(train_ds.max_seen_len, val_ds.max_seen_len)
    if max_seq_seen > int(cfg["training"]["max_seq_len"]):
        raise ValueError(
            f"max_seq_seen={max_seq_seen} exceeds max_seq_len={cfg['training']['max_seq_len']}; "
            "increase max_seq_len to avoid truncating assistant targets."
        )
    print(
        f"[ablation] Tokenized train={len(train_ds)}, val={len(val_ds)}, test={len(test_rows)}, "
        f"max_seq_seen={max_seq_seen}",
        flush=True,
    )

    gen_cfg = cfg["generation"]
    lora_cfg = cfg["lora"]
    tr_cfg = cfg["training"]

    all_conditions: Dict[str, Dict[str, object]] = run_non_llm_baselines(
        train_rows, test_rows, seed=int(tr_cfg["seed"])
    )
    sample_outputs: Dict[str, List[str]] = {}

    # 1. Zero-Shot & 3-Shot on unmodified base model
    base_model = AutoModelForCausalLM.from_pretrained(model_name, dtype=dtype).to(device)
    total_base_params = sum(p.numel() for p in base_model.parameters())

    for cond_name, ex_list in [("Zero-Shot", []), ("3-Shot", few_shot_ex)]:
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
        metrics = evaluate_predictions(test_telemetries, test_targets, raw_out)
        sample_outputs[cond_name] = raw_out
        all_conditions[cond_name] = {
            "trainable_params": 0,
            "total_params": int(total_base_params),
            "trainable_pct": 0.0,
            "train_time_sec": 0.0,
            "eval_time_sec": eval_s,
            "train_loss_curve": [],
            "val_loss_curve": [],
            "best_epoch": 0,
            "metrics": metrics,
        }
        print(
            f"  -> valid_json={metrics['json_valid_rate']:.3f}, cat_acc={metrics['category_acc']:.3f}, "
            f"risk_acc={metrics['risk_acc']:.3f}, sum_fact={metrics['summary_factuality']:.3f}, "
            f"exact={metrics['all_class_exact']:.3f}",
            flush=True,
        )

    del base_model
    if device.type == "mps":
        torch.mps.empty_cache()

    # 2. LoRA rank ablation (r = 4, 8, 16)
    collate_fn = lambda b: _collate_sft(b, tokenizer.pad_token_id)
    val_loader = DataLoader(val_ds, batch_size=int(tr_cfg["batch_size"]), shuffle=False, collate_fn=collate_fn)

    for rank in [int(r) for r in lora_cfg["ranks"]]:
        cond_name = f"LoRA (r={rank})"
        set_seed(int(tr_cfg["seed"]))
        print(f"[ablation] Training {cond_name}...", flush=True)

        model_base = AutoModelForCausalLM.from_pretrained(model_name, dtype=dtype).to(device)
        peft_config = LoraConfig(
            task_type=TaskType.CAUSAL_LM,
            r=rank,
            lora_alpha=rank * int(lora_cfg["alpha_multiplier"]),
            lora_dropout=float(lora_cfg["dropout"]),
            target_modules=list(lora_cfg["target_modules"]),
            bias="none",
        )
        model = get_peft_model(model_base, peft_config).to(device)
        trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        total_params = sum(p.numel() for p in model.parameters())
        trainable_pct = 100.0 * trainable_params / total_params

        g = torch.Generator()
        g.manual_seed(int(tr_cfg["seed"]))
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
        )
        metrics = evaluate_predictions(test_telemetries, test_targets, raw_out)
        sample_outputs[cond_name] = raw_out
        all_conditions[cond_name] = {
            "rank": rank,
            "trainable_params": int(trainable_params),
            "total_params": int(total_params),
            "trainable_pct": float(trainable_pct),
            "train_time_sec": float(train_time_sec),
            "eval_time_sec": eval_s,
            "train_loss_curve": train_loss_curve,
            "val_loss_curve": val_loss_curve,
            "best_epoch": best_epoch,
            "metrics": metrics,
        }
        print(
            f"  -> params={trainable_params:,} ({trainable_pct:.2f}%), valid_json={metrics['json_valid_rate']:.3f}, "
            f"cat_acc={metrics['category_acc']:.3f}, risk_acc={metrics['risk_acc']:.3f}, "
            f"sum_fact={metrics['summary_factuality']:.3f}, exact={metrics['all_class_exact']:.3f}",
            flush=True,
        )

        del model, model_base, optimizer, scheduler
        if device.type == "mps":
            torch.mps.empty_cache()

    results_dir.mkdir(parents=True, exist_ok=True)
    # Strip parsed_predictions from JSON metrics summary to keep JSON concise
    clean_conditions = {}
    for cname, info in all_conditions.items():
        m_copy = {k: v for k, v in info["metrics"].items() if k != "parsed_predictions"}
        clean_conditions[cname] = {**info, "metrics": m_copy}

    best_lora = max(
        [c for c in all_conditions if c.startswith("LoRA")],
        key=lambda c: (
            all_conditions[c]["metrics"]["all_class_exact"],
            all_conditions[c]["metrics"]["summary_factuality"],
        ),
    )

    payload = {
        "model_name": model_name,
        "device": str(device),
        "dtype": str(dtype),
        "best_lora_condition": best_lora,
        "conditions": clean_conditions,
    }
    with open(results_dir / "ablation_metrics.json", "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)

    # Save 3 representative test samples (1 Moderate, 1 Strong, 1 Severe if present)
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
