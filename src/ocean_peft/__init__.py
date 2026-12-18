"""Structured Marine Heatwave scientific diagnostic PEFT/LoRA ablation benchmark."""

from ocean_peft.baselines import DecisionTreeBaseline, RuleBasedBaseline, run_non_llm_baselines
from ocean_peft.evaluator import evaluate_predictions, extract_json_object
from ocean_peft.schema import (
    REQUIRED_KEYS,
    SYSTEM_PROMPT,
    build_diagnostic_target,
    build_few_shot_messages,
    format_user_prompt,
)

__all__ = [
    "REQUIRED_KEYS",
    "SYSTEM_PROMPT",
    "build_diagnostic_target",
    "build_few_shot_messages",
    "format_user_prompt",
    "extract_json_object",
    "evaluate_predictions",
    "RuleBasedBaseline",
    "DecisionTreeBaseline",
    "run_non_llm_baselines",
]
