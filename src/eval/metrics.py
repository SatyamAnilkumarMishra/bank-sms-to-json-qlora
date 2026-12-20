"""Evaluation metrics for SMS-to-JSON extraction."""

from __future__ import annotations

import json
import re
from typing import Any

from pydantic import ValidationError

from src.schema import TransactionRecord

FIELDS: tuple[str, ...] = (
    "is_transaction",
    "amount",
    "type",
    "merchant",
    "date",
    "payment_mode",
    "category",
)


def parse_model_output(raw_output: str | dict[str, Any] | TransactionRecord) -> TransactionRecord | None:
    """Parse raw model output (JSON string, dict, or TransactionRecord) into TransactionRecord.

    Returns None if the output is not valid JSON or violates the Pydantic schema.
    """
    if isinstance(raw_output, TransactionRecord):
        return raw_output
    if isinstance(raw_output, dict):
        try:
            return TransactionRecord.model_validate(raw_output)
        except ValidationError:
            return None

    text = raw_output.strip()
    # Strip optional markdown code fences if present
    fence_match = re.match(r"^```(?:json)?\s*(.*?)\s*```$", text, flags=re.DOTALL | re.IGNORECASE)
    if fence_match:
        text = fence_match.group(1).strip()

    try:
        data = json.loads(text)
    except json.JSONDecodeError:
        return None

    if not isinstance(data, dict):
        return None

    try:
        return TransactionRecord.model_validate(data)
    except ValidationError:
        return None


def _values_equal(field: str, gold_val: Any, pred_val: Any) -> bool:
    if gold_val is None and pred_val is None:
        return True
    if gold_val is None or pred_val is None:
        return False
    if field == "amount":
        return abs(float(gold_val) - float(pred_val)) < 1e-6
    if field == "merchant":
        return str(gold_val).strip().lower() == str(pred_val).strip().lower()
    return gold_val == pred_val


def _compute_prf(tp: int, fp: int, fn: int) -> dict[str, float]:
    if tp == 0 and fp == 0 and fn == 0:
        return {"precision": 1.0, "recall": 1.0, "f1": 1.0, "tp": 0, "fp": 0, "fn": 0}
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
    return {
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(f1, 4),
        "tp": tp,
        "fp": fp,
        "fn": fn,
    }


def evaluate_predictions(
    golds: list[dict[str, Any] | TransactionRecord],
    preds: list[str | dict[str, Any] | TransactionRecord],
    latencies_ms: list[float] | None = None,
    peak_gpu_mem_mb: float | None = None,
) -> dict[str, Any]:
    """Compute valid_json_rate, per-field exact match & F1, micro F1, and full-record exact match."""
    if len(golds) != len(preds):
        raise ValueError(f"Length mismatch: {len(golds)} golds vs {len(preds)} preds")
    n = len(golds)
    if n == 0:
        raise ValueError("Cannot evaluate on empty dataset")

    gold_records = [
        g if isinstance(g, TransactionRecord) else TransactionRecord.model_validate(g)
        for g in golds
    ]
    pred_records = [parse_model_output(p) for p in preds]

    valid_count = sum(1 for p in pred_records if p is not None)
    valid_json_rate = valid_count / n

    field_em_counts = {f: 0 for f in FIELDS}
    counts = {f: {"tp": 0, "fp": 0, "fn": 0} for f in FIELDS}
    full_exact_matches = 0

    for gold, pred in zip(gold_records, pred_records):
        if pred is None:
            for f in FIELDS:
                g_val = getattr(gold, f)
                if f == "is_transaction":
                    if g_val is True:
                        counts[f]["fn"] += 1
                elif g_val is not None:
                    counts[f]["fn"] += 1
            continue

        all_match = True
        for f in FIELDS:
            g_val = getattr(gold, f)
            p_val = getattr(pred, f)
            matched = _values_equal(f, g_val, p_val)
            if matched:
                field_em_counts[f] += 1
            else:
                all_match = False

            if f == "is_transaction":
                if g_val is True and p_val is True:
                    counts[f]["tp"] += 1
                elif g_val is False and p_val is True:
                    counts[f]["fp"] += 1
                elif g_val is True and p_val is False:
                    counts[f]["fn"] += 1
            else:
                if g_val is not None and p_val is not None:
                    if matched:
                        counts[f]["tp"] += 1
                    else:
                        counts[f]["fp"] += 1
                        counts[f]["fn"] += 1
                elif g_val is None and p_val is not None:
                    counts[f]["fp"] += 1
                elif g_val is not None and p_val is None:
                    counts[f]["fn"] += 1

        if all_match:
            full_exact_matches += 1

    per_field = {}
    total_tp = 0
    total_fp = 0
    total_fn = 0
    for f in FIELDS:
        c = counts[f]
        total_tp += c["tp"]
        total_fp += c["fp"]
        total_fn += c["fn"]
        prf = _compute_prf(c["tp"], c["fp"], c["fn"])
        prf["exact_match"] = round(field_em_counts[f] / n, 4)
        per_field[f] = prf

    micro = _compute_prf(total_tp, total_fp, total_fn)

    avg_latency_ms = (
        round(sum(latencies_ms) / len(latencies_ms), 3) if latencies_ms else None
    )

    return {
        "num_examples": n,
        "valid_json_rate": round(valid_json_rate, 4),
        "full_record_exact_match": round(full_exact_matches / n, 4),
        "micro_f1": micro["f1"],
        "micro_precision": micro["precision"],
        "micro_recall": micro["recall"],
        "per_field": per_field,
        "avg_latency_ms": avg_latency_ms,
        "peak_gpu_mem_mb": round(peak_gpu_mem_mb, 2) if peak_gpu_mem_mb is not None else None,
    }
