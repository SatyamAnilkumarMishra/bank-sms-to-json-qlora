"""Hand-computed tests for evaluation metrics."""

from __future__ import annotations

import json

import pytest

from src.eval.metrics import evaluate_predictions, parse_model_output


def test_hand_computed_metrics() -> None:
    gold_1 = {
        "is_transaction": True,
        "amount": 450.0,
        "type": "debit",
        "merchant": "Swiggy",
        "date": "2024-12-05",
        "payment_mode": "UPI",
        "category": "food",
    }
    gold_2 = {
        "is_transaction": False,
        "amount": None,
        "type": None,
        "merchant": None,
        "date": None,
        "payment_mode": None,
        "category": None,
    }

    # Pred 1: exact match on all 7 fields
    pred_1 = json.dumps(gold_1)
    # Pred 2: invalid JSON
    pred_2 = "not valid json {"

    res = evaluate_predictions([gold_1, gold_2], [pred_1, pred_2], latencies_ms=[10.0, 20.0])

    assert res["num_examples"] == 2
    assert res["valid_json_rate"] == 0.5
    assert res["full_record_exact_match"] == 0.5
    assert res["avg_latency_ms"] == 15.0

    # For each field: pred_1 is TP=1, pred_2 has gold=None for nullable fields (so no FN on nullable fields)
    # and gold=False for is_transaction (so no FN on is_transaction).
    # Thus every field has TP=1, FP=0, FN=0 -> F1 = 1.0, exact_match = 0.5
    assert res["per_field"]["amount"]["f1"] == 1.0
    assert res["per_field"]["amount"]["exact_match"] == 0.5
    assert res["micro_f1"] == 1.0


def test_hand_computed_slot_mismatch_f1() -> None:
    gold = {
        "is_transaction": True,
        "amount": 500.0,
        "type": "debit",
        "merchant": "Zomato",
        "date": "2024-11-01",
        "payment_mode": "UPI",
        "category": "food",
    }
    # Wrong merchant ("Swiggy" instead of "Zomato") and wrong category ("other" instead of "food")
    pred = {
        "is_transaction": True,
        "amount": 500.0,
        "type": "debit",
        "merchant": "Swiggy",
        "date": "2024-11-01",
        "payment_mode": "UPI",
        "category": "other",
    }
    res = evaluate_predictions([gold], [pred])
    assert res["valid_json_rate"] == 1.0
    assert res["full_record_exact_match"] == 0.0
    assert res["per_field"]["merchant"]["f1"] == 0.0
    assert res["per_field"]["amount"]["f1"] == 1.0
    # 5 TPs (is_transaction, amount, type, date, payment_mode), 2 FPs, 2 FNs -> F1 = 10 / 14 = 0.7143
    assert res["micro_f1"] == pytest.approx(5 / 7, abs=1e-4)


def test_parse_model_output_rejects_non_tx_with_non_null_fields() -> None:
    bad = json.dumps({"is_transaction": False, "amount": 100.0})
    assert parse_model_output(bad) is None
