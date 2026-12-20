"""Tests for the synthetic SMS data generator."""

from __future__ import annotations

import random

from src.data.generate import (
    HELDOUT_MERCHANTS,
    TEMPLATES,
    TRAIN_MERCHANTS,
    generate_dataset,
    generate_example,
)
from src.schema import TransactionRecord


def test_template_count_and_bank_families() -> None:
    assert 40 <= len(TEMPLATES) <= 60
    bank_families = {t.bank_style for t in TEMPLATES}
    assert len(bank_families) >= 8


def test_every_template_emits_valid_schema_and_matching_values() -> None:
    rng = random.Random(123)
    for idx, tmpl in enumerate(TEMPLATES):
        ex = generate_example(rng, tmpl, idx)
        record = TransactionRecord.model_validate(ex["label"])
        assert record.is_transaction == tmpl.is_transaction
        if record.is_transaction:
            assert record.type == tmpl.tx_type
            assert record.payment_mode == tmpl.payment_mode
            if record.merchant is not None:
                assert record.merchant in ex["text"]
            if record.amount is not None:
                # Either integer or formatted decimal appears in text
                amt_int = str(int(round(record.amount)))
                assert (amt_int in ex["text"].replace(",", "")) or (
                    f"{record.amount:.2f}" in ex["text"].replace(",", "")
                )
        else:
            assert record.amount is None
            assert record.type is None
            assert record.merchant is None
            assert record.date is None
            assert record.payment_mode is None
            assert record.category is None


def test_deterministic_seed() -> None:
    d1 = generate_dataset(total_examples=100, seed=77)
    d2 = generate_dataset(total_examples=100, seed=77)
    assert d1 == d2


def test_merchant_pools_are_disjoint() -> None:
    train_set = {m for ms in TRAIN_MERCHANTS.values() for m in ms}
    heldout_set = {m for ms in HELDOUT_MERCHANTS.values() for m in ms}
    assert train_set.isdisjoint(heldout_set)


def test_non_transaction_ratio_approx_15_percent() -> None:
    data = generate_dataset(total_examples=1000, seed=42, non_tx_ratio=0.15)
    nontx = sum(1 for row in data if not row["label"]["is_transaction"])
    ratio = nontx / len(data)
    assert 0.11 <= ratio <= 0.19
