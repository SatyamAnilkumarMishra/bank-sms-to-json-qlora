"""Tests for dataset splitting and zero-leakage guarantees."""

from __future__ import annotations

import pytest

from src.data.generate import generate_dataset
from src.data.splits import check_no_leakage, split_dataset


def test_splits_have_zero_template_bank_or_merchant_leakage() -> None:
    examples = generate_dataset(total_examples=500, seed=42)
    train, val, test_heldout = split_dataset(examples, val_ratio=0.12, seed=42)

    assert len(train) > 0
    assert len(val) > 0
    assert len(test_heldout) > 0

    check_no_leakage(train, test_heldout)
    check_no_leakage(val, test_heldout)


def test_leakage_detector_catches_template_overlap() -> None:
    examples = generate_dataset(total_examples=100, seed=42)
    train, _, test_heldout = split_dataset(examples, val_ratio=0.12, seed=42)
    leaked_test = test_heldout + [train[0]]

    with pytest.raises(AssertionError):
        check_no_leakage(train, leaked_test)
