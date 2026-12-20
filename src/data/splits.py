"""Template-aware dataset splitting and leakage verification."""

from __future__ import annotations

import hashlib
import json
import random
from pathlib import Path

from src.data.generate import HELDOUT_MERCHANTS, TRAIN_MERCHANTS


def split_dataset(
    examples: list[dict],
    val_ratio: float = 0.12,
    seed: int = 42,
) -> tuple[list[dict], list[dict], list[dict]]:
    """Split synthetic examples into (train, val, test_heldout_templates).

    - `train` and `val` only contain `split_group == 'train_val'` templates.
    - `test_heldout_templates` only contains `split_group == 'heldout_test'` templates.
    - Never splits randomly across `train_val` and `heldout_test`.
    """
    rng = random.Random(seed)
    train_val = [ex for ex in examples if ex["split_group"] == "train_val"]
    test_heldout = [ex for ex in examples if ex["split_group"] == "heldout_test"]

    shuffled = list(train_val)
    rng.shuffle(shuffled)
    n_val = int(round(len(shuffled) * val_ratio))
    val = shuffled[:n_val]
    train = shuffled[n_val:]
    return train, val, test_heldout


def write_jsonl(rows: list[dict], path: Path) -> str:
    """Write rows to JSONL and return the SHA256 hex digest of the file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_jsonl(path: Path) -> list[dict]:
    """Read a JSONL file, skipping blank lines."""
    if not path.exists():
        return []
    rows: list[dict] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            stripped = line.strip()
            if not stripped:
                continue
            rows.append(json.loads(stripped))
    return rows


def check_no_leakage(
    train: list[dict],
    test_heldout: list[dict],
    test_hand_written: list[dict] | None = None,
) -> None:
    """Assert zero template_id, bank_style, or merchant overlap between train and test sets."""
    train_templates = {r["template_id"] for r in train}
    heldout_templates = {r["template_id"] for r in test_heldout}
    assert train_templates.isdisjoint(heldout_templates), (
        f"Template leakage: {train_templates & heldout_templates}"
    )

    train_banks = {r["bank_style"] for r in train}
    heldout_banks = {r["bank_style"] for r in test_heldout}
    assert train_banks.isdisjoint(heldout_banks), (
        f"Bank style leakage: {train_banks & heldout_banks}"
    )

    train_merchant_pool = {m.lower() for ms in TRAIN_MERCHANTS.values() for m in ms}
    heldout_merchant_pool = {m.lower() for ms in HELDOUT_MERCHANTS.values() for m in ms}
    assert train_merchant_pool.isdisjoint(heldout_merchant_pool)

    train_merchants_seen = {
        r["label"]["merchant"].lower()
        for r in train
        if r["label"].get("merchant") is not None
    }
    heldout_merchants_seen = {
        r["label"]["merchant"].lower()
        for r in test_heldout
        if r["label"].get("merchant") is not None
    }
    assert train_merchants_seen.isdisjoint(heldout_merchants_seen), (
        f"Merchant leakage: {train_merchants_seen & heldout_merchants_seen}"
    )

    if test_hand_written:
        hw_templates = {r.get("template_id") for r in test_hand_written if r.get("template_id")}
        assert train_templates.isdisjoint(hw_templates)
        train_texts = {r["text"].strip().lower() for r in train}
        hw_texts = {r["text"].strip().lower() for r in test_hand_written}
        assert train_texts.isdisjoint(hw_texts), "Exact text overlap with hand-written test set"
