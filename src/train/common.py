"""Shared training utilities: seeding, prompt formatting, and metadata logging."""

from __future__ import annotations

import hashlib
import importlib.metadata
import json
import random
from pathlib import Path
from typing import Any

import numpy as np

SYSTEM_PROMPT = (
    "You extract Indian bank and UPI transaction details from SMS messages into a single "
    "valid JSON object matching the schema: "
    "{is_transaction, amount, type, merchant, date, payment_mode, category}. "
    "If is_transaction is false, set all other fields to null. "
    "If the date has no year, set date to null. Output JSON only, no extra text."
)


def set_all_seeds(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


def format_chat_example(row: dict[str, Any]) -> dict[str, Any]:
    """Convert a JSONL row into conversational prompt/completion format."""
    target_json = json.dumps(row["label"], ensure_ascii=False)
    return {
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": row["text"]},
            {"role": "assistant", "content": target_json},
        ]
    }


def file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def collect_library_versions() -> dict[str, str]:
    pkgs = ("torch", "transformers", "peft", "trl", "bitsandbytes", "accelerate", "datasets", "pydantic")
    versions: dict[str, str] = {}
    for pkg in pkgs:
        try:
            versions[pkg] = importlib.metadata.version(pkg)
        except importlib.metadata.PackageNotFoundError:
            versions[pkg] = "not-installed"
    return versions


def save_training_metadata(
    out_dir: Path,
    method: str,
    base_model: str,
    seed: int,
    hyperparameters: dict[str, Any],
    train_path: Path,
    val_path: Path,
    train_time_sec: float,
    peak_gpu_mem_mb: float,
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    metadata = {
        "method": method,
        "base_model": base_model,
        "seed": seed,
        "hyperparameters": hyperparameters,
        "dataset": {
            "train_path": str(train_path),
            "train_sha256": file_sha256(train_path),
            "val_path": str(val_path),
            "val_sha256": file_sha256(val_path),
        },
        "train_time_sec": round(train_time_sec, 2),
        "peak_gpu_mem_mb": round(peak_gpu_mem_mb, 2),
        "library_versions": collect_library_versions(),
    }
    (out_dir / "training_metadata.json").write_text(
        json.dumps(metadata, indent=2), encoding="utf-8"
    )
