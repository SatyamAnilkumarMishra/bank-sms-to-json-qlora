"""Generate synthetic dataset and write template-disjoint splits."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data.generate import generate_dataset
from src.data.splits import check_no_leakage, split_dataset, write_jsonl


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate and split synthetic SMS dataset.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--num-examples", type=int, default=3000)
    parser.add_argument("--val-ratio", type=float, default=0.12)
    parser.add_argument("--heldout-ratio", type=float, default=0.20)
    parser.add_argument("--out-dir", type=Path, default=Path("data/generated"))
    args = parser.parse_args()

    examples = generate_dataset(
        total_examples=args.num_examples,
        seed=args.seed,
        heldout_ratio=args.heldout_ratio,
    )
    train, val, test_heldout = split_dataset(
        examples,
        val_ratio=args.val_ratio,
        seed=args.seed,
    )
    check_no_leakage(train, test_heldout)

    hashes = {
        "train.jsonl": write_jsonl(train, args.out_dir / "train.jsonl"),
        "val.jsonl": write_jsonl(val, args.out_dir / "val.jsonl"),
        "test_heldout_templates.jsonl": write_jsonl(
            test_heldout, args.out_dir / "test_heldout_templates.jsonl"
        ),
    }

    manifest = {
        "seed": args.seed,
        "num_examples": args.num_examples,
        "counts": {
            "train": len(train),
            "val": len(val),
            "test_heldout_templates": len(test_heldout),
        },
        "sha256": hashes,
    }
    manifest_path = args.out_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"Wrote splits to {args.out_dir}: {manifest['counts']}")


if __name__ == "__main__":
    main()
