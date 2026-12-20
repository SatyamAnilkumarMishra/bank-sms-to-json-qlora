"""Build markdown results tables and error analysis from reports/metrics.json."""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data.splits import read_jsonl
from src.eval.metrics import FIELDS, parse_model_output

MODEL_ORDER = ["regex", "prompted_base", "lora", "qlora"]
MODEL_LABELS = {
    "regex": "Regex baseline",
    "prompted_base": "Prompted base",
    "lora": "LoRA (16-bit)",
    "qlora": "QLoRA (4-bit)",
}


def _format_split_table(split_name: str, split_metrics: dict[str, Any]) -> str:
    lines = [
        f"### {split_name}",
        "",
        "| Model | Valid JSON | Micro F1 | Exact Match | Amount F1 | Type F1 | Merchant F1 | Date F1 | Mode F1 | Category F1 | Latency (ms) | Peak GPU (MB) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for m in MODEL_ORDER:
        if m not in split_metrics:
            continue
        r = split_metrics[m]
        pf = r["per_field"]
        lat = f"{r['avg_latency_ms']:.1f}" if r.get("avg_latency_ms") is not None else "N/A"
        mem = f"{r['peak_gpu_mem_mb']:.1f}" if r.get("peak_gpu_mem_mb") is not None else "N/A"
        lines.append(
            f"| {MODEL_LABELS.get(m, m)} "
            f"| {r['valid_json_rate']:.4f} "
            f"| {r['micro_f1']:.4f} "
            f"| {r['full_record_exact_match']:.4f} "
            f"| {pf['amount']['f1']:.4f} "
            f"| {pf['type']['f1']:.4f} "
            f"| {pf['merchant']['f1']:.4f} "
            f"| {pf['date']['f1']:.4f} "
            f"| {pf['payment_mode']['f1']:.4f} "
            f"| {pf['category']['f1']:.4f} "
            f"| {lat} "
            f"| {mem} |"
        )
    lines.append("")
    return "\n".join(lines)


def _build_error_examples(reports_dir: Path, split_name: str, model_name: str, limit: int = 15) -> str:
    pred_path = reports_dir / f"predictions_{split_name}_{model_name}.jsonl"
    rows = read_jsonl(pred_path)
    if not rows:
        return f"No predictions found at `{pred_path}`.\n"

    field_failures: Counter[str] = Counter()
    failures: list[dict[str, Any]] = []

    for row in rows:
        expected = row["expected"]
        parsed = parse_model_output(row["predicted"])
        if parsed is None:
            field_failures["invalid_json"] += 1
            failures.append(row)
            continue

        pred_dict = parsed.model_dump()
        mismatched = []
        for f in FIELDS:
            if expected.get(f) != pred_dict.get(f):
                # case-insensitive check for merchant
                if (
                    f == "merchant"
                    and isinstance(expected.get(f), str)
                    and isinstance(pred_dict.get(f), str)
                    and expected[f].strip().lower() == pred_dict[f].strip().lower()
                ):
                    continue
                field_failures[f] += 1
                mismatched.append(f)
        if mismatched:
            row["_mismatched"] = mismatched
            failures.append(row)

    lines = [
        f"## Error Analysis ({split_name} — {MODEL_LABELS.get(model_name, model_name)})",
        "",
        f"Total examples: {len(rows)} | Total imperfect records: {len(failures)}",
        "",
        "### Failure Counts by Field",
        "",
        "| Failure Type | Count | Rate |",
        "|---|---:|---:|",
    ]
    for key, cnt in field_failures.most_common():
        lines.append(f"| `{key}` | {cnt} | {cnt / len(rows):.4f} |")

    lines.extend(["", f"### Sample Failure Examples (up to {limit})", ""])
    for idx, row in enumerate(failures[:limit], start=1):
        lines.append(f"#### Example {idx} (`{row.get('id', 'n/a')}`)")
        lines.append(f"- **Input:** `{row['text']}`")
        lines.append(f"- **Expected:** `{json.dumps(row['expected'], ensure_ascii=False)}`")
        lines.append(f"- **Predicted:** `{json.dumps(row['predicted'], ensure_ascii=False) if isinstance(row['predicted'], dict) else row['predicted']}`")
        if "_mismatched" in row:
            lines.append(f"- **Mismatched fields:** {', '.join(row['_mismatched'])}")
        lines.append("")

    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate markdown results and error analysis.")
    parser.add_argument("--reports-dir", type=Path, default=Path("reports"))
    args = parser.parse_args()

    metrics_path = args.reports_dir / "metrics.json"
    if not metrics_path.exists():
        raise FileNotFoundError(f"{metrics_path} not found. Run `make eval` first.")

    metrics = json.loads(metrics_path.read_text(encoding="utf-8"))

    tables_md = ["# Evaluation Results", ""]
    for split_name, split_metrics in metrics.items():
        if split_metrics:
            tables_md.append(_format_split_table(split_name, split_metrics))

    results_path = args.reports_dir / "results_tables.md"
    results_path.write_text("\n".join(tables_md), encoding="utf-8")
    print(f"Wrote {results_path}")

    error_sections = ["# Error Examples", ""]
    for split_name in metrics:
        # Prefer qlora if evaluated, else fallback to regex
        target_model = "qlora" if "qlora" in metrics[split_name] else next(iter(metrics[split_name]), None)
        if target_model:
            error_sections.append(_build_error_examples(args.reports_dir, split_name, target_model))

    error_path = args.reports_dir / "error_examples.md"
    error_path.write_text("\n".join(error_sections), encoding="utf-8")
    print(f"Wrote {error_path}")


if __name__ == "__main__":
    main()
