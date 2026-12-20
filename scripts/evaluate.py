"""Evaluate regex, prompted base, LoRA, and QLoRA on held-out and hand-written test sets."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.baselines.prompted_base import run_prompted_base
from src.baselines.regex_parser import parse_sms_regex
from src.data.splits import read_jsonl
from src.eval.metrics import evaluate_predictions
from src.train.common import SYSTEM_PROMPT


def _eval_regex(rows: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], list[float], float]:
    preds: list[dict[str, Any]] = []
    latencies: list[float] = []
    for row in rows:
        t0 = time.perf_counter()
        rec = parse_sms_regex(row["text"])
        latencies.append((time.perf_counter() - t0) * 1000.0)
        preds.append(rec.model_dump())
    return preds, latencies, 0.0


def _eval_adapter(
    rows: list[dict[str, Any]],
    base_model: str,
    adapter_dir: Path,
    load_in_4bit: bool,
) -> tuple[list[str], list[float], float]:
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    tokenizer = AutoTokenizer.from_pretrained(base_model)
    kwargs: dict[str, Any] = {"device_map": "auto"}
    if load_in_4bit:
        kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16,
            bnb_4bit_use_double_quant=True,
        )
    else:
        kwargs["torch_dtype"] = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16

    base = AutoModelForCausalLM.from_pretrained(base_model, **kwargs)
    model = PeftModel.from_pretrained(base, str(adapter_dir))
    model.eval()

    preds: list[str] = []
    latencies: list[float] = []
    for row in rows:
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": row["text"]},
        ]
        prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
        t0 = time.perf_counter()
        with torch.no_grad():
            gen = model.generate(
                **inputs,
                max_new_tokens=192,
                do_sample=False,
                pad_token_id=tokenizer.eos_token_id,
            )
        latencies.append((time.perf_counter() - t0) * 1000.0)
        new_tokens = gen[0][inputs["input_ids"].shape[1] :]
        preds.append(tokenizer.decode(new_tokens, skip_special_tokens=True).strip())

    peak_mb = (
        torch.cuda.max_memory_allocated() / (1024 * 1024)
        if torch.cuda.is_available()
        else 0.0
    )
    return preds, latencies, peak_mb


def main() -> None:
    parser = argparse.ArgumentParser(description="Run evaluation across models and test splits.")
    parser.add_argument("--base-model", type=str, default="Qwen/Qwen2.5-1.5B-Instruct")
    parser.add_argument(
        "--models",
        nargs="+",
        default=["regex", "prompted_base", "lora", "qlora"],
        choices=["regex", "prompted_base", "lora", "qlora"],
    )
    parser.add_argument("--heldout-file", type=Path, default=Path("data/generated/test_heldout_templates.jsonl"))
    parser.add_argument("--handwritten-file", type=Path, default=Path("data/hand_written/test.jsonl"))
    parser.add_argument("--reports-dir", type=Path, default=Path("reports"))
    args = parser.parse_args()

    args.reports_dir.mkdir(parents=True, exist_ok=True)
    splits: dict[str, list[dict[str, Any]]] = {}

    heldout = read_jsonl(args.heldout_file)
    if heldout:
        splits["test_heldout_templates"] = heldout
    handwritten = read_jsonl(args.handwritten_file)
    if handwritten:
        splits["test_hand_written"] = handwritten
    else:
        print(f"Note: {args.handwritten_file} is empty; skipping test_hand_written.")

    all_results: dict[str, dict[str, Any]] = {}

    for split_name, rows in splits.items():
        all_results[split_name] = {}
        golds = [r["label"] for r in rows]
        texts = [r["text"] for r in rows]

        for model_name in args.models:
            if model_name == "regex":
                preds, latencies, peak_mb = _eval_regex(rows)
            elif model_name == "prompted_base":
                preds, latencies, peak_mb = run_prompted_base(texts, model_name=args.base_model)
            elif model_name == "lora":
                adapter_dir = Path("adapters/lora")
                if not adapter_dir.exists():
                    print(f"Skipping lora: {adapter_dir} not found.")
                    continue
                preds, latencies, peak_mb = _eval_adapter(rows, args.base_model, adapter_dir, load_in_4bit=False)
            elif model_name == "qlora":
                adapter_dir = Path("adapters/qlora")
                if not adapter_dir.exists():
                    print(f"Skipping qlora: {adapter_dir} not found.")
                    continue
                preds, latencies, peak_mb = _eval_adapter(rows, args.base_model, adapter_dir, load_in_4bit=True)
            else:
                continue

            metrics = evaluate_predictions(
                golds=golds,
                preds=preds,
                latencies_ms=latencies,
                peak_gpu_mem_mb=peak_mb,
            )
            all_results[split_name][model_name] = metrics

            pred_path = args.reports_dir / f"predictions_{split_name}_{model_name}.jsonl"
            with pred_path.open("w", encoding="utf-8") as f:
                for row, pred in zip(rows, preds):
                    f.write(
                        json.dumps(
                            {"id": row.get("id"), "text": row["text"], "expected": row["label"], "predicted": pred},
                            ensure_ascii=False,
                        )
                        + "\n"
                    )
            print(f"[{split_name}] {model_name}: valid_json={metrics['valid_json_rate']}, micro_f1={metrics['micro_f1']}, exact={metrics['full_record_exact_match']}")

    metrics_path = args.reports_dir / "metrics.json"
    metrics_path.write_text(json.dumps(all_results, indent=2), encoding="utf-8")
    print(f"Saved metrics -> {metrics_path}")


if __name__ == "__main__":
    main()
