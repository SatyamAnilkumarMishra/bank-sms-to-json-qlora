"""Prompted base-model baseline (zero fine-tuning, few-shot prompt with schema)."""

from __future__ import annotations

import time
from typing import Any

from src.train.common import SYSTEM_PROMPT

FEW_SHOT_EXAMPLES: list[tuple[str, str]] = [
    (
        "Amt Sent Rs.450.00 from HDFC Bank A/c XX1234 on 05-Dec-24 to Swiggy via UPI Ref 123456789012.",
        '{"is_transaction": true, "amount": 450.0, "type": "debit", "merchant": "Swiggy", "date": "2024-12-05", "payment_mode": "UPI", "category": "food"}',
    ),
    (
        "482910 is your OTP for HDFC Bank NetBanking txn of INR 2,500.00. Valid for 5 mins. Do not share.",
        '{"is_transaction": false, "amount": null, "type": null, "merchant": null, "date": null, "payment_mode": null, "category": null}',
    ),
    (
        "Your A/c XX9988 is credited by Rs 3500 on 05-Dec by Aarav Sharma UPI Ref 987654321012 -SBI",
        '{"is_transaction": true, "amount": 3500.0, "type": "credit", "merchant": "Aarav Sharma", "date": null, "payment_mode": "UPI", "category": "transfer"}',
    ),
]


def build_few_shot_messages(sms_text: str) -> list[dict[str, str]]:
    messages: list[dict[str, str]] = [{"role": "system", "content": SYSTEM_PROMPT}]
    for user_ex, assistant_ex in FEW_SHOT_EXAMPLES:
        messages.append({"role": "user", "content": user_ex})
        messages.append({"role": "assistant", "content": assistant_ex})
    messages.append({"role": "user", "content": sms_text})
    return messages


def run_prompted_base(
    texts: list[str],
    model_name: str = "Qwen/Qwen2.5-1.5B-Instruct",
    max_new_tokens: int = 192,
) -> tuple[list[str], list[float], float]:
    """Run few-shot inference with the un-tuned base model.

    Returns (raw_outputs, latencies_ms, peak_gpu_mem_mb).
    """
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        device_map="auto",
        torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
    )
    model.eval()

    outputs: list[str] = []
    latencies: list[float] = []

    for text in texts:
        messages = build_few_shot_messages(text)
        prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
        t0 = time.perf_counter()
        with torch.no_grad():
            gen = model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                pad_token_id=tokenizer.eos_token_id,
            )
        latencies.append((time.perf_counter() - t0) * 1000.0)
        new_tokens = gen[0][inputs["input_ids"].shape[1] :]
        outputs.append(tokenizer.decode(new_tokens, skip_special_tokens=True).strip())

    peak_mb = (
        torch.cuda.max_memory_allocated() / (1024 * 1024)
        if torch.cuda.is_available()
        else 0.0
    )
    return outputs, latencies, peak_mb
