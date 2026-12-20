---
language:
- en
license: apache-2.0
base_model: Qwen/Qwen2.5-1.5B-Instruct
tags:
- qlora
- peft
- sms-parsing
- structured-output
- indian-banking
---

# Qwen2.5-1.5B-Instruct QLoRA — Indian Bank & UPI SMS to JSON

This LoRA/QLoRA adapter fine-tunes `Qwen/Qwen2.5-1.5B-Instruct` to extract structured transaction JSON from Indian bank and UPI SMS messages.

## Training Data
- **100% synthetic data** generated from 50 templates across 10 bank-style families (`src/data/generate.py`), with template-disjoint and merchant-disjoint splits.
- No real personal SMS messages, account numbers, or phone numbers were used.

## Intended Use
- Educational / portfolio demonstration of structured extraction with QLoRA vs. regex and prompted baselines.
- Evaluated on held-out templates and a hand-written set.

## Limitations
- Trained only on synthetic English-language Indian bank/UPI SMS templates.
- Does not cover regional languages, multi-line statements, or real-world carrier/bank edge cases not present in the template or hand-written sets.
- Dates without an explicit year are mapped to `null` rather than inferred.
