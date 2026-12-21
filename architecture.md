# System Architecture

This document describes the architecture, data flow, module boundaries, and design trade-offs of the SMS-to-JSON extraction pipeline for Indian bank and UPI messages.

---

## 1. High-Level Overview

The system is structured as five decoupled stages sharing a single canonical Pydantic v2 schema (`TransactionRecord` in `src/schema.py`):

```text
[1. Data Generation] ---> [2. Leakage-Free Splitting] ---> [3. Modelling & Baselines]
                                                                    |
[5. Serving API] <--- [4. Evaluation & Reporting] <-----------------+
```

Every stage is invoked through a single deterministic entry point (`Makefile` / `scripts/*.py`) with fixed random seeds (`--seed 42`) and explicit artifact outputs.

---

## 2. Canonical Schema Layer (`src/schema.py`)

`TransactionRecord` is the single source of truth across data generation, baseline parsing, evaluation, and API validation.

- **Fields:**
  - `is_transaction` (`bool`): `false` for OTPs, promotional messages, balance alerts, and KYC reminders.
  - `amount` (`float | None`): Non-negative float rounded to 2 decimal places (`Rs.450.00`, `INR 1,250.50`, `Rs 450`, `Rs.450/-`).
  - `type` (`"debit" | "credit" | None`)
  - `merchant` (`str | None`): Payee or payer name, trimmed and single-spaced with original casing preserved.
  - `date` (`str | None`): ISO `YYYY-MM-DD` when an explicit year is present; `null` when the year is omitted rather than inferring a year.
  - `payment_mode` (`"UPI" | "card" | "NEFT" | "IMPS" | "ATM" | "other" | None`)
  - `category` (`"food" | "groceries" | "shopping" | "travel" | "bills" | "entertainment" | "transfer" | "other" | None`)
- **Schema Invariants:**
  - `extra="forbid"` rejects unexpected keys in model outputs.
  - A model validator enforces that when `is_transaction` is `false`, all six remaining fields must be `null`.

---

## 3. Data Generation and Splitting (`src/data/`)

### 3.1 Synthetic Generator (`src/data/generate.py`)
- Uses 50 templates across 10 bank-style families (`HDFC_STYLE`, `ICICI_STYLE`, `SBI_STYLE`, `AXIS_STYLE`, `KOTAK_STYLE`, `UPI_APP_A`, `UPI_APP_B`, `YES_STYLE`, `INDUS_STYLE`, `BOB_STYLE`).
- Samples structured attributes first and constructs the ground-truth `TransactionRecord` directly from those sampled values before rendering text, avoiding label-parsing circularity.
- Injects controlled noise: extra whitespace, casing changes (uppercase/lowercase with consistent merchant casing), missing trailing periods, truncated tails, and minor boilerplate typos.
- Reserves ~15% of generated examples for non-transaction messages.

### 3.2 Zero-Leakage Splitting (`src/data/splits.py`)
Random splitting across template-generated data leaks bank phrasing and merchant names into the test set. The splitter enforces structural isolation:

- **`train` (2,112) and `val` (288):** Drawn exclusively from 7 bank-style families and `TRAIN_MERCHANTS`.
- **`test_heldout_templates` (600):** Drawn exclusively from 3 unseen bank-style families (`YES_STYLE`, `INDUS_STYLE`, `BOB_STYLE`) and `HELDOUT_MERCHANTS`.
- **`test_hand_written` (`data/hand_written/test.jsonl`):** User-authored synthetic messages kept completely separate from training and hyperparameter tuning.
- **Verification:** `check_no_leakage()` and `tests/test_splits.py` assert disjoint `template_id`, `bank_style`, and `merchant` sets between training and test splits.

---

## 4. Baselines and Fine-Tuning (`src/baselines/`, `src/train/`)

### 4.1 Baselines
- **Regex Parser (`src/baselines/regex_parser.py`):** Deterministic rule-based baseline using non-transaction filters, action-verb detection (disambiguating `"Credit Card"` spend as `"debit"`), currency/date normalisation, boundary-based merchant extraction, and keyword-to-category lookup.
- **Prompted Base (`src/baselines/prompted_base.py`):** `Qwen/Qwen2.5-1.5B-Instruct` evaluated with a system schema prompt and 3 few-shot examples without weight updates.

### 4.2 Fine-Tuning (`src/train/train_qlora.py`, `src/train/train_lora.py`)
- **Base Model:** `Qwen/Qwen2.5-1.5B-Instruct` (Apache 2.0, ungated, fits on a single 15 GB T4 GPU).
- **4-bit QLoRA:** NF4 quantisation with double quantisation (`bitsandbytes`), LoRA `r=16`, `alpha=32` targeting attention and MLP projections (`q_proj`, `k_proj`, `v_proj`, `o_proj`, `gate_proj`, `up_proj`, `down_proj`).
- **16-bit LoRA:** Identical hyperparameters, dataset, and seed without 4-bit quantisation to isolate the accuracy, training-time, and peak-VRAM impact of quantisation.
- **Training Objective:** `DataCollatorForCompletionOnlyLM` masks prompt tokens so cross-entropy loss is computed strictly on the assistant JSON completion.
- **Early Stopping & Metadata:** Monitors `eval_loss` on the validation split and writes `training_metadata.json` with hyperparameters, seed, dataset SHA-256 digests, training duration, peak GPU memory, and library versions.

---

## 5. Evaluation and Reporting (`src/eval/`, `scripts/`)

`scripts/evaluate.py` runs each model on `test_heldout_templates` and `test_hand_written`, computing:
- `valid_json_rate`: Fraction of outputs that parse as JSON and pass `TransactionRecord` validation.
- Per-field precision, recall, F1, and exact match across all 7 schema fields (`src/eval/metrics.py`).
- Micro-averaged field F1 and `full_record_exact_match`.
- Mean per-message latency (ms) and peak GPU memory (MB).

`scripts/build_report.py` reads `reports/metrics.json` and per-example prediction logs to generate `reports/results_tables.md` and `reports/error_examples.md`, preventing manual transcription errors.

---

## 6. Serving Layer (`src/serve/api.py`, `Dockerfile`)

The FastAPI service loads the configured backend (`hf` or `regex` via `SMS_MODEL_BACKEND`) once during application lifespan startup:

- `GET /`: Minimal HTML page for interactive message testing.
- `GET /health`: Reports service status, active model name, and adapter version.
- `POST /parse`: Validates input length (1 to 1,000 characters), runs inference, and validates the output against `TransactionRecord`. If the model emits malformed JSON or violates schema constraints, the endpoint returns HTTP `502` with a diagnostic preview rather than returning a partial or guessed payload.
