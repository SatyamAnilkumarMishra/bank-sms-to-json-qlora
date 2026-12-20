# SMS-to-JSON: Structured Extraction from Indian Bank and UPI Messages

Converting Indian bank and UPI transaction SMS messages into a fixed JSON schema appears straightforward with regular expressions, yet rule-based parsers degrade when banks alter phrasing, reorder fields, or introduce unseen merchant names. This repository implements an end-to-end, reproducible pipeline that fine-tunes `Qwen/Qwen2.5-1.5B-Instruct` with 4-bit QLoRA and benchmarks it against a deterministic regex baseline, a few-shot prompted base model, and a 16-bit LoRA run on both unseen synthetic templates and a separate hand-written test set.

---

## System Pipeline

```text
50 templates across 10 bank-style families (src/data/generate.py)
  |
  v  deterministic generation (--seed 42, noise injection, ~15% non-tx)
template-disjoint & merchant-disjoint splits (src/data/splits.py)
  |---> train (2,112) / val (288)        [7 bank families, TRAIN_MERCHANTS]
  |---> test_heldout_templates (600)     [3 unseen bank families, HELDOUT_MERCHANTS]
  |---> test_hand_written (user-filled)  [data/hand_written/test.jsonl]
  |
  +---> Baselines: regex parser (src/baselines/regex_parser.py) & few-shot prompted base
  +---> Fine-tuning: 4-bit QLoRA & 16-bit LoRA on completions only (src/train/)
  |
  v
Evaluation & report generation (scripts/evaluate.py, scripts/build_report.py)
  |
  v
FastAPI demo service + Docker (src/serve/api.py, Dockerfile)
```

---

## Output Schema and Normalisation

All data generation, baseline parsers, evaluation scripts, and API responses share a single Pydantic v2 model, `TransactionRecord` in [`src/schema.py`](src/schema.py). Detailed normalisation rules are documented in [`docs/schema.md`](docs/schema.md).

| Field | Type | Constraint / Normalisation |
|---|---|---|
| `is_transaction` | `boolean` | `false` for OTPs, promotional messages, balance alerts, and KYC reminders. |
| `amount` | `number \| null` | Parsed from `Rs.450.00`, `INR 1,250.50`, `Rs 450`, `Rs.450/-`, rounded to 2 decimal places. |
| `type` | `string \| null` | `"debit"` \| `"credit"` \| `null`. |
| `merchant` | `string \| null` | Payee or payer name, trimmed and single-spaced with original casing preserved. |
| `date` | `string \| null` | ISO `YYYY-MM-DD` when a year is present; `null` when the year is omitted rather than guessing. |
| `payment_mode` | `string \| null` | `"UPI"` \| `"card"` \| `"NEFT"` \| `"IMPS"` \| `"ATM"` \| `"other"` \| `null`. |
| `category` | `string \| null` | `"food"` \| `"groceries"` \| `"shopping"` \| `"travel"` \| `"bills"` \| `"entertainment"` \| `"transfer"` \| `"other"` \| `null`. |

**Global invariant:** When `is_transaction` is `false`, `TransactionRecord` enforces that all six remaining fields are `null`.

---

## Dataset Design and Leakage Prevention

Random train/test splits over template-generated SMS messages inflate evaluation scores because the model memorises bank-specific phrasing and merchant dictionaries. This project prevents leakage structurally:

1. **Synthetic Training and Validation Data:** [`src/data/generate.py`](src/data/generate.py) generates 3,000 examples (`--seed 42`) from 50 templates across 10 bank-style families. Ground-truth JSON labels are emitted directly from the sampled values before text formatting and noise injection (extra whitespace, casing shifts, missing trailing punctuation, truncated tails, and minor boilerplate typos). All training data is synthetic; no real SMS messages, account numbers, or phone numbers are used.
2. **Disjoint Splits:**
   - `train` (2,112 examples) and `val` (288 examples) draw exclusively from 7 bank-style families (`HDFC_STYLE`, `ICICI_STYLE`, `SBI_STYLE`, `AXIS_STYLE`, `KOTAK_STYLE`, `UPI_APP_A`, `UPI_APP_B`) and `TRAIN_MERCHANTS`.
   - `test_heldout_templates` (600 examples) draws exclusively from 3 unseen bank-style families (`YES_STYLE`, `INDUS_STYLE`, `BOB_STYLE`) and `HELDOUT_MERCHANTS`.
   - [`tests/test_splits.py`](tests/test_splits.py) enforces zero overlap of `template_id`, `bank_style`, and `merchant` across splits.
3. **Hand-Written Test Set:** [`data/hand_written/test.jsonl`](data/hand_written/test.jsonl) is reserved for 100+ user-authored synthetic messages (instructions in [`data/hand_written/README.md`](data/hand_written/README.md)) to measure the gap between synthetic templates and human-written phrasing. It is never used for training or tuning.

---

## Models and Training Setup

- **Base Model:** `Qwen/Qwen2.5-1.5B-Instruct` (Apache 2.0, ungated). Selected for strong structured-output adherence at 1.5B parameters and compatibility with a single 15 GB T4 GPU (Colab/Kaggle).
- **Regex Baseline (`src/baselines/regex_parser.py`):** Hand-written rules and regular expressions covering Indian currency formats, explicit-year dates, transaction direction (including credit-card spend disambiguation), payment mode, merchant extraction, and keyword-based category lookup.
- **Prompted Base Baseline (`src/baselines/prompted_base.py`):** Zero fine-tuning; uses the system schema instruction and 3 few-shot examples.
- **4-bit QLoRA (`src/train/train_qlora.py`):** NF4 quantisation with double quantisation (`bitsandbytes`), LoRA `r=16`, `alpha=32` across attention and MLP projections, trained with `DataCollatorForCompletionOnlyLM` (loss computed on assistant JSON completions only), cosine LR schedule (`2e-4`), 2 epochs, fixed seed (`42`), and early stopping on validation loss.
- **16-bit LoRA (`src/train/train_lora.py`):** Identical dataset, hyperparameters, and seed without 4-bit quantisation to measure accuracy, training time, and peak GPU memory trade-offs against QLoRA.

---

## Evaluation Results

All reported numbers are generated programmatically by [`scripts/evaluate.py`](scripts/evaluate.py) and [`scripts/build_report.py`](scripts/build_report.py) into [`reports/results_tables.md`](reports/results_tables.md).

### `test_heldout_templates` (600 examples, measured)

| Model | Valid JSON | Micro F1 | Exact Match | Amount F1 | Type F1 | Merchant F1 | Date F1 | Mode F1 | Category F1 | Latency (ms) | Peak GPU (MB) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Regex baseline | 1.0000 | 0.8725 | 0.3750 | 1.0000 | 1.0000 | 0.7114 | 1.0000 | 1.0000 | 0.4402 | 0.1 | 0.0 |

> **Pending GPU and Hand-Written Evaluation:** `Prompted base`, `LoRA (16-bit)`, and `QLoRA (4-bit)` rows—along with the `test_hand_written` table—are not yet populated. They will be added after running [`notebooks/02_training_and_comparison.ipynb`](notebooks/02_training_and_comparison.ipynb) on a CUDA GPU with `data/hand_written/test.jsonl` populated.

---

## Error Analysis Summary (Regex Baseline on `test_heldout_templates`)

From [`reports/error_examples.md`](reports/error_examples.md), the regex baseline produced 375 imperfect records out of 600 examples (exact match `0.3750`) despite scoring `1.0000` on `amount`, `type`, `date`, and `payment_mode`:

- **`category` errors (290 / 600, 48.33%):** Unseen merchants in `HELDOUT_MERCHANTS` (such as `Tata Cliq`, `Star Bazaar`, and `Karthik Menon`) are absent from the static keyword dictionary and default to `"other"`.
- **`merchant` errors (152 / 600, 25.33%):** Unseen bank templates introduce boundary patterns that break fixed capture groups:
  - *Prefix leakage (`syn_02401`):* `for upi payment to tata cliq.` -> predicted `"upi payment to tata cliq"` instead of `"tata cliq"`.
  - *ATM prefix capture (`syn_02405`):* `at ATM Connaught Place ATM on 10 Nov 2023.` -> predicted `"ATM Connaught Place ATM"` instead of `"Connaught Place ATM"`.
  - *Preposition/amount collision (`syn_02408`):* `debited by Rs.8071.03/- on 14/06 towards RedBus` -> predicted `"Rs"` instead of `"RedBus"`.

---

## Serving API

[`src/serve/api.py`](src/serve/api.py) provides a FastAPI service that loads the model once at startup and validates all outputs against `TransactionRecord`:

- `GET /` — Minimal HTML demo page for testing individual SMS messages.
- `GET /health` — Returns service status, active model name, and adapter version.
- `POST /parse` — Accepts `{"message": "<text>"}` (1 to 1,000 characters). Returns the validated JSON object, `valid: true`, and `latency_ms`. Returns HTTP `502` if the model emits invalid JSON or fails schema validation rather than returning a partial guess.

---

## Repository Structure

```text
.
├── .github/workflows/ci.yml        # Ruff lint + pytest CI
├── Dockerfile                      # Containerised FastAPI demo
├── Makefile                        # One-command stages: data, train, eval, report, test, api
├── pyproject.toml                  # Project metadata and pytest/ruff configuration
├── requirements.txt                # Pinned runtime, ML, and dev dependencies
├── docs/
│   ├── model_card.md               # Hugging Face adapter model card
│   └── schema.md                   # Schema and normalisation specification
├── data/
│   ├── generated/                  # Gitignored synthetic splits (created by make data)
│   └── hand_written/
│       ├── README.md               # Format and validation guide
│       └── test.jsonl              # User-authored hand-written test set
├── notebooks/
│   ├── 01_data_and_baselines.ipynb
│   ├── 02_training_and_comparison.ipynb
│   └── 03_error_analysis.ipynb
├── reports/
│   ├── metrics.json
│   ├── results_tables.md
│   └── error_examples.md
├── scripts/
│   ├── make_data.py
│   ├── evaluate.py
│   └── build_report.py
├── src/
│   ├── schema.py
│   ├── baselines/
│   │   ├── regex_parser.py
│   │   └── prompted_base.py
│   ├── data/
│   │   ├── generate.py
│   │   └── splits.py
│   ├── eval/
│   │   └── metrics.py
│   ├── serve/
│   │   └── api.py
│   └── train/
│       ├── common.py
│       ├── train_qlora.py
│       └── train_lora.py
└── tests/
    ├── test_api.py
    ├── test_generator.py
    ├── test_metrics.py
    ├── test_regex_parser.py
    └── test_splits.py
```

---

## Reproduction

### Local Setup (Data, Tests, Regex Baseline, and API)

```bash
pip install -r requirements.txt

# Generate deterministic splits (train=2112, val=288, test_heldout_templates=600)
make data

# Run the 21-test suite
make test

# Evaluate the regex baseline and regenerate reports/
python scripts/evaluate.py --models regex
make report

# Start the FastAPI demo using the regex backend (CPU-friendly)
SMS_MODEL_BACKEND=regex make api
```

### GPU Training and Full Evaluation (Colab / Kaggle T4)

Open [`notebooks/02_training_and_comparison.ipynb`](notebooks/02_training_and_comparison.ipynb) on a T4 GPU runtime (or run locally on a CUDA GPU):

```bash
make train        # 4-bit QLoRA (~8-15 min on a T4 GPU)
make train-lora   # 16-bit LoRA comparison
make eval         # Evaluates regex, prompted_base, lora, qlora on both test sets
make report       # Regenerates reports/results_tables.md and reports/error_examples.md
```

### Docker

```bash
docker build -t sms-to-json .
docker run -p 8000:8000 -e SMS_MODEL_BACKEND=regex sms-to-json
```

---

## Limitations

- **Synthetic training data:** Evaluated on held-out templates and a hand-written set; synthetic templates cannot capture all carrier formatting quirks, abbreviations, or multi-line messages found in live bank gateways.
- **India-specific scope:** Currency parsing (`Rs.`, `INR`), payment rails (`UPI`, `NEFT`, `IMPS`, `ATM`), and date formats are tailored to Indian English banking SMS.
- **No real customer messages:** No real personal SMS messages, account numbers, or phone numbers were collected or tested.
- **Demo serving scope:** The FastAPI service and Dockerfile are intended for demonstration and evaluation, not high-throughput serving.
