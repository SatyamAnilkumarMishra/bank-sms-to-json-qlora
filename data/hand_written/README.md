# Hand-Written Test Set Guide (`data/hand_written/test.jsonl`)

This file is intentionally left empty for **you** to fill with at least **100** synthetic/fictionalised Indian bank & UPI SMS messages written by hand in your own words.

> **Important:** Do **not** paste real personal SMS messages, real account numbers, real phone numbers, or real people's names. Invent realistic variations, including messy, truncated, abbreviated, or unusual formats. Never use these messages for training or hyperparameter tuning.

## Format

One JSON object per line (JSONL), matching the schema in `docs/schema.md`:

```json
{"id": "hw_001", "text": "Paid Rs 240 to Chai Sutta Bar via UPI on 14-Nov-24. Ref 431298765432", "label": {"is_transaction": true, "amount": 240.0, "type": "debit", "merchant": "Chai Sutta Bar", "date": "2024-11-14", "payment_mode": "UPI", "category": "food"}}
{"id": "hw_002", "text": "Your OTP is 839201 for card txn of INR 1200. Do not share.", "label": {"is_transaction": false, "amount": null, "type": null, "merchant": null, "date": null, "payment_mode": null, "category": null}}
```

## Checklist Before Evaluation
- At least 100 lines in `data/hand_written/test.jsonl`.
- Include ~15% non-transaction messages (OTPs, promos, balance alerts, KYC reminders).
- Include some messages without a year in the date (expected `date: null`).
- Validate your file against the Pydantic schema with:
  ```bash
  python -c "from pathlib import Path; from src.data.splits import read_jsonl; from src.schema import TransactionRecord; rows = read_jsonl(Path('data/hand_written/test.jsonl')); [TransactionRecord.model_validate(r['label']) for r in rows]; print(f'Validated {len(rows)} hand-written examples')"
  ```
