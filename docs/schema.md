# Output Schema & Normalisation Rules

All models, baselines, data generators, evaluators, and API endpoints share the single Pydantic model `TransactionRecord` defined in `src/schema.py`.

## JSON Output Format

A single JSON object with no surrounding markdown or commentary:

```json
{
  "is_transaction": true,
  "amount": 450.0,
  "type": "debit",
  "merchant": "Swiggy",
  "date": "2024-12-05",
  "payment_mode": "UPI",
  "category": "food"
}
```

## Field Definitions

| Field | Type | Allowed Values / Format | Notes |
|---|---|---|---|
| `is_transaction` | `boolean` | `true` \| `false` | `false` for OTPs, promos, balance alerts, KYC reminders, etc. |
| `amount` | `number \| null` | Non-negative float, rounded to 2 decimals | `null` when `is_transaction` is `false` or amount is absent. |
| `type` | `string \| null` | `"debit"` \| `"credit"` \| `null` | `null` when `is_transaction` is `false`. |
| `merchant` | `string \| null` | Trimmed, single-spaced string or `null` | Payee or payer name as it appears in the SMS. |
| `date` | `string \| null` | ISO `YYYY-MM-DD` or `null` | **If the message has no year, use `null` rather than guessing.** |
| `payment_mode` | `string \| null` | `"UPI"` \| `"card"` \| `"NEFT"` \| `"IMPS"` \| `"ATM"` \| `"other"` \| `null` | `null` when `is_transaction` is `false`. |
| `category` | `string \| null` | `"food"` \| `"groceries"` \| `"shopping"` \| `"travel"` \| `"bills"` \| `"entertainment"` \| `"transfer"` \| `"other"` \| `null` | `null` when `is_transaction` is `false`. |

## Global Invariant

- **Non-transaction rule:** Whenever `is_transaction` is `false`, all other 6 fields (`amount`, `type`, `merchant`, `date`, `payment_mode`, `category`) **must** be `null`.

## Normalisation Rules

### 1. Amount Normalisation
- Strip currency prefixes (`Rs.`, `Rs`, `INR`, case-insensitive) and trailing `/-`.
- Remove thousands-separator commas (e.g., `INR 1,250.50` -> `1250.50`).
- Round to 2 decimal places (`Rs 450` -> `450.0`).

### 2. Date Normalisation
- Convert explicit dates with a year to ISO `YYYY-MM-DD`:
  - `05-Dec-24` -> `2024-12-05`
  - `05/12/2024` -> `2024-12-05`
  - `5 Dec 2024` -> `2024-12-05`
  - `2024-12-05` -> `2024-12-05`
- **No-year rule:** Dates without a year (e.g., `05-Dec`, `05/12`) must be emitted as `null`. Never infer the current year or a default year.

### 3. Merchant Normalisation
- Trim leading/trailing whitespace and collapse internal repeated spaces to a single space.
- Preserve casing as it appears in the message (e.g., `SWIGGY`, `BigBasket`, `Airtel`).
