# Error Examples

## Error Analysis (test_heldout_templates — Regex baseline)

Total examples: 600 | Total imperfect records: 375

### Failure Counts by Field

| Failure Type | Count | Rate |
|---|---:|---:|
| `category` | 290 | 0.4833 |
| `merchant` | 152 | 0.2533 |

### Sample Failure Examples (up to 15)

#### Example 1 (`syn_02401`)
- **Input:** `yes bank: inr 5649 debited from a/c xx5284 on 11-sep for upi payment to tata cliq. ref:916292760112. dial 18001200 ...`
- **Expected:** `{"is_transaction": true, "amount": 5649.0, "type": "debit", "merchant": "tata cliq", "date": null, "payment_mode": "UPI", "category": "shopping"}`
- **Predicted:** `{"is_transaction": true, "amount": 5649.0, "type": "debit", "merchant": "upi payment to tata cliq", "date": null, "payment_mode": "UPI", "category": "other"}`
- **Mismatched fields:** merchant, category

#### Example 2 (`syn_02404`)
- **Input:** `YES BANK: Rs.2911.58/- debited from A/c XX9868 on 24-Oct-23 for UPI payment to Star Bazaar. Ref:159321467464. Dial 18001200 if unauthorised.`
- **Expected:** `{"is_transaction": true, "amount": 2911.58, "type": "debit", "merchant": "Star Bazaar", "date": "2023-10-24", "payment_mode": "UPI", "category": "groceries"}`
- **Predicted:** `{"is_transaction": true, "amount": 2911.58, "type": "debit", "merchant": "UPI payment to Star Bazaar", "date": "2023-10-24", "payment_mode": "UPI", "category": "other"}`
- **Mismatched fields:** merchant, category

#### Example 3 (`syn_02405`)
- **Input:** `Cash withdrawal of Rs.710.00 from IndusInd A/c XX2663 at ATM Connaught Place ATM on 10 Nov 2023.`
- **Expected:** `{"is_transaction": true, "amount": 710.0, "type": "debit", "merchant": "Connaught Place ATM", "date": "2023-11-10", "payment_mode": "ATM", "category": "transfer"}`
- **Predicted:** `{"is_transaction": true, "amount": 710.0, "type": "debit", "merchant": "ATM Connaught Place ATM", "date": "2023-11-10", "payment_mode": "ATM", "category": "transfer"}`
- **Mismatched fields:** merchant

#### Example 4 (`syn_02407`)
- **Input:** `Cash withdrawal of Rs 14317.28 from IndusInd A/c XX4578 at ATM YES Bank ATM on 11-Oct.`
- **Expected:** `{"is_transaction": true, "amount": 14317.28, "type": "debit", "merchant": "YES Bank ATM", "date": null, "payment_mode": "ATM", "category": "transfer"}`
- **Predicted:** `{"is_transaction": true, "amount": 14317.28, "type": "debit", "merchant": "ATM YES Bank ATM", "date": null, "payment_mode": "ATM", "category": "transfer"}`
- **Mismatched fields:** merchant

#### Example 5 (`syn_02408`)
- **Input:** `IndusInd Bank: A/c XX2030 debited by Rs.8071.03/- on 14/06 towards RedBus (UPI Ref 307482101165)`
- **Expected:** `{"is_transaction": true, "amount": 8071.03, "type": "debit", "merchant": "RedBus", "date": null, "payment_mode": "UPI", "category": "travel"}`
- **Predicted:** `{"is_transaction": true, "amount": 8071.03, "type": "debit", "merchant": "Rs", "date": null, "payment_mode": "UPI", "category": "other"}`
- **Mismatched fields:** merchant, category

#### Example 6 (`syn_02409`)
- **Input:** `IndusInd Credit Card XX2692 spent INR 11,091.77  on 10/07/2023 at Karthik Menon. Avl bal limit Rs. 60,000.`
- **Expected:** `{"is_transaction": true, "amount": 11091.77, "type": "debit", "merchant": "Karthik Menon", "date": "2023-07-10", "payment_mode": "card", "category": "transfer"}`
- **Predicted:** `{"is_transaction": true, "amount": 11091.77, "type": "debit", "merchant": "Karthik Menon", "date": "2023-07-10", "payment_mode": "card", "category": "other"}`
- **Mismatched fields:** category

#### Example 7 (`syn_02411`)
- **Input:** `CASH WITHDRAWAL OF INR 11,356.40 FROM INDUSIND A/C XX4751 AT ATM CONNAUGHT PLACE ATM  ON 2023-12-24.`
- **Expected:** `{"is_transaction": true, "amount": 11356.4, "type": "debit", "merchant": "CONNAUGHT PLACE ATM", "date": "2023-12-24", "payment_mode": "ATM", "category": "transfer"}`
- **Predicted:** `{"is_transaction": true, "amount": 11356.4, "type": "debit", "merchant": "ATM CONNAUGHT PLACE ATM", "date": "2023-12-24", "payment_mode": "ATM", "category": "transfer"}`
- **Mismatched fields:** merchant

#### Example 8 (`syn_02412`)
- **Input:** `IMPS Dr: Rs 1089.53 from YES A/c XX8756 to Rapido on 02/10/2023. RRN 697059699794.`
- **Expected:** `{"is_transaction": true, "amount": 1089.53, "type": "debit", "merchant": "Rapido", "date": "2023-10-02", "payment_mode": "IMPS", "category": "travel"}`
- **Predicted:** `{"is_transaction": true, "amount": 1089.53, "type": "debit", "merchant": "Rapido", "date": "2023-10-02", "payment_mode": "IMPS", "category": "other"}`
- **Mismatched fields:** category

#### Example 9 (`syn_02413`)
- **Input:** `YES BANK: INR 538.68 debited from A/c XX9504 on 12-Mar for UPI payment to Behrouz Biryani. Ref:155697043692. Dial 18001200 if unauthorised.`
- **Expected:** `{"is_transaction": true, "amount": 538.68, "type": "debit", "merchant": "Behrouz Biryani", "date": null, "payment_mode": "UPI", "category": "food"}`
- **Predicted:** `{"is_transaction": true, "amount": 538.68, "type": "debit", "merchant": "UPI payment to Behrouz Biryani", "date": null, "payment_mode": "UPI", "category": "food"}`
- **Mismatched fields:** merchant

#### Example 10 (`syn_02415`)
- **Input:** `Auto-debit of INR 1374 processed on BOB A/c XX4755 for Star Bazaar on 04-Aug-24.`
- **Expected:** `{"is_transaction": true, "amount": 1374.0, "type": "debit", "merchant": "Star Bazaar", "date": "2024-08-04", "payment_mode": "other", "category": "groceries"}`
- **Predicted:** `{"is_transaction": true, "amount": 1374.0, "type": "debit", "merchant": "Star Bazaar", "date": "2024-08-04", "payment_mode": "other", "category": "other"}`
- **Mismatched fields:** category

#### Example 11 (`syn_02417`)
- **Input:** `IMPS Dr: Rs.3,445.41 from YES A/c XX7513 to Star Bazaar on 30 May 2024. RRN 546949155950`
- **Expected:** `{"is_transaction": true, "amount": 3445.41, "type": "debit", "merchant": "Star Bazaar", "date": "2024-05-30", "payment_mode": "IMPS", "category": "groceries"}`
- **Predicted:** `{"is_transaction": true, "amount": 3445.41, "type": "debit", "merchant": "Star Bazaar", "date": "2024-05-30", "payment_mode": "IMPS", "category": "other"}`
- **Mismatched fields:** category

#### Example 12 (`syn_02419`)
- **Input:** `Bank of Baroda: INR 10700 Cr to A/c XX4658 on 03/04 from Northstar Systems via UPI/713222949357.`
- **Expected:** `{"is_transaction": true, "amount": 10700.0, "type": "credit", "merchant": "Northstar Systems", "date": null, "payment_mode": "UPI", "category": "transfer"}`
- **Predicted:** `{"is_transaction": true, "amount": 10700.0, "type": "credit", "merchant": "Northstar Systems", "date": null, "payment_mode": "UPI", "category": "other"}`
- **Mismatched fields:** category

#### Example 13 (`syn_02421`)
- **Input:** `YES BANK A/c XX4787 credited by Rs.497.00 on 12 Aug 2024 via UPI from Merchant Cashback. Ref 863720769251.`
- **Expected:** `{"is_transaction": true, "amount": 497.0, "type": "credit", "merchant": "Merchant Cashback", "date": "2024-08-12", "payment_mode": "UPI", "category": "other"}`
- **Predicted:** `{"is_transaction": true, "amount": 497.0, "type": "credit", "merchant": "Rs", "date": "2024-08-12", "payment_mode": "UPI", "category": "other"}`
- **Mismatched fields:** merchant

#### Example 14 (`syn_02424`)
- **Input:** `Rs/Amt INR 9383.62 Dr from Bank of Baroda A/c XX5112 on 02/05 to Gaana UPI Ref 544164938376.`
- **Expected:** `{"is_transaction": true, "amount": 9383.62, "type": "debit", "merchant": "Gaana", "date": null, "payment_mode": "UPI", "category": "entertainment"}`
- **Predicted:** `{"is_transaction": true, "amount": 9383.62, "type": "debit", "merchant": "Gaana", "date": null, "payment_mode": "UPI", "category": "other"}`
- **Mismatched fields:** category

#### Example 15 (`syn_02425`)
- **Input:** `Rs/Amt INR 2046 Dr from Bank of Baroda A/c XX6934 on 2023-08-28 to Swiggy Instamart UPI Ref 772969802743.`
- **Expected:** `{"is_transaction": true, "amount": 2046.0, "type": "debit", "merchant": "Swiggy Instamart", "date": "2023-08-28", "payment_mode": "UPI", "category": "groceries"}`
- **Predicted:** `{"is_transaction": true, "amount": 2046.0, "type": "debit", "merchant": "Swiggy Instamart", "date": "2023-08-28", "payment_mode": "UPI", "category": "food"}`
- **Mismatched fields:** category
