"""Deterministic synthetic Indian bank & UPI SMS generator.

Generates 50 templates across 10 bank-style families with controlled variation
in amount formats, date formats (including no-year -> null), merchant splits,
and realistic SMS noise injection. Ground-truth labels are constructed directly
from the sampled values (never parsed back from the rendered text).
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from src.schema import Category, PaymentMode, TransactionRecord, TransactionType

SplitGroup = Literal["train_val", "heldout_test"]

# ---------------------------------------------------------------------------
# Merchant pools (disjoint between train/val and held-out test)
# ---------------------------------------------------------------------------

TRAIN_MERCHANTS: dict[Category, list[str]] = {
    "food": ["Swiggy", "Zomato", "Dominos", "Chai Point", "Haldirams", "Biryani Blues"],
    "groceries": ["BigBasket", "Blinkit", "Zepto", "DMart", "Reliance Fresh", "Natures Basket"],
    "shopping": ["Amazon", "Flipkart", "Myntra", "Nykaa", "Croma", "Decathlon"],
    "travel": ["Uber", "Ola", "IRCTC", "IndiGo", "MakeMyTrip", "Metro Rail"],
    "bills": ["Airtel", "JioFiber", "BESCOM", "Tata Power", "ACT Fibernet", "Mahanagar Gas"],
    "entertainment": ["BookMyShow", "Netflix", "Spotify", "PVR Cinemas", "Hotstar", "SonyLIV"],
    "transfer": ["Aarav Sharma", "Priya Nair", "Rohan Verma", "Sneha Iyer", "Vikram Patel", "Kiran Rao"],
    "other": ["Apollo Pharmacy", "1mg", "Urban Company", "BlueDart", "DTDC", "Namma Clinic"],
}

HELDOUT_MERCHANTS: dict[Category, list[str]] = {
    "food": ["EatClub", "Behrouz Biryani", "Third Wave Coffee", "Wow Momo"],
    "groceries": ["JioMart", "Swiggy Instamart", "More Supermarket", "Star Bazaar"],
    "shopping": ["Ajio", "Meesho", "Tata Cliq", "Lenskart"],
    "travel": ["Rapido", "RedBus", "Vistara", "Cleartrip"],
    "bills": ["Vodafone Idea", "Adani Electricity", "Hathway", "Indane Gas"],
    "entertainment": ["ZEE5", "Prime Video", "INOX Movies", "Gaana"],
    "transfer": ["Ananya Joshi", "Karthik Menon", "Meera Kulkarni", "Siddharth Bose"],
    "other": ["MedPlus", "Pharmeasy", "Delhivery", "Licious"],
}

CREDIT_SENDERS_TRAIN: dict[Category, list[str]] = {
    "transfer": ["Aarav Sharma", "Priya Nair", "Acme Tech Pvt Ltd", "Rohan Verma", "Payroll Services"],
    "other": ["Amazon Refund", "Flipkart Refund", "IRCTC Refund", "Cashback Rewards"],
}

CREDIT_SENDERS_HELDOUT: dict[Category, list[str]] = {
    "transfer": ["Ananya Joshi", "Karthik Menon", "Northstar Systems", "Meera Kulkarni"],
    "other": ["Ajio Refund", "Cleartrip Refund", "Tata Cliq Refund", "Merchant Cashback"],
}

ATM_LOCATIONS_TRAIN: list[str] = [
    "SBI ATM",
    "HDFC ATM",
    "MG Road ATM",
    "Indiranagar ATM",
    "Station Rd ATM",
]

ATM_LOCATIONS_HELDOUT: list[str] = [
    "YES Bank ATM",
    "IndusInd ATM",
    "Connaught Place ATM",
    "Bandra West ATM",
    "Airport Terminal ATM",
]


# ---------------------------------------------------------------------------
# Template definitions (50 templates across 10 bank-style families)
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class SmsTemplate:
    template_id: str
    bank_style: str
    split_group: SplitGroup
    is_transaction: bool
    tx_type: TransactionType | None
    payment_mode: PaymentMode | None
    pattern: str
    has_merchant: bool = True
    has_date: bool = True
    has_amount: bool = True
    trailing_tail: str = ""


TEMPLATES: tuple[SmsTemplate, ...] = (
    # ---- Family 1: HDFC_STYLE (train_val) ----
    SmsTemplate(
        "hdfc_upi_debit_01", "HDFC_STYLE", "train_val", True, "debit", "UPI",
        "Amt Sent {amount} from HDFC Bank A/c {acct} on {date} to {merchant} via UPI Ref {ref}.",
        trailing_tail=" Not you? Call 18002586161.",
    ),
    SmsTemplate(
        "hdfc_card_debit_02", "HDFC_STYLE", "train_val", True, "debit", "card",
        "Spent {amount} on HDFC Bank Card {card} at {merchant} on {date}.",
        trailing_tail=" Avl Lmt: INR 45,200.00.",
    ),
    SmsTemplate(
        "hdfc_upi_credit_03", "HDFC_STYLE", "train_val", True, "credit", "UPI",
        "HDFC Bank: {amount} credited to A/c {acct} on {date} by {merchant} (UPI Ref {ref}).",
        trailing_tail=" Bal: INR 18,450.00.",
    ),
    SmsTemplate(
        "hdfc_neft_credit_04", "HDFC_STYLE", "train_val", True, "credit", "NEFT",
        "NEFT Cr-{ref}-{merchant}-{amount} credited to HDFC A/c {acct} on {date}.",
    ),
    SmsTemplate(
        "hdfc_otp_05", "HDFC_STYLE", "train_val", False, None, None,
        "{otp} is your OTP for HDFC Bank NetBanking txn of INR {fake_amt}. Valid for 5 mins. Do not share.",
        has_merchant=False, has_date=False, has_amount=False,
    ),

    # ---- Family 2: ICICI_STYLE (train_val) ----
    SmsTemplate(
        "icici_acct_debit_01", "ICICI_STYLE", "train_val", True, "debit", "UPI",
        "ICICI Bank Acct {acct} debited for {amount} on {date}; {merchant} credited. UPI:{ref}.",
        trailing_tail=" Call 18002662 for dispute.",
    ),
    SmsTemplate(
        "icici_card_debit_02", "ICICI_STYLE", "train_val", True, "debit", "card",
        "Your ICICI Credit Card {card} has been used for {amount} at {merchant} on {date}.",
        trailing_tail=" Avl Credit Limit INR 72,000.",
    ),
    SmsTemplate(
        "icici_imps_credit_03", "ICICI_STYLE", "train_val", True, "credit", "IMPS",
        "Acct {acct} credited with {amount} on {date} from {merchant} via IMPS Ref {ref}.",
    ),
    SmsTemplate(
        "icici_atm_debit_04", "ICICI_STYLE", "train_val", True, "debit", "ATM",
        "ICICI Acct {acct} debited {amount} on {date} for ATM cash withdrawal at {merchant}.",
        has_merchant=True,
    ),
    SmsTemplate(
        "icici_bal_05", "ICICI_STYLE", "train_val", False, None, None,
        "Dear Customer, Avl Bal in ICICI Acct {acct} as on {date} is {fake_amt}.",
        has_merchant=False, has_date=False, has_amount=False,
    ),

    # ---- Family 3: SBI_STYLE (train_val) ----
    SmsTemplate(
        "sbi_upi_debit_01", "SBI_STYLE", "train_val", True, "debit", "UPI",
        "Dear SBI User, your A/c {acct}-debited by {amount} on {date} trf to {merchant} Refno {ref}.",
        trailing_tail=" If not done by u, fwd to 9223008333.",
    ),
    SmsTemplate(
        "sbi_upi_credit_02", "SBI_STYLE", "train_val", True, "credit", "UPI",
        "Your A/c {acct} is credited by {amount} on {date} by {merchant} UPI Ref {ref} -SBI",
    ),
    SmsTemplate(
        "sbi_atm_debit_03", "SBI_STYLE", "train_val", True, "debit", "ATM",
        "SBI Debit Card {card} used for {amount} at ATM {merchant} on {date}.",
        trailing_tail=" Avl Bal Rs 12,340.50.",
    ),
    SmsTemplate(
        "sbi_neft_debit_04", "SBI_STYLE", "train_val", True, "debit", "NEFT",
        "Dear Customer, {amount} debited from SBI A/c {acct} on {date} via NEFT to {merchant}.",
    ),
    SmsTemplate(
        "sbi_kyc_05", "SBI_STYLE", "train_val", False, None, None,
        "Dear SBI Customer, your KYC for A/c {acct} is due. Please update at nearest branch or YONO app.",
        has_merchant=False, has_date=False, has_amount=False,
    ),

    # ---- Family 4: AXIS_STYLE (train_val) ----
    SmsTemplate(
        "axis_upi_debit_01", "AXIS_STYLE", "train_val", True, "debit", "UPI",
        "{amount} debited from Axis Bank A/c no. {acct} on {date} towards {merchant}. UPI/{ref}.",
        trailing_tail=" Check Axis Mobile for details.",
    ),
    SmsTemplate(
        "axis_card_debit_02", "AXIS_STYLE", "train_val", True, "debit", "card",
        "Txn of {amount} on Axis Bank Card {card} at {merchant} on {date} is successful.",
    ),
    SmsTemplate(
        "axis_imps_debit_03", "AXIS_STYLE", "train_val", True, "debit", "IMPS",
        "Axis Bank: {amount} transferred via IMPS from A/c {acct} to {merchant} on {date}. Ref {ref}.",
    ),
    SmsTemplate(
        "axis_credit_04", "AXIS_STYLE", "train_val", True, "credit", "NEFT",
        "Axis Bank A/c {acct} credited with {amount} on {date} by NEFT from {merchant}.",
    ),
    SmsTemplate(
        "axis_promo_05", "AXIS_STYLE", "train_val", False, None, None,
        "Axis Bank Offer! Get 10% instant discount on Flipkart with Axis Credit Card. T&C apply.",
        has_merchant=False, has_date=False, has_amount=False,
    ),

    # ---- Family 5: KOTAK_STYLE (train_val) ----
    SmsTemplate(
        "kotak_upi_debit_01", "KOTAK_STYLE", "train_val", True, "debit", "UPI",
        "Sent {amount} from Kotak Bank AC {acct} to {merchant} on {date}. UPI Ref {ref}.",
    ),
    SmsTemplate(
        "kotak_upi_credit_02", "KOTAK_STYLE", "train_val", True, "credit", "UPI",
        "Received {amount} in your Kotak Bank AC {acct} from {merchant} on {date}. UPI Ref:{ref}.",
    ),
    SmsTemplate(
        "kotak_card_debit_03", "KOTAK_STYLE", "train_val", True, "debit", "card",
        "Kotak Card {card} spent {amount} at {merchant} on {date}.",
        trailing_tail=" Avl Lmt Rs. 55,000.",
    ),
    SmsTemplate(
        "kotak_atm_debit_04", "KOTAK_STYLE", "train_val", True, "debit", "ATM",
        "Withdrawn {amount} via ATM using Kotak Card {card} at {merchant} on {date}.",
    ),
    SmsTemplate(
        "kotak_otp_05", "KOTAK_STYLE", "train_val", False, None, None,
        "OTP is {otp} for Kotak Bank card txn of {fake_amt} at Amazon. Never share OTP with anyone.",
        has_merchant=False, has_date=False, has_amount=False,
    ),

    # ---- Family 6: UPI_APP_A (train_val) ----
    SmsTemplate(
        "upia_paid_01", "UPI_APP_A", "train_val", True, "debit", "UPI",
        "Paid {amount} to {merchant} via UPI on {date}. Ref ID: {ref}.",
    ),
    SmsTemplate(
        "upia_recv_02", "UPI_APP_A", "train_val", True, "credit", "UPI",
        "You received {amount} from {merchant} via UPI on {date}. Txn ID {ref}.",
    ),
    SmsTemplate(
        "upia_autopay_03", "UPI_APP_A", "train_val", True, "debit", "UPI",
        "UPI AutoPay: {amount} debited for {merchant} on {date} from A/c {acct}.",
    ),
    SmsTemplate(
        "upia_other_debit_04", "UPI_APP_A", "train_val", True, "debit", "other",
        "Standing instruction of {amount} executed for {merchant} on {date} from A/c {acct}.",
    ),
    SmsTemplate(
        "upia_promo_05", "UPI_APP_A", "train_val", False, None, None,
        "Earn up to Rs.500 cashback on your next 3 UPI bill payments! Offer valid till Sunday.",
        has_merchant=False, has_date=False, has_amount=False,
    ),

    # ---- Family 7: UPI_APP_B (train_val) ----
    SmsTemplate(
        "upib_debit_01", "UPI_APP_B", "train_val", True, "debit", "UPI",
        "Money Sent! {amount} paid to {merchant} on {date} using UPI (Ref: {ref}).",
    ),
    SmsTemplate(
        "upib_credit_02", "UPI_APP_B", "train_val", True, "credit", "UPI",
        "Money Received! {amount} from {merchant} deposited on {date}. UPI Ref {ref}.",
    ),
    SmsTemplate(
        "upib_imps_03", "UPI_APP_B", "train_val", True, "debit", "IMPS",
        "IMPS Transfer: {amount} sent to {merchant} from A/c {acct} on {date}. Ref {ref}.",
    ),
    SmsTemplate(
        "upib_card_04", "UPI_APP_B", "train_val", True, "debit", "card",
        "Card Alert: {amount} charged on {card} at {merchant} on {date}.",
    ),
    SmsTemplate(
        "upib_bal_05", "UPI_APP_B", "train_val", False, None, None,
        "Account {acct} balance update: Available balance is {fake_amt} as of {date}.",
        has_merchant=False, has_date=False, has_amount=False,
    ),
    SmsTemplate(
        "upib_refund_06", "UPI_APP_B", "train_val", True, "credit", "other",
        "Refund of {amount} from {merchant} credited to A/c {acct} on {date}.",
    ),

    # ---- Family 8: YES_STYLE (heldout_test) ----
    SmsTemplate(
        "yes_upi_debit_01", "YES_STYLE", "heldout_test", True, "debit", "UPI",
        "YES BANK: {amount} debited from A/c {acct} on {date} for UPI payment to {merchant}. Ref:{ref}.",
        trailing_tail=" Dial 18001200 if unauthorised.",
    ),
    SmsTemplate(
        "yes_card_debit_02", "YES_STYLE", "heldout_test", True, "debit", "card",
        "Alert: YES BANK Card {card} used for {amount} at {merchant} on {date}.",
    ),
    SmsTemplate(
        "yes_credit_03", "YES_STYLE", "heldout_test", True, "credit", "UPI",
        "YES BANK A/c {acct} credited by {amount} on {date} via UPI from {merchant}. Ref {ref}.",
    ),
    SmsTemplate(
        "yes_imps_04", "YES_STYLE", "heldout_test", True, "debit", "IMPS",
        "IMPS Dr: {amount} from YES A/c {acct} to {merchant} on {date}. RRN {ref}.",
    ),
    SmsTemplate(
        "yes_otp_05", "YES_STYLE", "heldout_test", False, None, None,
        "Use OTP {otp} to authorise YES BANK txn of {fake_amt}. Valid 3 mins. Do not share.",
        has_merchant=False, has_date=False, has_amount=False,
    ),

    # ---- Family 9: INDUS_STYLE (heldout_test) ----
    SmsTemplate(
        "indus_upi_debit_01", "INDUS_STYLE", "heldout_test", True, "debit", "UPI",
        "IndusInd Bank: A/c {acct} debited by {amount} on {date} towards {merchant} (UPI Ref {ref}).",
    ),
    SmsTemplate(
        "indus_card_debit_02", "INDUS_STYLE", "heldout_test", True, "debit", "card",
        "IndusInd Credit Card {card} spent {amount} on {date} at {merchant}.",
        trailing_tail=" Avl bal limit Rs. 60,000.",
    ),
    SmsTemplate(
        "indus_neft_credit_03", "INDUS_STYLE", "heldout_test", True, "credit", "NEFT",
        "IndusInd Bank A/c {acct} has been credited with {amount} on {date} via NEFT from {merchant}.",
    ),
    SmsTemplate(
        "indus_atm_debit_04", "INDUS_STYLE", "heldout_test", True, "debit", "ATM",
        "Cash withdrawal of {amount} from IndusInd A/c {acct} at ATM {merchant} on {date}.",
    ),
    SmsTemplate(
        "indus_promo_05", "INDUS_STYLE", "heldout_test", False, None, None,
        "IndusInd Exclusive: Zero forex markup on your travel card! Upgrade now via IndusMobile.",
        has_merchant=False, has_date=False, has_amount=False,
    ),

    # ---- Family 10: BOB_STYLE (heldout_test) ----
    SmsTemplate(
        "bob_upi_debit_01", "BOB_STYLE", "heldout_test", True, "debit", "UPI",
        "Rs/Amt {amount} Dr from Bank of Baroda A/c {acct} on {date} to {merchant} UPI Ref {ref}.",
    ),
    SmsTemplate(
        "bob_upi_credit_02", "BOB_STYLE", "heldout_test", True, "credit", "UPI",
        "Bank of Baroda: {amount} Cr to A/c {acct} on {date} from {merchant} via UPI/{ref}.",
    ),
    SmsTemplate(
        "bob_other_debit_03", "BOB_STYLE", "heldout_test", True, "debit", "other",
        "Auto-debit of {amount} processed on BOB A/c {acct} for {merchant} on {date}.",
    ),
    SmsTemplate(
        "bob_bal_04", "BOB_STYLE", "heldout_test", False, None, None,
        "Bank of Baroda: Available balance in A/c {acct} on {date} is {fake_amt}.",
        has_merchant=False, has_date=False, has_amount=False,
    ),
)


def _format_amount(rng: random.Random, value: float) -> str:
    """Render an amount in one of several Indian SMS currency styles."""
    style = rng.choice(["rs_dot", "inr_comma", "rs_space", "rs_slash", "inr_plain"])
    whole = int(round(value))
    is_int = abs(value - whole) < 1e-6

    if style == "rs_dot":
        return f"Rs.{value:,.2f}" if value >= 1000 and rng.random() < 0.5 else f"Rs.{value:.2f}"
    if style == "inr_comma":
        return f"INR {value:,.2f}"
    if style == "rs_space":
        return f"Rs {whole}" if is_int else f"Rs {value:.2f}"
    if style == "rs_slash":
        return f"Rs.{whole}/-" if is_int else f"Rs.{value:.2f}/-"
    return f"INR {whole}" if is_int else f"INR {value:.2f}"


def _format_date(rng: random.Random, date_obj: dt.date) -> tuple[str, str | None]:
    """Render a date string and its ground-truth ISO representation (or None if year omitted)."""
    fmt_choice = rng.choice([
        "d_b_y",      # 05-Dec-24
        "d_m_Y",      # 05/12/2024
        "d_b_Y",      # 5 Dec 2024
        "Y_m_d",      # 2024-12-05
        "no_year_1",  # 05-Dec -> null
        "no_year_2",  # 05/12 -> null
    ])
    if fmt_choice == "d_b_y":
        return date_obj.strftime("%d-%b-%y"), date_obj.isoformat()
    if fmt_choice == "d_m_Y":
        return date_obj.strftime("%d/%m/%Y"), date_obj.isoformat()
    if fmt_choice == "d_b_Y":
        day = str(date_obj.day)
        return f"{day} {date_obj.strftime('%b %Y')}", date_obj.isoformat()
    if fmt_choice == "Y_m_d":
        return date_obj.isoformat(), date_obj.isoformat()
    if fmt_choice == "no_year_1":
        return date_obj.strftime("%d-%b"), None
    return date_obj.strftime("%d/%m"), None


def _sample_amount(rng: random.Random, category: Category | None) -> float:
    if category == "food":
        base = rng.uniform(45, 1800)
    elif category == "groceries":
        base = rng.uniform(120, 4500)
    elif category == "travel":
        base = rng.uniform(35, 8500)
    elif category == "transfer":
        base = rng.uniform(100, 25000)
    else:
        base = rng.uniform(50, 12000)
    if rng.random() < 0.45:
        return float(int(round(base)))
    return round(base, 2)


def _sample_merchant_and_category(
    rng: random.Random,
    tmpl: SmsTemplate,
) -> tuple[str | None, Category | None]:
    if not tmpl.is_transaction or not tmpl.has_merchant:
        return None, None

    if tmpl.payment_mode == "ATM":
        atm_pool = ATM_LOCATIONS_TRAIN if tmpl.split_group == "train_val" else ATM_LOCATIONS_HELDOUT
        return rng.choice(atm_pool), "transfer"

    if tmpl.tx_type == "credit":
        pool = CREDIT_SENDERS_TRAIN if tmpl.split_group == "train_val" else CREDIT_SENDERS_HELDOUT
        cat: Category = rng.choice(list(pool.keys()))
        return rng.choice(pool[cat]), cat

    pool = TRAIN_MERCHANTS if tmpl.split_group == "train_val" else HELDOUT_MERCHANTS
    cat = rng.choice(list(pool.keys()))
    return rng.choice(pool[cat]), cat


def _apply_noise(
    rng: random.Random,
    text: str,
    merchant: str | None,
) -> tuple[str, str | None]:
    """Inject realistic SMS noise without corrupting ground-truth numeric/date values."""
    out = text
    out_merchant = merchant

    # 1. Extra spaces (15%)
    if rng.random() < 0.15:
        out = out.replace(" on ", "  on ", 1)

    # 2. Casing changes (15%) - keep merchant label consistent with rendered text
    if rng.random() < 0.15:
        if rng.random() < 0.5:
            out = out.upper()
            if out_merchant is not None:
                out_merchant = out_merchant.upper()
        else:
            out = out.lower()
            if out_merchant is not None:
                out_merchant = out_merchant.lower()

    # 3. Missing trailing period (20%)
    if rng.random() < 0.20 and out.endswith("."):
        out = out[:-1]

    # 4. Occasional harmless boilerplate typo (10%)
    if rng.random() < 0.10:
        out = out.replace("debited", "debtted", 1).replace("credited", "creditted", 1)

    return out, out_merchant


def generate_example(rng: random.Random, tmpl: SmsTemplate, idx: int) -> dict:
    """Generate a single synthetic SMS and its exact ground-truth TransactionRecord."""
    acct = f"XX{rng.randint(1000, 9999)}"
    card = f"XX{rng.randint(1000, 9999)}"
    ref = str(rng.randint(100000000000, 999999999999))
    otp = str(rng.randint(100000, 999999))
    fake_amt = _format_amount(rng, round(rng.uniform(500, 45000), 2))

    start_date = dt.date(2023, 1, 1)
    sampled_date = start_date + dt.timedelta(days=rng.randint(0, 730))
    date_str, expected_date = _format_date(rng, sampled_date)

    merchant, category = _sample_merchant_and_category(rng, tmpl)

    if tmpl.is_transaction and tmpl.has_amount:
        amount_val = _sample_amount(rng, category)
        amount_str = _format_amount(rng, amount_val)
    else:
        amount_val = None
        amount_str = ""

    body = tmpl.pattern.format(
        amount=amount_str,
        acct=acct,
        card=card,
        ref=ref,
        otp=otp,
        fake_amt=fake_amt,
        date=date_str,
        merchant=merchant or "",
    )

    # Optionally append trailing boilerplate (or truncate it as noise)
    if tmpl.trailing_tail and rng.random() < 0.7:
        if rng.random() < 0.25:
            # Truncated tail noise
            cut = max(4, len(tmpl.trailing_tail) // 2)
            body = body + tmpl.trailing_tail[:cut] + "..."
        else:
            body = body + tmpl.trailing_tail

    body, final_merchant = _apply_noise(rng, body, merchant)

    if tmpl.is_transaction:
        record = TransactionRecord(
            is_transaction=True,
            amount=amount_val,
            type=tmpl.tx_type,
            merchant=final_merchant,
            date=expected_date if tmpl.has_date else None,
            payment_mode=tmpl.payment_mode,
            category=category,
        )
    else:
        record = TransactionRecord(is_transaction=False)

    return {
        "id": f"syn_{idx:05d}",
        "template_id": tmpl.template_id,
        "bank_style": tmpl.bank_style,
        "split_group": tmpl.split_group,
        "text": body,
        "label": record.model_dump(),
    }


def generate_dataset(
    total_examples: int = 2600,
    seed: int = 42,
    non_tx_ratio: float = 0.15,
    heldout_ratio: float = 0.20,
) -> list[dict]:
    """Generate a deterministic dataset of synthetic SMS messages and ground-truth labels."""
    rng = random.Random(seed)

    train_tx = [t for t in TEMPLATES if t.split_group == "train_val" and t.is_transaction]
    train_nontx = [t for t in TEMPLATES if t.split_group == "train_val" and not t.is_transaction]
    heldout_tx = [t for t in TEMPLATES if t.split_group == "heldout_test" and t.is_transaction]
    heldout_nontx = [t for t in TEMPLATES if t.split_group == "heldout_test" and not t.is_transaction]

    n_heldout = int(round(total_examples * heldout_ratio))
    n_train_val = total_examples - n_heldout

    examples: list[dict] = []
    idx = 0

    for count, tx_pool, nontx_pool in (
        (n_train_val, train_tx, train_nontx),
        (n_heldout, heldout_tx, heldout_nontx),
    ):
        for _ in range(count):
            is_nontx = rng.random() < non_tx_ratio
            pool = nontx_pool if is_nontx else tx_pool
            tmpl = rng.choice(pool)
            examples.append(generate_example(rng, tmpl, idx))
            idx += 1

    return examples


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate synthetic Indian bank/UPI SMS dataset.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for reproducibility.")
    parser.add_argument("--num-examples", type=int, default=2800, help="Total synthetic examples.")
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("data/generated/all_synthetic.jsonl"),
        help="Output JSONL path.",
    )
    args = parser.parse_args()

    examples = generate_dataset(total_examples=args.num_examples, seed=args.seed)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8") as f:
        for row in examples:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(f"Generated {len(examples)} synthetic examples -> {args.out}")


if __name__ == "__main__":
    main()
