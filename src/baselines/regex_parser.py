"""Hand-written rule and regex baseline for Indian bank/UPI SMS parsing."""

from __future__ import annotations

import re

from src.schema import (
    Category,
    PaymentMode,
    TransactionRecord,
    TransactionType,
    normalize_amount_str,
    normalize_date_str,
)

_NON_TX_PATTERNS = re.compile(
    r"(?i)(?:\botp\b|one[\s-]+time\s+password|\bkyc\b|instant\s+discount|"
    r"offer\s+valid|earn\s+up\s+to|zero\s+forex|upgrade\s+now|"
    r"balance\s+update|available\s+balance\s+is|avl\s+bal\s+in)"
)

_TX_ACTION_PATTERNS = re.compile(
    r"(?i)\b(?:debited|debtted|credited|creditted|spent|paid|sent|received|"
    r"deposited|withdrawn|withdrawal|charged|used|autopay|standing\s+instruction|"
    r"auto-debit|refund|dr|cr)\b"
)

_AMOUNT_RE = re.compile(
    r"(?i)\b(?:rs\.?|inr)\s*([\d,]+(?:\.\d{1,2})?)(?:\s*/-)?"
)

_DATE_PATTERNS = (
    re.compile(r"\b(\d{4}-\d{2}-\d{2})\b"),
    re.compile(r"\b(\d{1,2}-[A-Za-z]{3}-\d{2,4})\b"),
    re.compile(r"\b(\d{1,2}/\d{1,2}/\d{2,4})\b"),
    re.compile(r"\b(\d{1,2}-\d{1,2}-\d{2,4})\b"),
    re.compile(r"\b(\d{1,2}\s+[A-Za-z]{3,9}\s+\d{2,4})\b"),
)

_MERCHANT_PATTERNS = (
    re.compile(r"(?i)NEFT\s+Cr-\d+-([^-]+?)-(?:rs\.?|inr)"),
    re.compile(
        r"(?i)\b(?:to|at|towards|for|from|by)\s+([A-Za-z0-9&'._\- ]{2,45}?)"
        r"(?=\s+(?:on\b|via\b|upi\b|ref\b|refno\b|rrn\b|using\b|txn\b|from\b|is\b)|[.,;(]|$)"
    ),
    re.compile(r"(?i);\s*([A-Za-z0-9&'._\- ]{2,40}?)\s+credited"),
)

_CATEGORY_KEYWORDS: dict[Category, tuple[str, ...]] = {
    "food": ("swiggy", "zomato", "dominos", "chai", "haldiram", "biryani", "cafe", "coffee", "restaurant"),
    "groceries": ("bigbasket", "blinkit", "zepto", "dmart", "reliance fresh", "natures basket", "grocery", "mart"),
    "shopping": ("amazon", "flipkart", "myntra", "nykaa", "croma", "decathlon"),
    "travel": ("uber", "ola", "irctc", "indigo", "makemytrip", "metro", "rail", "airlines", "cab"),
    "bills": ("airtel", "jiofiber", "bescom", "tata power", "act fibernet", "mahanagar gas", "electricity", "gas"),
    "entertainment": ("bookmyshow", "netflix", "spotify", "pvr", "hotstar", "sonyliv", "cinema", "movies"),
    "transfer": ("atm", "payroll", "sharma", "nair", "verma", "iyer", "patel", "rao", "tech pvt"),
    "other": ("pharmacy", "1mg", "urban company", "bluedart", "dtdc", "clinic", "refund", "cashback"),
}


def _detect_type(text: str) -> TransactionType | None:
    lower = text.lower()
    if re.search(r"\b(?:credited|creditted|received|deposited|refund|cr)\b", lower):
        # Watch out for "Credit Card" being a debit spend
        if re.search(r"\bcredit\s+card\b", lower) and re.search(
            r"\b(?:used|spent|charged|txn)\b", lower
        ):
            return "debit"
        return "credit"
    if re.search(
        r"\b(?:debited|debtted|spent|paid|sent|withdrawn|withdrawal|charged|used|dr|autopay|standing\s+instruction|auto-debit)\b",
        lower,
    ):
        return "debit"
    return None


def _detect_payment_mode(text: str) -> PaymentMode:
    lower = text.lower()
    if "upi" in lower:
        return "UPI"
    if "atm" in lower:
        return "ATM"
    if "neft" in lower:
        return "NEFT"
    if "imps" in lower:
        return "IMPS"
    if "card" in lower:
        return "card"
    return "other"


def _extract_date(text: str) -> str | None:
    for pat in _DATE_PATTERNS:
        m = pat.search(text)
        if m:
            parsed = normalize_date_str(m.group(1))
            if parsed is not None:
                return parsed
    return None


def _extract_merchant(text: str, payment_mode: PaymentMode) -> str | None:
    for pat in _MERCHANT_PATTERNS:
        for m in pat.finditer(text):
            candidate = " ".join(m.group(1).strip().split())
            lower = candidate.lower()
            # Filter out account/card/mode/currency false positives
            if not candidate or re.match(r"^(?:a/c|ac|acct|card|xx\d+|upi|imps|neft|\d+)$", lower):
                continue
            if re.match(r"^(?:rs\.?|inr)\s*[\d,]", lower):
                continue
            if lower.startswith(("a/c ", "ac ", "acct ", "hdfc ", "icici ", "sbi ", "axis ", "kotak ", "yes ", "indusind ", "bob ")):
                if payment_mode != "ATM":
                    continue
            return candidate
    return None


def _infer_category(merchant: str | None, payment_mode: PaymentMode) -> Category:
    if payment_mode == "ATM":
        return "transfer"
    if not merchant:
        return "other"
    lower = merchant.lower()
    for cat, keywords in _CATEGORY_KEYWORDS.items():
        if any(kw in lower for kw in keywords):
            return cat
    return "other"


def parse_sms_regex(text: str) -> TransactionRecord:
    """Parse an Indian bank/UPI SMS using deterministic rules and regexes."""
    if not text or not text.strip():
        return TransactionRecord(is_transaction=False)

    if _NON_TX_PATTERNS.search(text):
        return TransactionRecord(is_transaction=False)

    if not _TX_ACTION_PATTERNS.search(text):
        return TransactionRecord(is_transaction=False)

    tx_type = _detect_type(text)
    if tx_type is None:
        return TransactionRecord(is_transaction=False)

    amt_match = _AMOUNT_RE.search(text)
    amount = normalize_amount_str(amt_match.group(0)) if amt_match else None
    payment_mode = _detect_payment_mode(text)
    date_iso = _extract_date(text)
    merchant = _extract_merchant(text, payment_mode)
    category = _infer_category(merchant, payment_mode)

    return TransactionRecord(
        is_transaction=True,
        amount=amount,
        type=tx_type,
        merchant=merchant,
        date=date_iso,
        payment_mode=payment_mode,
        category=category,
    )
