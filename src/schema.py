"""Canonical Pydantic schema for Indian bank and UPI SMS transaction extraction."""

from __future__ import annotations

import datetime as dt
import re
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

TransactionType = Literal["debit", "credit"]
PaymentMode = Literal["UPI", "card", "NEFT", "IMPS", "ATM", "other"]
Category = Literal[
    "food",
    "groceries",
    "shopping",
    "travel",
    "bills",
    "entertainment",
    "transfer",
    "other",
]

PAYMENT_MODES: tuple[str, ...] = ("UPI", "card", "NEFT", "IMPS", "ATM", "other")
CATEGORIES: tuple[str, ...] = (
    "food",
    "groceries",
    "shopping",
    "travel",
    "bills",
    "entertainment",
    "transfer",
    "other",
)
TRANSACTION_TYPES: tuple[str, ...] = ("debit", "credit")

_ISO_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")


class TransactionRecord(BaseModel):
    """Structured representation of an Indian bank or UPI SMS message."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    is_transaction: bool = Field(
        ...,
        description="False for OTP, promo, balance-only, KYC, and other non-transaction messages.",
    )
    amount: float | None = Field(
        default=None,
        ge=0.0,
        description="Transaction amount in INR, or null if not a transaction or missing.",
    )
    type: TransactionType | None = Field(
        default=None,
        description="'debit' | 'credit' | null",
    )
    merchant: str | None = Field(
        default=None,
        description="Payee or payer name as it appears, normalised to trimmed text.",
    )
    date: str | None = Field(
        default=None,
        description="ISO date YYYY-MM-DD or null. If the message has no year, use null rather than guessing.",
    )
    payment_mode: PaymentMode | None = Field(
        default=None,
        description="'UPI' | 'card' | 'NEFT' | 'IMPS' | 'ATM' | 'other' | null",
    )
    category: Category | None = Field(
        default=None,
        description="'food' | 'groceries' | 'shopping' | 'travel' | 'bills' | 'entertainment' | 'transfer' | 'other' | null",
    )

    @field_validator("merchant", mode="before")
    @classmethod
    def _normalize_merchant(cls, value: object) -> str | None:
        if value is None:
            return None
        text = " ".join(str(value).strip().split())
        return text if text else None

    @field_validator("amount", mode="before")
    @classmethod
    def _normalize_amount(cls, value: object) -> float | None:
        if value is None or value == "":
            return None
        if isinstance(value, (int, float)):
            return round(float(value), 2)
        cleaned = str(value).strip().replace(",", "")
        return round(float(cleaned), 2)

    @field_validator("date")
    @classmethod
    def _validate_iso_date(cls, value: str | None) -> str | None:
        if value is None:
            return None
        if not _ISO_DATE_RE.match(value):
            raise ValueError(f"date must be ISO YYYY-MM-DD or null, got {value!r}")
        dt.date.fromisoformat(value)
        return value

    @model_validator(mode="after")
    def _enforce_non_transaction_nulls(self) -> TransactionRecord:
        if not self.is_transaction:
            non_null = [
                name
                for name in ("amount", "type", "merchant", "date", "payment_mode", "category")
                if getattr(self, name) is not None
            ]
            if non_null:
                raise ValueError(
                    f"When is_transaction is false, all other fields must be null; got non-null {non_null}"
                )
        return self


def normalize_amount_str(raw: str) -> float | None:
    """Parse Indian currency formats like 'Rs.450.00', 'INR 1,250.50', 'Rs 450/-' to float."""
    if not raw:
        return None
    cleaned = re.sub(r"(?i)\b(?:rs\.?|inr)\s*", "", raw.strip())
    cleaned = cleaned.replace("/-", "").replace(",", "").strip()
    if not cleaned:
        return None
    try:
        return round(float(cleaned), 2)
    except ValueError:
        return None


def normalize_date_str(raw: str) -> str | None:
    """Parse common Indian SMS date strings with explicit year to ISO YYYY-MM-DD.

    Returns None when the year is missing (e.g. '05-Dec' or '05/12') rather than guessing.
    """
    if not raw:
        return None
    text = " ".join(raw.strip().split())
    formats = (
        "%d-%b-%y",
        "%d-%b-%Y",
        "%d/%m/%Y",
        "%d/%m/%y",
        "%d-%m-%Y",
        "%d-%m-%y",
        "%d %b %Y",
        "%d %b %y",
        "%d %B %Y",
        "%Y-%m-%d",
    )
    for fmt in formats:
        try:
            parsed = dt.datetime.strptime(text, fmt).date()
            return parsed.isoformat()
        except ValueError:
            continue
    return None
