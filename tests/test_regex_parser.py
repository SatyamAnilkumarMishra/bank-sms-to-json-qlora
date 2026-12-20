"""Tests for the regex baseline across bank template families."""

from __future__ import annotations

from src.baselines.regex_parser import parse_sms_regex


def test_hdfc_upi_debit() -> None:
    msg = "Amt Sent Rs.450.00 from HDFC Bank A/c XX1234 on 05-Dec-24 to Swiggy via UPI Ref 123456789012."
    res = parse_sms_regex(msg)
    assert res.is_transaction is True
    assert res.amount == 450.0
    assert res.type == "debit"
    assert res.merchant == "Swiggy"
    assert res.date == "2024-12-05"
    assert res.payment_mode == "UPI"
    assert res.category == "food"


def test_icici_credit_card() -> None:
    msg = "Your ICICI Credit Card XX5678 has been used for INR 1,250.50 at Amazon on 05/12/2024."
    res = parse_sms_regex(msg)
    assert res.is_transaction is True
    assert res.amount == 1250.50
    assert res.type == "debit"
    assert res.merchant == "Amazon"
    assert res.date == "2024-12-05"
    assert res.payment_mode == "card"
    assert res.category == "shopping"


def test_sbi_upi_credit_no_year_date() -> None:
    msg = "Your A/c XX9988 is credited by Rs 3500 on 05-Dec by Aarav Sharma UPI Ref 987654321012 -SBI"
    res = parse_sms_regex(msg)
    assert res.is_transaction is True
    assert res.amount == 3500.0
    assert res.type == "credit"
    assert res.merchant == "Aarav Sharma"
    assert res.date is None
    assert res.payment_mode == "UPI"
    assert res.category == "transfer"


def test_kotak_atm_withdrawal() -> None:
    msg = "Withdrawn Rs.2000/- via ATM using Kotak Card XX4321 at MG Road ATM on 5 Dec 2024."
    res = parse_sms_regex(msg)
    assert res.is_transaction is True
    assert res.amount == 2000.0
    assert res.type == "debit"
    assert res.payment_mode == "ATM"
    assert res.date == "2024-12-05"
    assert res.category == "transfer"


def test_axis_neft_credit() -> None:
    msg = "Axis Bank A/c XX1122 credited with INR 15,000.00 on 2024-12-05 by NEFT from Payroll Services."
    res = parse_sms_regex(msg)
    assert res.is_transaction is True
    assert res.amount == 15000.0
    assert res.type == "credit"
    assert res.payment_mode == "NEFT"
    assert res.date == "2024-12-05"


def test_non_transaction_otp_promo_bal_kyc() -> None:
    samples = [
        "482910 is your OTP for HDFC Bank NetBanking txn of INR 2,500.00. Valid for 5 mins. Do not share.",
        "Dear Customer, Avl Bal in ICICI Acct XX1234 as on 05-Dec-24 is Rs.14,200.00.",
        "Dear SBI Customer, your KYC for A/c XX1234 is due. Please update at nearest branch.",
        "Axis Bank Offer! Get 10% instant discount on Flipkart with Axis Credit Card. T&C apply.",
    ]
    for msg in samples:
        res = parse_sms_regex(msg)
        assert res.is_transaction is False
        assert res.amount is None
        assert res.merchant is None
