"""Tests for the FastAPI SMS-to-JSON service."""

from __future__ import annotations

from fastapi.testclient import TestClient

from src.serve import api


def test_health_endpoint(monkeypatch) -> None:
    monkeypatch.setenv("SMS_MODEL_BACKEND", "regex")
    with TestClient(api.app) as client:
        resp = client.get("/health")
        assert resp.status_code == 200
        body = resp.json()
        assert body["status"] == "ok"
        assert "model_name" in body
        assert "adapter_version" in body


def test_parse_valid_message(monkeypatch) -> None:
    monkeypatch.setenv("SMS_MODEL_BACKEND", "regex")
    with TestClient(api.app) as client:
        resp = client.post(
            "/parse",
            json={
                "message": "Amt Sent Rs.450.00 from HDFC Bank A/c XX1234 on 05-Dec-24 to Swiggy via UPI Ref 123456789012."
            },
        )
        assert resp.status_code == 200
        body = resp.json()
        assert body["valid"] is True
        assert body["latency_ms"] >= 0.0
        assert body["data"]["is_transaction"] is True
        assert body["data"]["amount"] == 450.0
        assert body["data"]["merchant"] == "Swiggy"


def test_parse_empty_and_whitespace_message(monkeypatch) -> None:
    monkeypatch.setenv("SMS_MODEL_BACKEND", "regex")
    with TestClient(api.app) as client:
        assert client.post("/parse", json={"message": ""}).status_code == 422
        assert client.post("/parse", json={"message": "   "}).status_code == 422


def test_parse_too_long_message(monkeypatch) -> None:
    monkeypatch.setenv("SMS_MODEL_BACKEND", "regex")
    with TestClient(api.app) as client:
        resp = client.post("/parse", json={"message": "x" * 1001})
        assert resp.status_code == 422


def test_parse_invalid_model_output_returns_502(monkeypatch) -> None:
    monkeypatch.setenv("SMS_MODEL_BACKEND", "regex")
    with TestClient(api.app) as client:
        monkeypatch.setattr(api.runner, "predict", lambda _msg: "NOT_VALID_JSON {broken")
        resp = client.post("/parse", json={"message": "Paid Rs.100 to Swiggy via UPI."})
        assert resp.status_code == 502
        assert "failed JSON/schema validation" in resp.json()["detail"]
