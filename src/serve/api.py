"""FastAPI demo service for SMS-to-JSON extraction."""

from __future__ import annotations

import json
import os
import time
from contextlib import asynccontextmanager
from typing import Any, Callable

from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field

from src.baselines.regex_parser import parse_sms_regex
from src.eval.metrics import parse_model_output
from src.schema import TransactionRecord

SYSTEM_PROMPT = (
    "You extract Indian bank and UPI transaction details from SMS messages into a single "
    "valid JSON object matching the schema: "
    "{is_transaction, amount, type, merchant, date, payment_mode, category}. "
    "If is_transaction is false, set all other fields to null. "
    "If the date has no year, set date to null. Output JSON only, no extra text."
)


class ParseRequest(BaseModel):
    message: str = Field(..., min_length=1, max_length=1000)


class ParseResponse(BaseModel):
    data: TransactionRecord
    valid: bool
    latency_ms: float


class HealthResponse(BaseModel):
    status: str
    model_name: str
    adapter_version: str


class ModelRunner:
    """Loads the configured inference backend once at startup."""

    def __init__(self) -> None:
        self.backend = os.getenv("SMS_MODEL_BACKEND", "hf")
        self.base_model_name = os.getenv("SMS_BASE_MODEL", "Qwen/Qwen2.5-1.5B-Instruct")
        self.adapter_path = os.getenv("SMS_ADAPTER_PATH", "adapters/qlora")
        self.adapter_version = os.getenv("SMS_ADAPTER_VERSION", "v0.1.0")
        self._predict_fn: Callable[[str], str | dict[str, Any] | TransactionRecord] | None = None

    def load(self) -> None:
        self.backend = os.getenv("SMS_MODEL_BACKEND", self.backend)
        self.base_model_name = os.getenv("SMS_BASE_MODEL", self.base_model_name)
        self.adapter_path = os.getenv("SMS_ADAPTER_PATH", self.adapter_path)
        self.adapter_version = os.getenv("SMS_ADAPTER_VERSION", self.adapter_version)

        if self.backend == "regex":
            self.model_name_display = "regex-baseline"
            self._predict_fn = lambda msg: parse_sms_regex(msg)
            return

        if self.backend == "hf":
            import torch
            from peft import PeftModel
            from transformers import AutoModelForCausalLM, AutoTokenizer

            tokenizer = AutoTokenizer.from_pretrained(self.base_model_name)
            model = AutoModelForCausalLM.from_pretrained(
                self.base_model_name,
                device_map="auto",
                torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
            )
            if os.path.isdir(self.adapter_path):
                model = PeftModel.from_pretrained(model, self.adapter_path)
            model.eval()
            self.model_name_display = self.base_model_name

            def _infer(msg: str) -> str:
                messages = [
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": msg},
                ]
                prompt_text = tokenizer.apply_chat_template(
                    messages, tokenize=False, add_generation_prompt=True
                )
                inputs = tokenizer(prompt_text, return_tensors="pt").to(model.device)
                with torch.no_grad():
                    out = model.generate(
                        **inputs,
                        max_new_tokens=192,
                        do_sample=False,
                        pad_token_id=tokenizer.eos_token_id,
                    )
                gen_tokens = out[0][inputs["input_ids"].shape[1] :]
                return tokenizer.decode(gen_tokens, skip_special_tokens=True).strip()

            self._predict_fn = _infer
            return

        raise ValueError(f"Unsupported SMS_MODEL_BACKEND: {self.backend}")

    def predict(self, message: str) -> str | dict[str, Any] | TransactionRecord:
        if self._predict_fn is None:
            raise RuntimeError("ModelRunner is not loaded")
        return self._predict_fn(message)


runner = ModelRunner()


@asynccontextmanager
async def lifespan(app: FastAPI):  # noqa: ARG001
    runner.load()
    yield


app = FastAPI(
    title="Indian Bank & UPI SMS-to-JSON API",
    version="0.1.0",
    description="Portfolio demo converting Indian bank and UPI SMS messages to structured JSON.",
    lifespan=lifespan,
)


_DEMO_HTML = """<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <title>SMS-to-JSON Demo</title>
  <style>
    body { font-family: system-ui, sans-serif; max-width: 720px; margin: 2rem auto; padding: 0 1rem; }
    textarea { width: 100%; height: 110px; font-size: 1rem; padding: 0.6rem; }
    button { margin-top: 0.75rem; padding: 0.6rem 1.2rem; font-size: 1rem; cursor: pointer; }
    pre { background: #f4f4f6; padding: 1rem; border-radius: 6px; overflow-x: auto; }
  </style>
</head>
<body>
  <h1>Indian Bank &amp; UPI SMS-to-JSON</h1>
  <p>Paste a synthetic or sample bank/UPI SMS below (max 1000 chars):</p>
  <textarea id="sms" placeholder="Amt Sent Rs.450.00 from HDFC Bank A/c XX1234 on 05-Dec-24 to Swiggy via UPI Ref 123456789012."></textarea>
  <br />
  <button onclick="parseSms()">Parse SMS</button>
  <pre id="out">Waiting for input...</pre>
  <script>
    async function parseSms() {
      const msg = document.getElementById("sms").value;
      const out = document.getElementById("out");
      out.textContent = "Parsing...";
      const resp = await fetch("/parse", {
        method: "POST",
        headers: {"Content-Type": "application/json"},
        body: JSON.stringify({message: msg})
      });
      const body = await resp.json();
      out.textContent = JSON.stringify({status: resp.status, body}, null, 2);
    }
  </script>
</body>
</html>
"""


@app.get("/", response_class=HTMLResponse)
def demo_page() -> str:
    return _DEMO_HTML


@app.get("/health", response_model=HealthResponse)
def health() -> HealthResponse:
    model_name = getattr(runner, "model_name_display", runner.base_model_name)
    return HealthResponse(
        status="ok",
        model_name=model_name,
        adapter_version=runner.adapter_version,
    )


@app.post("/parse", response_model=ParseResponse)
def parse_sms(req: ParseRequest) -> ParseResponse:
    if not req.message.strip():
        raise HTTPException(status_code=422, detail="message must not be blank")

    start = time.perf_counter()
    raw = runner.predict(req.message)
    latency_ms = round((time.perf_counter() - start) * 1000.0, 3)

    parsed = parse_model_output(raw)
    if parsed is None:
        preview = raw if isinstance(raw, str) else json.dumps(raw, default=str)
        raise HTTPException(
            status_code=502,
            detail=f"Model output failed JSON/schema validation: {preview[:200]}",
        )

    return ParseResponse(data=parsed, valid=True, latency_ms=latency_ms)
