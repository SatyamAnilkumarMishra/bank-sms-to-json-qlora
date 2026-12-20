FROM python:3.11-slim

WORKDIR /app

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    SMS_MODEL_BACKEND=hf \
    SMS_BASE_MODEL=Qwen/Qwen2.5-1.5B-Instruct \
    SMS_ADAPTER_PATH=/app/adapters/qlora

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY src/ ./src/
COPY docs/ ./docs/

EXPOSE 8000

CMD ["uvicorn", "src.serve.api:app", "--host", "0.0.0.0", "--port", "8000"]
