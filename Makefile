.PHONY: data train train-lora eval report test api

PYTHON ?= python

data:
	$(PYTHON) scripts/make_data.py --seed 42 --num-examples 3000

train:
	$(PYTHON) -m src.train.train_qlora --seed 42 --epochs 2

train-lora:
	$(PYTHON) -m src.train.train_lora --seed 42 --epochs 2

eval:
	$(PYTHON) scripts/evaluate.py

report:
	$(PYTHON) scripts/build_report.py

test:
	$(PYTHON) -m pytest -v

api:
	uvicorn src.serve.api:app --host 0.0.0.0 --port 8000
