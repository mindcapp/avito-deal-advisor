PYTHON ?= uv run python
THREADS ?= 2

.PHONY: data train evaluate serve test lint

data:  ## Подготовить данные из data/raw в data/processed
	uv run python -m avito_deal_advisor.data

train:  ## Обучить модели
	OPENBLAS_NUM_THREADS=$(THREADS) OMP_NUM_THREADS=$(THREADS) VECLIB_MAXIMUM_THREADS=$(THREADS) \
	$(PYTHON) -m avito_deal_advisor.train --threads $(THREADS)

evaluate:  ## Оценить сохранённые модели на test
	$(PYTHON) -m avito_deal_advisor.evaluate

serve:  ## Запустить API
	uv run uvicorn avito_deal_advisor.api:app --host 0.0.0.0 --port 8000

test:
	uv run pytest

lint:
	uv run ruff check .
