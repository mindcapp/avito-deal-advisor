.PHONY: data train evaluate serve test lint

data:  ## Подготовить данные из data/raw в data/processed
	uv run python -m avito_deal_advisor.data

train:  ## Обучить модели
	uv run python -m avito_deal_advisor.train

evaluate:  ## Посчитать метрики на валидации
	uv run python -m avito_deal_advisor.evaluate

serve:  ## Запустить API
	uv run uvicorn avito_deal_advisor.api:app --host 0.0.0.0 --port 8000

test:
	uv run pytest

lint:
	uv run ruff check .
