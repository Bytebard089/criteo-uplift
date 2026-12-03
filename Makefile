all: prepare checks train evaluate

prepare:
	uv run python scripts/prepare.py

checks:
	uv run python scripts/check_experiment.py

train:
	uv run python scripts/train.py

evaluate:
	uv run python scripts/evaluate.py 200

app:
	uv run streamlit run app/streamlit_app.py

test:
	uv run pytest -q
	uv run ruff check .

.PHONY: all prepare checks train evaluate app test
