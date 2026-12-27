.PHONY: install api dashboard test
install:
	pip install -e ".[dev]"
api:
	uvicorn agentbench.api.main:app --reload
dashboard:
	streamlit run app.py
test:
	pytest -q
