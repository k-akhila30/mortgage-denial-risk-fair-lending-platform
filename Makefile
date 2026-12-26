install:
	pip install -e ".[dashboard,dev]"
data:
	python scripts/download_data.py
pipeline:
	PYTHONPATH=src python -m mortgage_risk.pipeline
test:
	python -m pytest -q
api:
	PYTHONPATH=src uvicorn mortgage_risk.api:app --reload
dashboard:
	streamlit run app/streamlit_app.py
