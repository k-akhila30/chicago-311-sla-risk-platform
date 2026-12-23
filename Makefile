.PHONY: pipeline test api dashboard
pipeline:
	python -m sla_risk.pipeline
test:
	pytest -q
api:
	uvicorn sla_risk.api:app --reload --port 8000
dashboard:
	streamlit run app/streamlit_app.py
