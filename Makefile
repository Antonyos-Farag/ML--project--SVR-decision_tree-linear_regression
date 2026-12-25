.PHONY: help install train evaluate plots gui streamlit predict test notebook clean

PYTHON ?= python3

help:
	@echo "Available targets:"
	@echo "  make install    Install runtime and development dependencies"
	@echo "  make train      Train all 3 models (Linear Regression, Decision Tree, SVR)"
	@echo "  make evaluate   Run full evaluation, tuning & 4-fold chronological CV"
	@echo "  make plots      Regenerate all 22 high-DPI color figures in docs/images/"
	@echo "  make gui        Start the Flask 3-model web app on http://127.0.0.1:5000"
	@echo "  make streamlit  Start the Streamlit 3-model dashboard"
	@echo "  make predict    Run sample 3-model CLI prediction"
	@echo "  make test       Run the full pytest suite"
	@echo "  make notebook   Execute notebooks/surge_pricing_ml_comparison.ipynb"
	@echo "  make clean      Remove temporary caches and build artifacts"

install:
	$(PYTHON) -m pip install -r requirements-dev.txt

train:
	$(PYTHON) scripts/train_all.py

evaluate:
	$(PYTHON) scripts/evaluate_all.py

plots:
	$(PYTHON) scripts/generate_plots.py

gui:
	$(PYTHON) app/flask_app.py --host 0.0.0.0 --port 5000

streamlit:
	streamlit run app/streamlit_app.py

predict:
	$(PYTHON) scripts/predict.py --demand 18 --supply 10 --temp 13 --rain 1 --day fri

test:
	$(PYTHON) -m pytest -v

notebook:
	jupyter nbconvert --to notebook --execute --inplace notebooks/surge_pricing_ml_comparison.ipynb

clean:
	rm -rf .pytest_cache .ruff_cache .mypy_cache htmlcov .coverage predictions.csv
	find . -type d -name "__pycache__" -exec rm -rf {} +
