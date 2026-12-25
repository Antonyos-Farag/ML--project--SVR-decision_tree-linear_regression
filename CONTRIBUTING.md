# Contributing to ML Surge Pricing (SVM / SVR / Decision Tree / Linear Regression)

Thank you for your interest in improving this repository! Contributions, bug reports, documentation refinements, and new model experiments are welcome.

## Development Setup

```bash
git clone https://github.com/Antonyos-Farag/ML--project---SVM-SVR.git
cd ML--project---SVM-SVR
pip install -r requirements-dev.txt
```

## Running Quality Checks Locally

Before opening a pull request, please verify that all automated tests and smoke checks pass:

```bash
# Run the full unit & integration test suite
pytest -v

# Verify standalone model inference CLI
python scripts/predict.py --demand 14 --supply 8 --temp 20 --rain 0 --day sat

# Verify Flask app starts cleanly
python -c "from app.flask_app import create_app; c = create_app().test_client(); assert c.get('/').status_code == 200"
```

## Project Conventions

1. **English First:** All code comments, docstrings, UI text, chart labels, and documentation must be written in clear English.
2. **Single Source of Truth:** Shared paths, feature lists, hyperparameters, and palette colors belong in `src/config.py`; shared data preprocessing belongs in `src/data.py`.
3. **No Temporal Leakage:** Never replace the chronological train/test split (`src/splits.py`) with random shuffling on time-indexed pricing data.
4. **Reproducible Figures:** Any new chart should be added to `src/evaluate.py` and wired into `scripts/generate_plots.py` using the shared colorblind-friendly palette (`PALETTE` in `src/config.py`).
5. **Testing:** Add or update tests in `tests/` for any behavioral change.

## Commit & Pull Request Guidelines

- Create a descriptive branch from `main`.
- Keep commits focused with clear messages (e.g., `feat: add feature`, `fix: handle edge case`, `docs: expand math derivation`).
- Open a pull request describing the motivation, changes made, and test results.
