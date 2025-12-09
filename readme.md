# Stock Movement Prediction — Minimal Reproducible Project

## Quickstart

1. Create virtual env and install dependencies:

```bash
python -m venv .venv
source .venv/bin/activate  # or .\.venv\Scripts\activate on Windows
pip install -r requirements.txt
```

2. Run the pipeline (or use individual scripts):

```bash
bash run_pipeline.sh
# then run the dashboard
streamlit run app/dashboard.py
```

3. Dashboard will be available at http://localhost:8501

## Files

- `src/data/download.py`: download historic data (yfinance)
- `src/data/preprocess.py`: build features and labels
- `src/features/indicators.py`: technical indicators
- `src/models/train_xgboost.py`: trains XGBoost and saves model
- `src/backtest/backtest_engine.py`: simple backtesting logic
- `app/dashboard.py`: Streamlit dashboard

## Docker Usage

Build and run with Docker:

```bash
docker build -t stock-prediction .
docker run -p 8501:8501 stock-prediction
```

## Notes & Next Steps

This is a minimal skeleton for demonstration. For production:

- Add logging, tests
- Better backtester (vectorbt/backtesting.py)
- Experiment tracking (MLflow/W&B)
- More robust feature pipeline
- Model versioning and CI
