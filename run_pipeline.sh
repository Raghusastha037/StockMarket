#!/usr/bin/env bash
set -e

# 1) Download data
python src/data/download.py --ticker AAPL --start 2015-01-01 --end 2025-01-01 --interval 1d --out_dir data/raw

# 2) Preprocess
python src/data/preprocess.py --input data/raw/AAPL_1d.csv --out data/processed/processed.parquet --horizon 1

# 3) Train model
python src/models/train_xgboost.py

# 4) Run dashboard: streamlit run app/dashboard.py