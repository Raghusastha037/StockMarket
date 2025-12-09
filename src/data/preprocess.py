import pandas as pd
import os
from src.features.indicators import add_technical_indicators


def preprocess(input_csv, out_path=None, horizon=1):
    df = pd.read_csv(input_csv, parse_dates=True, index_col=0)
    df = add_technical_indicators(df)

    # Label: future return over horizon
    df['future_close'] = df['close'].shift(-horizon)
    df['future_return'] = df['future_close'] / df['close'] - 1
    df['label'] = (df['future_return'] > 0).astype(int)

    # Drop rows with NaNs or missing label
    df = df.dropna()

    if out_path:
        os.makedirs(os.path.dirname(out_path), exist_ok=True)
        df.to_parquet(out_path)
        print('Saved processed dataset to', out_path)

    return df

if __name__ == '__main__':
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument('--input', required=True)
    p.add_argument('--out', default='data/processed/processed.parquet')
    p.add_argument('--horizon', type=int, default=1)
    args = p.parse_args()
    preprocess(args.input, args.out, args.horizon)