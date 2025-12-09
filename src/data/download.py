import yfinance as yf
import argparse
import os
import pandas as pd

def download(ticker, start, end, interval, out_dir='data/raw'):
    os.makedirs(out_dir, exist_ok=True)
    print(f"Downloading {ticker} {start} -> {end} @ {interval}")
    df = yf.download(ticker, start=start, end=end, interval=interval, progress=False)
    if df.empty:
        raise RuntimeError('No data downloaded — check ticker / date range')
    path = os.path.join(out_dir, f"{ticker}_{interval}.csv")
    df.to_csv(path)
    print('Saved to', path)
    return path

if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--ticker', default='AAPL')
    p.add_argument('--start', default='2015-01-01')
    p.add_argument('--end', default='2025-01-01')
    p.add_argument('--interval', default='1d')
    p.add_argument('--out_dir', default='data/raw')
    args = p.parse_args()
    download(args.ticker, args.start, args.end, args.interval, args.out_dir)