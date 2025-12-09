import yfinance as yf
import pandas as pd

def get_live_intraday(symbol: str, interval: str = "1min", period: str = "1d"):
    try:
        interval_map = {
            "1min": "1m",
            "5min": "5m",
            "15min": "15m",
            "30min": "30m",
            "60min": "60m"
        }

        yf_interval = interval_map.get(interval, "1m")

        data = yf.download(
            tickers=symbol,
            interval=yf_interval,
            period=period,
            progress=False,
            auto_adjust=True  # ✅ avoids Yahoo warning
        )

        if data is None or data.empty:
            print("⚠️ Yahoo returned empty data")
            return None

        # ✅ Flatten MultiIndex (if exists)
        if isinstance(data.columns, pd.MultiIndex):
            data.columns = ['_'.join(col).strip() for col in data.columns.values]

        # ✅ Normalize column names
        rename_map = {}
        for col in data.columns:
            base = col.split('_')[0]
            rename_map[col] = base.lower()

        df = data.rename(columns=rename_map).reset_index()

        required = {"open", "high", "low", "close", "volume"}
        if not required.issubset(df.columns):
            print("⚠️ Required columns missing:", df.columns)
            return None

        return df

    except Exception as e:
        print("❌ Yahoo API Error:", e)
        return None
