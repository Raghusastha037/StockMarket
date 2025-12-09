import pandas as pd
import numpy as np

def add_technical_indicators(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    # ✅ Ensure numeric
    for col in ["open", "high", "low", "close", "volume"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    # =========================
    # ✅ RETURN
    # =========================
    df["return"] = df["close"].pct_change()

    # =========================
    # ✅ MOVING AVERAGES
    # =========================
    df["ma_5"] = df["close"].rolling(5).mean()
    df["ma_10"] = df["close"].rolling(10).mean()
    df["ma_20"] = df["close"].rolling(20).mean()

    # =========================
    # ✅ RSI 14
    # =========================
    delta = df["close"].diff()
    gain = delta.where(delta > 0, 0.0)
    loss = -delta.where(delta < 0, 0.0)

    avg_gain = gain.rolling(14).mean()
    avg_loss = loss.rolling(14).mean()

    rs = avg_gain / avg_loss
    df["rsi_14"] = 100 - (100 / (1 + rs))

    # =========================
    # ✅ MACD
    # =========================
    ema_12 = df["close"].ewm(span=12, adjust=False).mean()
    ema_26 = df["close"].ewm(span=26, adjust=False).mean()
    df["macd"] = ema_12 - ema_26

    # =========================
    # ✅ BOLLINGER BANDS
    # =========================
    bb_mid = df["close"].rolling(20).mean()
    bb_std = df["close"].rolling(20).std()

    df["bb_h"] = bb_mid + (2 * bb_std)
    df["bb_l"] = bb_mid - (2 * bb_std)

    # =========================
    # ✅ ATR 14
    # =========================
    high_low = df["high"] - df["low"]
    high_close = np.abs(df["high"] - df["close"].shift())
    low_close = np.abs(df["low"] - df["close"].shift())

    ranges = pd.concat([high_low, high_close, low_close], axis=1)
    true_range = ranges.max(axis=1)
    df["atr_14"] = true_range.rolling(14).mean()

    # =========================
    # ✅ FINAL CLEANING
    # =========================
    df.dropna(inplace=True)

    return df
