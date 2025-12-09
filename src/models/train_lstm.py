# src/models/train_lstm.py
import os
import yaml
import numpy as np
import pandas as pd
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint
from sklearn.preprocessing import StandardScaler

def load_config(path='configs/example_config.yaml'):
    with open(path,'r') as f:
        return yaml.safe_load(f)

def prepare_sequences(df, features, seq_len=10):
    X, y = [], []
    for i in range(seq_len, len(df)):
        X.append(df[features].iloc[i-seq_len:i].values)
        y.append(df['label'].iloc[i])
    return np.array(X), np.array(y)

def train(config_path='configs/example_config.yaml', processed_path='data/processed/processed.parquet'):
    cfg = load_config(config_path)
    df = pd.read_parquet(processed_path)

    exclude = ['future_close','future_return','label']
    features = [c for c in df.columns if c not in exclude and c not in ['Open','High','Low','Close','Adj Close','Volume']]
    seq_len = cfg.get('lstm', {}).get('seq_len', 20)

    # scale features
    scaler = StandardScaler()
    df[features] = scaler.fit_transform(df[features])

    X, y = prepare_sequences(df, features, seq_len=seq_len)

    # simple train/val split (time series)
    split = int(0.8 * len(X))
    X_train, X_val = X[:split], X[split:]
    y_train, y_val = y[:split], y[split:]

    model = Sequential([
        LSTM(cfg.get('lstm', {}).get('units', 64), input_shape=(X.shape[1], X.shape[2])),
        Dropout(cfg.get('lstm', {}).get('dropout', 0.2)),
        Dense(1, activation='sigmoid')
    ])
    model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])

    os.makedirs('models', exist_ok=True)
    ckpt = ModelCheckpoint('models/lstm_model.h5', save_best_only=True, monitor='val_loss')
    es = EarlyStopping(patience=10, restore_best_weights=True, monitor='val_loss')

    model.fit(X_train, y_train, validation_data=(X_val, y_val),
              epochs=cfg.get('lstm', {}).get('epochs', 50),
              batch_size=cfg.get('lstm', {}).get('batch_size', 64),
              callbacks=[ckpt, es])

    # Save scaler
    import joblib
    joblib.dump({'scaler': scaler, 'features': features, 'seq_len': seq_len}, 'models/lstm_meta.joblib')

    print('Saved LSTM model and metadata to models/')
    return model

if __name__ == '__main__':
    train()
