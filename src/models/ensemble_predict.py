# src/models/ensemble_predict.py
import joblib
import numpy as np
import pandas as pd
from tensorflow.keras.models import load_model
from prophet import Prophet

def load_xgb(path='models/xgb_model.joblib'):
    return joblib.load(path)

def load_lstm(meta_path='models/lstm_meta.joblib', model_path='models/lstm_model.h5'):
    meta = joblib.load(meta_path)
    model = load_model(model_path)
    return model, meta

def predict_ensemble(df, date_index=None):
    # df = processed df aligned with indices
    # XGB
    xgb_art = load_xgb()
    model_xgb = xgb_art['model']
    features = xgb_art['features']
    xgb_prob = pd.Series(model_xgb.predict_proba(df[features])[:,1], index=df.index, name='xgb')

    # LSTM
    lstm_model, meta = load_lstm()
    seq_len = meta['seq_len']
    scaler = meta['scaler']
    features_lstm = meta['features']
    # prepare last sequences
    X_seq = []
    arr = scaler.transform(df[features_lstm])
    for i in range(seq_len, len(arr)+1):
        X_seq.append(arr[i-seq_len:i])
    X_seq = np.array(X_seq)
    lstm_pred = lstm_model.predict(X_seq, verbose=0).flatten()
    lstm_series = pd.Series(np.concatenate([np.zeros(len(df)-len(lstm_pred)), lstm_pred]), index=df.index, name='lstm')

    # Prophet (simple): fit on close and predict next day probability via trend direction
    prophet_probs = pd.Series(0.5, index=df.index, name='prophet')  # placeholder

    # Ensemble weighted average
    w = {'xgb':0.5, 'lstm':0.4, 'prophet':0.1}
    ensemble_prob = w['xgb']*xgb_prob + w['lstm']*lstm_series + w['prophet']*prophet_probs
    return pd.DataFrame({'xgb': xgb_prob, 'lstm': lstm_series, 'prophet': prophet_probs, 'ensemble': ensemble_prob})

if __name__ == '__main__':
    df = pd.read_parquet('data/processed/processed.parquet')
    df = df.sort_index()
    preds = predict_ensemble(df)
    print(preds.tail(10))
