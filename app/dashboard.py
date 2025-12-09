# app/dashboard_advanced.py
import sys
import os

# force StockMarket root into PYTHONPATH
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)

import streamlit as st
import joblib
import pandas as pd
import numpy as np
import plotly.express as px
from src.backtest.backtest_engine import simple_backtest
from src.models.ensemble_predict import predict_ensemble


st.set_page_config(layout='wide', page_title='Advanced Stock ML Dashboard')

st.title("Advanced Stock Prediction Dashboard")

col1, col2 = st.columns([1,3])
with col1:
    if 'artifact' not in st.session_state:
        st.session_state['artifact'] = None
    if st.button('Load model & data'):
        try:
            st.session_state['artifact'] = joblib.load('models/xgb_model.joblib')
            st.success('XGB model loaded')
        except Exception as e:
            st.error(f'Error loading XGB model: {e}')

    model_choice = st.selectbox('Model for predictions', ['xgboost', 'lstm', 'ensemble'])
    threshold = st.slider('Threshold for signal', 0.5, 0.95, 0.55, 0.01)
    run_live = st.checkbox('Enable live price & prediction', value=False)

with col2:
    # load processed data
    try:
        df = pd.read_parquet('data/processed/processed.parquet')
        st.write(f"Processed data rows: {len(df)}")
    except Exception as e:
        st.error('Could not load processed data: ' + str(e))
        st.stop()

# Predictions
if model_choice == 'xgboost':
    artifact = st.session_state.get('artifact')
    if artifact is None:
        st.info('Load the XGBoost artifact first')
        st.stop()
    features = artifact['features']
    model = artifact['model']
    probs = pd.Series(model.predict_proba(df[features])[:,1], index=df.index, name='prob')
elif model_choice == 'lstm':
    try:
        from tensorflow.keras.models import load_model
        import joblib as jl
        meta = jl.load('models/lstm_meta.joblib')
        lstm = load_model('models/lstm_model.h5')
        # prepare sequence predictions (same as ensemble approach)
        scaler = meta['scaler']; feats = meta['features']; seq_len = meta['seq_len']
        arr = scaler.transform(df[feats])
        X_seq = []
        for i in range(seq_len, len(arr)+1):
            X_seq.append(arr[i-seq_len:i])
        X_seq = np.array(X_seq)
        preds = lstm.predict(X_seq, verbose=0).flatten()
        # pad beginning
        probs = pd.Series(np.concatenate([np.zeros(len(df)-len(preds)), preds]), index=df.index, name='prob')
    except Exception as e:
        st.error('Failed to generate LSTM predictions: ' + str(e))
        st.stop()
else:
    # ensemble
    preds_df = predict_ensemble(df)
    probs = preds_df['ensemble']

st.subheader('Latest predictions')
st.dataframe(pd.DataFrame({'prob': probs.tail(20)}))

# Backtest controls
st.subheader('Backtest')
bt = simple_backtest(df, probs, threshold=threshold, transaction_cost=0.0005)
st.line_chart(bt['cumulative'])

c1, c2 = st.columns(2)
with c1:
    st.metric('Total Return', f"{float(bt['total_return']*100):.2f}%")
with c2:
    st.metric('Daily Sharpe', f"{float(bt['daily_sharpe']):.3f}")

# Live price & prediction
if run_live:
    import yfinance as yf, datetime
    ticker = st.text_input('Ticker for live', value='AAPL')
    if st.button('Fetch live'):
        latest = yf.download(ticker, period='5d', interval='1d', progress=False)
        last_close = latest['Close'].iloc[-1]
        st.write('Last close:', last_close)
        # Make a simple live prediction by computing features for the last row + predict
        st.info('Live prediction currently uses XGBoost features (if model loaded).')
        if model_choice == 'xgboost' and st.session_state.get('artifact'):
            art = st.session_state['artifact']
            feats = art['features']
            # We need to compute indicators for latest row -> reuse your indicator function
            from src.features.indicators import add_technical_indicators
            raw = latest.copy()
            raw = add_technical_indicators(raw)
            raw = raw.dropna()
            if len(raw) > 0:
                row = raw.iloc[-1:]
                prob_live = art['model'].predict_proba(row[feats])[:,1][0]
                st.metric('Live UP probability', f"{prob_live:.3f}")
            else:
                st.warning('Not enough recent history to compute indicators.')
        else:
            st.warning('Load XGBoost model and choose xgboost mode for live XGBoost prediction.')

st.markdown('---')
st.caption('Advanced dashboard: XGBoost + LSTM + ensemble support. You can extend this to show feature importance, SHAP, and interactive trade simulation.')
