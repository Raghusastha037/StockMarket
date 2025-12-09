# src/models/xgb_optuna_tune.py
import optuna
import pandas as pd
import yaml
import joblib
import os
from sklearn.model_selection import TimeSeriesSplit
from sklearn.metrics import roc_auc_score
from xgboost import XGBClassifier

def load_config(path='configs/example_config.yaml'):
    with open(path,'r') as f:
        return yaml.safe_load(f)

def objective(trial):
    cfg = load_config()
    df = pd.read_parquet('data/processed/processed.parquet')
    exclude = ['future_close','future_return','label']
    features = [c for c in df.columns if c not in exclude and c not in ['Open','High','Low','Close','Adj Close','Volume']]
    X = df[features].values
    y = df['label'].values

    params = {
        'n_estimators': trial.suggest_int('n_estimators', 50, 500),
        'max_depth': trial.suggest_int('max_depth', 3, 10),
        'learning_rate': trial.suggest_float('learning_rate', 1e-4, 0.3, log=True),
        'subsample': trial.suggest_float('subsample', 0.5, 1.0),
        'colsample_bytree': trial.suggest_float('colsample_bytree', 0.5, 1.0),
        'use_label_encoder': False,
        'eval_metric': 'logloss'
    }

    tscv = TimeSeriesSplit(n_splits=3)
    scores = []
    for train_idx, test_idx in tscv.split(X):
        X_train, X_test = X[train_idx], X[test_idx]
        y_train, y_test = y[train_idx], y[test_idx]
        model = XGBClassifier(**params)
        model.fit(X_train, y_train)
        prob = model.predict_proba(X_test)[:,1]
        scores.append(roc_auc_score(y_test, prob))
    return sum(scores) / len(scores)

if __name__ == '__main__':
    os.makedirs('optuna', exist_ok=True)
    study = optuna.create_study(direction='maximize')
    study.optimize(objective, n_trials=30)
    print('Best params', study.best_params)
    # Save best params
    import json
    with open('optuna/best_xgb_params.json', 'w') as f:
        json.dump(study.best_params, f)
