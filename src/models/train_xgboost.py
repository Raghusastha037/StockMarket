import joblib
import yaml
import os
import pandas as pd
from xgboost import XGBClassifier
from sklearn.model_selection import TimeSeriesSplit
from sklearn.metrics import f1_score, accuracy_score, roc_auc_score


def load_config(path):
    with open(path, 'r') as f:
        return yaml.safe_load(f)


def train(config_path='configs/example_config.yaml', processed_path='data/processed/processed.parquet'):
    cfg = load_config(config_path)
    df = pd.read_parquet(processed_path)

    # features
    exclude = ['future_close', 'future_return', 'label']
    features = [c for c in df.columns if c not in exclude and c not in ['Open','High','Low','Close','Adj Close','Volume']]
    X = df[features]
    y = df['label']

    tscv = TimeSeriesSplit(n_splits=5)
    fold = 0
    metrics = []
    models = []
    for train_idx, test_idx in tscv.split(X):
        fold += 1
        X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
        y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]
        model = XGBClassifier(**cfg['model']['params'])
        model.fit(X_train, y_train)
        preds = model.predict(X_test)
        prob = model.predict_proba(X_test)[:,1]
        m = {
            'fold': fold,
            'f1': f1_score(y_test, preds),
            'acc': accuracy_score(y_test, preds),
            'auc': roc_auc_score(y_test, prob)
        }
        print('Fold', fold, m)
        metrics.append(m)
        models.append(model)

    # Fit on full data
    final_model = XGBClassifier(**cfg['model']['params'])
    final_model.fit(X, y)
    os.makedirs('models', exist_ok=True)
    joblib.dump({'model': final_model, 'features': features, 'config': cfg}, 'models/xgb_model.joblib')
    print('Saved final model to models/xgb_model.joblib')
    return metrics

if __name__ == '__main__':
    train()