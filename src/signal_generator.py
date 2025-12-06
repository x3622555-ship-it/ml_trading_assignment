import pandas as pd
import joblib
import os
import json

# --- Paths ---
features_path = 'outputs/features.csv'
model_path = 'outputs/best_model.pkl'
train_features_path = 'outputs/train_features.json'

if not os.path.exists(features_path):
    raise FileNotFoundError('outputs/features.csv not found. Run feature_engineering.py')
if not os.path.exists(model_path):
    raise FileNotFoundError('outputs/best_model.pkl not found. Run train_model.py')

# Load data and model
df = pd.read_csv(features_path)
model = joblib.load(model_path)

# Load feature list
if os.path.exists(train_features_path):
    selected_features = pd.read_json(train_features_path, typ='series').tolist()
else:
    with open('features_config.json','r') as f:
        cfg = json.load(f)
    selected_features = cfg.get('features', [])

# Ensure selected features present
selected_features = [c for c in selected_features if c in df.columns]
if not selected_features:
    raise ValueError('No feature columns found for prediction')

X = df[selected_features].fillna(0)

# Predict
df['prediction'] = model.predict(X)
# If model.probabilities available, store prob for label=1
if hasattr(model, 'predict_proba'):
    df['pred_prob'] = model.predict_proba(X)[:,1]

# Keep label (if present) for evaluation downstream
if 'label' in df.columns:
    df['label'] = df['label']

# Save signals (ensure close present for backtest)
if 'close' not in df.columns:
    raise ValueError('Close column is required in features.csv for backtesting')

os.makedirs('outputs', exist_ok=True)
df.to_csv('outputs/signals.csv', index=False)
print('Saved outputs/signals.csv')
