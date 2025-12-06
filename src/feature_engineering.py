import pandas as pd
import numpy as np
import json
import os
from sklearn.preprocessing import StandardScaler

# --- Utility: find ticker column ---
def find_ticker_column(df):
    for col in df.columns:
        c = col.lower()
        if 'ticker' in c or 'symbol' in c or 'code' in c:
            return col
    return None

# --- Load raw files ---
market_path = "market_data_ml.csv"
tickers_path = "tickers.csv"
config_path = "features_config.json"

if not os.path.exists(market_path):
    raise FileNotFoundError(f"{market_path} not found")
if not os.path.exists(tickers_path):
    raise FileNotFoundError(f"{tickers_path} not found")
if not os.path.exists(config_path):
    raise FileNotFoundError(f"{config_path} not found")

market_data = pd.read_csv(market_path)
tickers = pd.read_csv(tickers_path)

# Normalize column names (but keep originals for detection)
market_data.columns = market_data.columns.str.strip()
tickers.columns = tickers.columns.str.strip()

# Auto-detect ticker columns (case-insensitive)
market_ticker_col = find_ticker_column(market_data)
tickers_ticker_col = find_ticker_column(tickers)

if market_ticker_col is None or tickers_ticker_col is None:
    raise ValueError("Could not auto-detect ticker column in one of the CSVs. Expected column containing 'ticker' or 'symbol' or 'code'.")

# Standardize to 'ticker'
market_data = market_data.rename(columns={market_ticker_col: 'ticker'})
tickers = tickers.rename(columns={tickers_ticker_col: 'ticker'})

# Ensure date and close columns exist
if 'date' not in market_data.columns:
    raise ValueError("market_data_ml.csv must contain a 'date' column")
if 'close' not in market_data.columns:
    raise ValueError("market_data_ml.csv must contain a 'close' column")

# Parse dates and sort
market_data['date'] = pd.to_datetime(market_data['date'])
market_data = market_data.sort_values(['ticker', 'date']).reset_index(drop=True)

# Filter tickers (if tickers.csv contains a list)
if 'ticker' in tickers.columns:
    market_data = market_data[market_data['ticker'].isin(tickers['ticker'])].copy()

# Load feature config
with open(config_path, 'r') as f:
    feature_cfg = json.load(f)
selected_features = feature_cfg.get('features', [])

# --- Feature functions ---
def compute_returns(df, periods=[1,3,5]):
    for p in periods:
        col = f"return_{p}d"
        df[col] = df.groupby('ticker')['close'].pct_change(p)
    df['log_return_1d'] = np.log1p(df['return_1d'])
    return df


def compute_sma(df, windows=[10]):
    for w in windows:
        col = f"sma_{w}"
        df[col] = df.groupby('ticker')['close'].transform(lambda x: x.rolling(window=w, min_periods=1).mean())
    return df


def compute_rsi(series, period=14):
    delta = series.diff()
    gain = delta.where(delta > 0, 0.0)
    loss = -delta.where(delta < 0, 0.0)
    avg_gain = gain.rolling(period, min_periods=1).mean()
    avg_loss = loss.rolling(period, min_periods=1).mean()
    rs = avg_gain / (avg_loss.replace(0, np.nan))
    rsi = 100 - (100 / (1 + rs))
    return rsi.fillna(50)


def compute_macd(series, fast=12, slow=26):
    exp1 = series.ewm(span=fast, adjust=False).mean()
    exp2 = series.ewm(span=slow, adjust=False).mean()
    return exp1 - exp2

# --- Compute features ---
market_data = compute_returns(market_data)
market_data = compute_sma(market_data)

if 'rsi_14' in selected_features:
    market_data['rsi_14'] = market_data.groupby('ticker')['close'].transform(lambda x: compute_rsi(x, 14))
if 'macd' in selected_features or 'macd' in selected_features:
    market_data['macd'] = market_data.groupby('ticker')['close'].transform(lambda x: compute_macd(x))

# --- Label creation (classification) ---
# next-day return > 0 -> 1 else 0
market_data['label'] = market_data.groupby('ticker')['return_1d'].shift(-1)
market_data['label'] = (market_data['label'] > 0).astype(int)

# --- Select features to keep ---
# Ensure selected_features exist; fall back to available numeric engineered features
existing_features = [c for c in selected_features if c in market_data.columns]
# if feature config empty, take common engineered
if not existing_features:
    fallback = [c for c in ['return_1d','return_3d','return_5d','log_return_1d','sma_10','rsi_14','macd'] if c in market_data.columns]
    existing_features = fallback

features_to_keep = existing_features + ['close','date','ticker','label']
market_output = market_data[features_to_keep].copy()

# --- Scaling ---
num_cols = [c for c in existing_features if c not in ['ticker','date']]
if num_cols:
    scaler = StandardScaler()
    market_output[num_cols] = scaler.fit_transform(market_output[num_cols].fillna(0))

# --- Save outputs ---
os.makedirs('outputs', exist_ok=True)
market_output.to_csv('outputs/features.csv', index=False)
# Save the list of features used during training for later alignment
pd.Series(existing_features).to_json('outputs/train_features.json')
print("Saved outputs/features.csv and outputs/train_features.json")
