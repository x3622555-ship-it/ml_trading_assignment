import pandas as pd
import os

# ================================
# Paths
# ================================
SIGNALS_PATH = "outputs/signals.csv"
OUTPUT_PATH = "outputs/backtest_results.csv"

# ================================
# Safety Checks
# ================================
if not os.path.exists(SIGNALS_PATH):
    raise FileNotFoundError("signals.csv not found in /outputs folder")

df = pd.read_csv(SIGNALS_PATH)

# Detect correct signal column
if "signal" in df.columns:
    signal_col = "signal"
elif "prediction" in df.columns:
    signal_col = "prediction"
else:
    raise ValueError("signals.csv must contain either 'signal' or 'prediction' column")

print(f"✅ Using signal column: {signal_col}")

# Required columns
required_cols = ["date", "close", signal_col]
for col in required_cols:
    if col not in df.columns:
        raise ValueError(f"Required column '{col}' missing from signals.csv")

# ================================
# Prepare Data
# ================================
df["date"] = pd.to_datetime(df["date"], errors="coerce")
df = df.sort_values("date").reset_index(drop=True)

# Convert signal to trading position
# 1 = Long, 0 = No position
df["position"] = df[signal_col].shift(1).fillna(0)

# Daily returns
df["market_return"] = df["close"].pct_change().fillna(0)

# Strategy returns
df["strategy_return"] = df["position"] * df["market_return"]

# Cumulative performance
df["market_equity"] = (1 + df["market_return"]).cumprod()
df["strategy_equity"] = (1 + df["strategy_return"]).cumprod()

# ================================
# Performance Metrics
# ================================
total_strategy_return = df["strategy_equity"].iloc[-1] - 1
total_market_return = df["market_equity"].iloc[-1] - 1

summary = pd.DataFrame({
    "Metric": ["Total Strategy Return", "Total Market Return"],
    "Value": [total_strategy_return, total_market_return]
})

# ================================
# Save Output
# ================================
os.makedirs("outputs", exist_ok=True)

df.to_csv(OUTPUT_PATH, index=False)
summary.to_csv("outputs/performance_summary.csv", index=False)

print("✅ Backtest completed successfully!")
print("✅ Results saved to: outputs/backtest_results.csv")
print("✅ Summary saved to: outputs/performance_summary.csv")
