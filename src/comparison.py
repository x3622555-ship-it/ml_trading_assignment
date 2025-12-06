import pandas as pd
import joblib
import os

# ================================
# Paths
# ================================
BACKTEST_PATH = "outputs/backtest_results.csv"
SUMMARY_PATH = "outputs/performance_summary.csv"
MODEL_PATH = "outputs/model.joblib"
FEATURES_PATH = "outputs/features.csv"
OUTPUT_MD = "comparison.md"

# ================================
# Load Backtest Results
# ================================
if not os.path.exists(BACKTEST_PATH):
    raise FileNotFoundError("backtest_results.csv not found in /outputs folder")

backtest_df = pd.read_csv(BACKTEST_PATH)

required_cols = ["strategy_equity", "market_equity"]
for col in required_cols:
    if col not in backtest_df.columns:
        raise ValueError(f"Missing column in backtest results: {col}")

final_strategy = backtest_df["strategy_equity"].iloc[-1]
final_market = backtest_df["market_equity"].iloc[-1]

# ================================
# Load Performance Summary
# ================================
if os.path.exists(SUMMARY_PATH):
    perf_summary = pd.read_csv(SUMMARY_PATH)
else:
    perf_summary = pd.DataFrame({
        "Metric": ["Total Strategy Return", "Total Market Return"],
        "Value": [final_strategy - 1, final_market - 1]
    })

# ================================
# Load Model & Feature Importance (if exists)
# ================================
feature_importance_text = "Feature importance not available.\n"

if os.path.exists(MODEL_PATH) and os.path.exists(FEATURES_PATH):
    model = joblib.load(MODEL_PATH)
    features_df = pd.read_csv(FEATURES_PATH)

    feature_cols = features_df.columns.tolist()

    if hasattr(model, "coef_"):
        importance_values = model.coef_[0]

        importance_df = pd.DataFrame({
            "Feature": feature_cols[:len(importance_values)],
            "Importance": importance_values
        }).sort_values(by="Importance", ascending=False)

        feature_importance_text = importance_df.to_markdown(index=False)

# ================================
# Generate comparison.md (ROOT Folder)
# ================================
with open(OUTPUT_MD, "w", encoding="utf-8") as f:
    f.write("# Trading Strategy Comparison Report\n\n")

    f.write("## Final Equity Comparison\n\n")
    f.write(f"- **Strategy Final Equity:** {final_strategy:.4f}\n")
    f.write(f"- **Market Final Equity:** {final_market:.4f}\n\n")

    f.write("## Performance Summary\n\n")
    f.write(perf_summary.to_markdown(index=False))
    f.write("\n\n")

    f.write("## Feature Importance\n\n")
    f.write(feature_importance_text)

print("✅ comparison.md successfully generated in ROOT folder!")
