# ML Trading Assignment


#PROJECT STRUCTURE#

ml-trading-assignment/
│
├── data/
│   ├── market_data_ml.csv
│   └── tickers.csv
│
├── outputs/
│   ├── features.csv
│   ├── model.joblib
│   ├── signals.csv
│   ├── backtest_results.csv
│   └── performance_summary.csv
│
├── src/
│   ├── feature_engineering.py
│   ├── train_model.py
│   ├── signal_generator.py
│   ├── backtest.py
│   └── comparison.py
│
├── features_config.json
├── model_params.json
├── comparison.md
├── README.md
└── venv/

⚙️ Setup Instructions
1. Create & Activate Virtual Environment
2. Install Required Packages
pip install pandas numpy scikit-learn joblib matplotlib tabulate

3.Execution Pipeline
python src/feature_engineering.py
python src/train_model.py
python src/signal_generator.py
python src/backtest.py 
python src/comparison.py 
