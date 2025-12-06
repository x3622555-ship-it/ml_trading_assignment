import pandas as pd

def test_features_generated():
    df = pd.read_csv("outputs/features.csv")
    assert "return" in df.columns
    assert "label" in df.columns

def test_signals_generated():
    df = pd.read_csv("outputs/signals.csv")
    assert "signal" in df.columns
