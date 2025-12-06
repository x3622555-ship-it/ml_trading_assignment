import pandas as pd
import json
import joblib
import os
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score

# --- Paths ---
features_path = 'outputs/features.csv'
train_features_path = 'outputs/train_features.json'  # saved by feature_engineering
model_params_path = 'model_params.json'

if not os.path.exists(features_path):
    raise FileNotFoundError(f"{features_path} not found. Run feature_engineering.py first.")

# Load features
df = pd.read_csv(features_path)

# Load selected features (priority to saved train_features)
if os.path.exists(train_features_path):
    selected_features = pd.read_json(train_features_path, typ='series').tolist()
else:
    with open('features_config.json','r') as f:
        cfg = json.load(f)
    selected_features = cfg.get('features', [])

# Validate
for col in ['ticker','date','label']:
    if col not in df.columns:
        raise ValueError(f"Required column '{col}' missing from features.csv")

# Ensure feature columns present
selected_features = [c for c in selected_features if c in df.columns]
if not selected_features:
    raise ValueError('No selected features found in features.csv')

X = df[selected_features].fillna(0)
y = df['label']

# Load model params
if os.path.exists(model_params_path):
    with open(model_params_path,'r') as f:
        params = json.load(f)
else:
    params = {}

# Train/test split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

# Initialize model (RandomForest for feature importance)
rf_params = params.get('RandomForest', {}) if isinstance(params, dict) else {}
model = RandomForestClassifier(**rf_params, random_state=42)
model.fit(X_train, y_train)

# Cross-val
cv_scores = cross_val_score(model, X_train, y_train, cv=5, scoring='accuracy')
print('CV scores:', cv_scores)
print('Mean CV accuracy:', cv_scores.mean())

# Test metrics
y_pred = model.predict(X_test)
print('Test Accuracy:', accuracy_score(y_test, y_pred))
print('Test Precision:', precision_score(y_test, y_pred))
print('Test Recall:', recall_score(y_test, y_pred))

# Save model and test predictions
os.makedirs('outputs', exist_ok=True)
joblib.dump(model, 'outputs/best_model.pkl')

test_out = X_test.copy()
test_out['label'] = y_test
test_out['prediction'] = y_pred
test_out.to_csv('outputs/test_predictions.csv', index=False)

# Also save the features used (again) to guarantee alignment
pd.Series(selected_features).to_json('outputs/train_features.json')
print('Saved model to outputs/best_model.pkl and test predictions to outputs/test_predictions.csv')
