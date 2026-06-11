
# F1 Podium Prediction Model - Deployment Guide

## Quick Start

```python
import joblib
import pandas as pd

# Load best model
model = joblib.load('models/stacking_ensemble_model.pkl')
preprocessor = joblib.load('models/preprocessor.pkl')

# Prepare input data
input_data = pd.DataFrame([{
    'grid_pos': 2,
    'driver_recent_mean_finish': 5.0,
    'pit_stops': 2,
    'q1_sec': 75.0,
    # ... other features
}])

# Make prediction
probability = model.predict_proba(input_data)[0, 1]
prediction = "PODIUM" if probability >= 0.5 else "NO PODIUM"

print(f"Prediction: {prediction}")
print(f"Probability: {probability:.1%}")
```

## Model Files

- `xgboost_model.pkl` - XGBoost classifier
- `lightgbm_model.pkl` - LightGBM classifier
- `catboost_model.pkl` - CatBoost classifier
- `stacking_ensemble_model.pkl` - **BEST MODEL** (Stacking ensemble)
- `preprocessor_model.pkl` - Feature preprocessor (must be applied before prediction)
- `metadata.json` - Model performance and configuration details

## Required Features

The model expects numerical + categorical features.
See metadata.json for complete feature list.

## Performance

- Best Model: CatBoost
- ROC-AUC: 0.9027
- Accuracy: 0.8656
- F1-Score: 0.6581

Trained on historical F1 data (1950-2024)
