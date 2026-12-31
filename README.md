# Turbofan Engine RUL Predictor (NASA C-MAPSS FD001)

Live Demo: [https://cmapss-rul-predictor-iqrfkqd9r82vlk82ym3cdx.streamlit.app/](https://cmapss-rul-predictor-iqrfkqd9r82vlk82ym3cdx.streamlit.app/)

A PyTorch LSTM sequence model for predicting Remaining Useful Life (RUL) of turbofan engines from multi-sensor telemetry, benchmarked against a Ridge regression baseline and stress-tested under sensor dropout.

## Overview
- **Dataset:** NASA C-MAPSS (`FD001` subset; raw `archive.zip` excluded from Git).
- **Target Engineering:** Cycle-to-failure RUL capped at `125` cycles to stabilize early-life degradation learning.
- **Loss Function:** Asymmetric squared error loss penalizing late failure predictions (`pred > true`) more heavily than early predictions.
- **Interactive App:** Upload `test_FD001.txt` (and optional `RUL_FD001.txt`) in the Streamlit app to inspect engine-level RUL estimates and simulate sensor dropout.

## Results (FD001 Test Set)

| Model | Test RMSE | NASA Score | Notes |
|---|---:|---:|---|
| Ridge Baseline | 14.76 | 376.0 | Flattened sliding-window baseline |
| **LSTM (Asymmetric Loss)** | **14.69** | **337.3** | **~10.3% lower NASA risk score than Ridge** |

### Training & Overfitting Observation
- Best validation RMSE: **14.54** (checkpointed as `best_lstm_rul.pt`).
- Validation RMSE trend: `15.91` (Epoch 5) -> `16.30` (Epoch 10) -> `17.14` (Epoch 15) -> `17.83` (Epoch 20) -> `18.57` (Epoch 25), confirming post-peak overfitting on the training windows.

## Sensor Dropout Robustness

| Dropout Rate | Test RMSE | NASA Score |
|---:|---:|---:|
| 0% | 14.69 | 337.3 |
| 10% | 15.74 | 428.1 |
| 20% | 17.32 | 567.2 |
| 30% | 19.23 | 833.1 |

## Model Comparison Plot

![RUL Comparison](rul_comparison.png)

## Repository Structure
```text
cmapss-rul-predictor/
├── app.py               # Streamlit inference & dropout simulator
├── best_lstm_rul.pt     # Checkpointed PyTorch LSTM weights & metadata
├── rul_comparison.png   # Test-set comparison chart
├── requirements.txt     # Python dependencies for Streamlit Cloud
└── README.md
