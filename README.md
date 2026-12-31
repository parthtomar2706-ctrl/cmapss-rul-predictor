# Turbofan Engine RUL Predictor (NASA C-MAPSS FD001)

PyTorch LSTM regressor trained with asymmetric loss to predict Remaining Useful Life (RUL) from turbofan sensor telemetry.

## Results (FD001 Test Set, RUL cap = 125)
| Model | Test RMSE | NASA Score |
|---|---|---|
| Ridge Baseline | 14.76 | 376.0 |
| **LSTM (Asymmetric Loss)** | **14.69** | **337.3** |

*Note: Best validation RMSE was 14.54 (early epochs); val RMSE rose from 15.91 (epoch 5) to 18.57 (epoch 25), showing overfitting after the checkpointed epoch.*

## Sensor Dropout Robustness
| Dropout | RMSE | NASA Score |
|---|---|---|
| 0% | 14.69 | 337.3 |
| 10% | 15.74 | 428.1 |
| 20% | 17.32 | 567.2 |
| 30% | 19.23 | 833.1 |

![RUL Comparison](rul_comparison.png)
