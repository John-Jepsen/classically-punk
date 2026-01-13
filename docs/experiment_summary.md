# Experiment Summary

Run: `outputs/runs/20260113_225701_c9fddb1`
Best model: **xgboost**
Calibration: **isotonic**

## Cross-validation (5-fold, 95% CI)
| Model | Acc mean | Acc CI | F1 mean | F1 CI |
| --- | --- | --- | --- | --- |
| logreg | 0.576 | [0.533, 0.619] | 0.571 | [0.525, 0.618] |
| svm | 0.633 | [0.582, 0.684] | 0.628 | [0.580, 0.676] |
| gboost | 0.697 | [0.676, 0.719] | 0.691 | [0.671, 0.711] |
| xgboost | 0.676 | [0.646, 0.706] | 0.670 | [0.636, 0.703] |

## Hyperparameter tuning
| Model | Best params | Best CV score |
| --- | --- | --- |
| logreg | {"logreg__C": 0.1} | 0.5934954200374246 |
| svm | {"svm__C": 10.0, "svm__gamma": "scale"} | 0.6524800935210158 |
| gboost | {"learning_rate": 0.1, "max_depth": 4, "max_iter": 400} | 0.6997672614202962 |
| xgboost | {"colsample_bytree": 0.8, "learning_rate": 0.1, "max_depth": 6, "n_estimators": 400, "subsample": 0.8} | 0.7020660149623594 |

## Calibration (validation log loss)
| Method | Log loss |
| --- | --- |
| sigmoid | 1.0007 |
| isotonic | 0.6828 |

## Validation metrics (thresholded)
- Accuracy: 0.800
- Macro F1: 0.802

## Test metrics (thresholded)
- Accuracy: 0.700
- Macro F1: 0.695

## Hard genres (lowest F1)
| Genre | F1 |
| --- | --- |
| rock | 0.480 |
| disco | 0.615 |
| country | 0.621 |
| metal | 0.667 |
| reggae | 0.667 |