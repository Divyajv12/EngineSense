import pandas as pd
from sklearn.metrics import (
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    mean_absolute_error,
    root_mean_squared_error,
)


def eval_classifier(name, y_true, y_pred):
    cm = confusion_matrix(y_true, y_pred)
    return {
        "model": name,
        "precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 4),
        "f1_score": round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
        "tn": int(cm[0, 0]),
        "fp": int(cm[0, 1]),
        "fn": int(cm[1, 0]),
        "tp": int(cm[1, 1]),
    }


def eval_regressor(name, y_true, y_pred):
    return {
        "model": name,
        "mae_cycles": round(float(mean_absolute_error(y_true, y_pred)), 2),
        "rmse_cycles": round(float(root_mean_squared_error(y_true, y_pred)), 2),
    }


def build_comparison_table(results):
    df = pd.DataFrame(results)
    return df.sort_values("f1_score", ascending=False).reset_index(drop=True)
