"""Scores shared by the classical and neural notebooks, so every model is judged the same way."""
import numpy as np
from sklearn.metrics import (accuracy_score, f1_score, mean_absolute_error, mean_squared_error, precision_score,
                             r2_score, recall_score, roc_auc_score)


def regression_metrics(actual, predicted) -> dict:
    """MAE and RMSE in euros, plus R² (share of rent variance explained)."""
    return {
        "MAE": mean_absolute_error(actual, predicted),
        "RMSE": np.sqrt(mean_squared_error(actual, predicted)),
        "R2": r2_score(actual, predicted),
    }


def classification_metrics(labels, predicted, premium_scores) -> dict:
    """Threshold metrics from the 0/1 predictions, and ROC AUC from the continuous scores."""
    return {
        "accuracy": accuracy_score(labels, predicted),
        "precision": precision_score(labels, predicted, zero_division=0),
        "recall": recall_score(labels, predicted),
        "F1": f1_score(labels, predicted),
        "ROC_AUC": roc_auc_score(labels, premium_scores),
    }
