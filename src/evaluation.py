"""Metrik regresi, dihitung pada skala harga asli (USD)."""
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


def regression_metrics(y_true, y_pred) -> dict:
    mse = mean_squared_error(y_true, y_pred)
    return {"MAE": float(mean_absolute_error(y_true, y_pred)), "MSE": float(mse),
            "RMSE": float(mse ** 0.5), "R2": float(r2_score(y_true, y_pred))}
