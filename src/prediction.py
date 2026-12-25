
"""Memuat model tersimpan dan memprediksi satu properti."""
import json
import joblib
import numpy as np
import pandas as pd
import tensorflow as tf
import xgboost as xgb

from src.preprocessing import MODEL_DIR, engineer


def load_artifacts() -> dict:
    xgb_model = xgb.XGBRegressor()
    xgb_model.load_model(MODEL_DIR / "xgboost.json")

    return {
        "prep": joblib.load(MODEL_DIR / "preprocessor.joblib"),
        "nn": tf.keras.models.load_model(
            MODEL_DIR / "neural_network.keras"
        ),
        "xgb": xgb_model,
        "report": json.loads(
            (MODEL_DIR / "report.json").read_text()
        )
    }


def predict_price(art: dict, features: dict) -> dict:
    X = art["prep"].transform(
        engineer(pd.DataFrame([features]))
    )

    r = art["report"]

    nn = (
        art["nn"].predict(X, verbose=0).ravel()[0]
        * r["target_std"]
        + r["target_mean"]
    )

    return {
        "Neural Network": float(np.exp(nn)),
        "XGBoost": float(np.exp(art["xgb"].predict(X)[0]))
    }


def validate(f: dict) -> list:
    errors = []

    if f["sqft_basement"] >= f["sqft_living"]:
        errors.append(
            "Luas basement harus lebih kecil dari luas bangunan."
        )

    if 0 < f["yr_renovated"] < f["yr_built"]:
        errors.append(
            "Tahun renovasi tidak boleh sebelum tahun pembangunan."
        )

    return errors
