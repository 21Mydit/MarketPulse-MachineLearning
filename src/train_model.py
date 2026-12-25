"""Melatih Feedforward Neural Network dan XGBoost. Jalankan: python -m src.train_model"""
import json
import joblib
import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.model_selection import GroupKFold, RandomizedSearchCV
from tensorflow.keras import layers
from xgboost import XGBRegressor

from src.evaluation import regression_metrics
from src.preprocessing import (MODEL_DIR, SEED, TARGET, build_preprocessor, engineer,
                               load_data, split_data, target_log)


def build_nn(n_features: int) -> tf.keras.Model:
    model = tf.keras.Sequential([layers.Input((n_features,))])
    for units in (256, 128, 64):
        model.add(layers.Dense(units, activation="relu"))
        model.add(layers.Dropout(0.15))
    model.add(layers.Dense(32, activation="relu"))
    model.add(layers.Dense(1))
    model.compile(optimizer=tf.keras.optimizers.Adam(1e-3), loss="mse", metrics=["mae"])
    return model


def main():
    tf.keras.utils.set_random_seed(SEED)
    MODEL_DIR.mkdir(exist_ok=True)
    train, val, test = split_data(load_data())
    prep = build_preprocessor(engineer(train))
    Xtr = prep.fit_transform(engineer(train))
    Xva, Xte = prep.transform(engineer(val)), prep.transform(engineer(test))
    ytr, yva = target_log(train), target_log(val)

    # Model 1: Neural Network (target log-harga yang distandardisasi)
    mean, std = float(ytr.mean()), float(ytr.std())
    nn = build_nn(Xtr.shape[1])
    hist = nn.fit(
        Xtr, (ytr - mean) / std, validation_data=(Xva, (yva - mean) / std),
        epochs=200, batch_size=64, verbose=0,
        callbacks=[tf.keras.callbacks.EarlyStopping(patience=20, restore_best_weights=True),
                   tf.keras.callbacks.ReduceLROnPlateau(patience=8, factor=0.5)])
    nn_pred = np.exp(nn.predict(Xte, verbose=0).ravel() * std + mean)

    # Model 2: XGBoost dengan hyperparameter tuning (CV per kelompok id)
    search = RandomizedSearchCV(
        XGBRegressor(tree_method="hist", random_state=SEED, n_jobs=2),
        {"n_estimators": [500, 800, 1100], "max_depth": [4, 5, 6, 7],
         "learning_rate": [0.03, 0.05, 0.08], "subsample": [0.7, 0.85, 1.0],
         "colsample_bytree": [0.6, 0.8, 1.0], "min_child_weight": [1, 3, 6]},
        n_iter=8, cv=GroupKFold(3), scoring="neg_root_mean_squared_error", random_state=SEED)
    search.fit(Xtr, ytr, groups=train["id"])
    xgb = search.best_estimator_
    xgb_pred = np.exp(xgb.predict(Xte))

    y = test[TARGET].to_numpy()
    report = {
        "metrics": {"Neural Network": regression_metrics(y, nn_pred),
                    "XGBoost": regression_metrics(y, xgb_pred)},
        "split": {"train": len(train), "validation": len(val), "test": len(test)},
        "n_features": int(Xtr.shape[1]), "best_params": search.best_params_,
        "target_mean": mean, "target_std": std,
        "history": {k: [float(v) for v in hist.history[k]] for k in ("loss", "val_loss")},
    }
    nn.save(MODEL_DIR / "neural_network.keras")
    joblib.dump(xgb, MODEL_DIR / "xgboost.joblib")
    joblib.dump(prep, MODEL_DIR / "preprocessor.joblib")
    pd.DataFrame({"actual": y, "Neural Network": nn_pred, "XGBoost": xgb_pred}).to_csv(
        MODEL_DIR / "test_predictions.csv", index=False)
    (MODEL_DIR / "report.json").write_text(json.dumps(report, indent=2))
    print(pd.DataFrame(report["metrics"]).T.round(4))
    print("Epoch:", len(hist.history["loss"]), "| Parameter terbaik:", search.best_params_)
    print("Split:", report["split"], "| fitur:", report["n_features"])


if __name__ == "__main__":
    main()
