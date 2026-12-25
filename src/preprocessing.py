"""Pemuatan data, feature engineering, pembagian data, dan preprocessing."""
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import GroupShuffleSplit
from sklearn.preprocessing import OneHotEncoder, StandardScaler

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "kc_house_data.csv"
MODEL_DIR = ROOT / "models"
SEED = 42
TARGET = "price"
RAW_FEATURES = ["bedrooms", "bathrooms", "sqft_living", "sqft_lot", "floors", "waterfront",
                "view", "condition", "grade", "sqft_above", "sqft_basement", "yr_built",
                "yr_renovated", "zipcode", "lat", "long", "sqft_living15", "sqft_lot15"]


def load_data() -> pd.DataFrame:
    return pd.read_csv(DATA_PATH)


def engineer(df: pd.DataFrame) -> pd.DataFrame:
    """Fitur turunan per baris, tanpa memakai harga (aman dari leakage)."""
    X = df[RAW_FEATURES].copy()
    X["is_renovated"] = (X["yr_renovated"] > 0).astype(int)
    X["last_update"] = X[["yr_built", "yr_renovated"]].max(axis=1)
    X["has_basement"] = (X["sqft_basement"] > 0).astype(int)
    X["living_vs_neighbor"] = X["sqft_living"] / X["sqft_living15"]
    return X.drop(columns="yr_renovated")


def split_data(df: pd.DataFrame):
    """Train/val/test (68/12/20). Rumah ber-id sama tidak tersebar di dua subset."""
    def cut(d, size):
        gss = GroupShuffleSplit(n_splits=1, test_size=size, random_state=SEED)
        a, b = next(gss.split(d, groups=d["id"]))
        return d.iloc[a], d.iloc[b]
    train_full, test = cut(df, 0.20)
    train, val = cut(train_full, 0.15)
    return train, val, test


def build_preprocessor(X: pd.DataFrame) -> ColumnTransformer:
    """Standardisasi fitur numerik dan one-hot zipcode. Di-fit hanya pada data train."""
    numeric = [c for c in X.columns if c != "zipcode"]
    return ColumnTransformer([
        ("num", StandardScaler(), numeric),
        ("zip", OneHotEncoder(handle_unknown="ignore", sparse_output=False), ["zipcode"]),
    ])


def target_log(df: pd.DataFrame) -> np.ndarray:
    return np.log(df[TARGET].to_numpy())


def outlier_summary(df: pd.DataFrame) -> pd.DataFrame:
    """Jumlah outlier menurut aturan 1,5 x IQR."""
    rows = []
    for c in ["price", "bedrooms", "bathrooms", "sqft_living", "sqft_lot"]:
        q1, q3 = df[c].quantile([0.25, 0.75])
        low, high = q1 - 1.5 * (q3 - q1), q3 + 1.5 * (q3 - q1)
        n = int(((df[c] < low) | (df[c] > high)).sum())
        rows.append({"kolom": c, "outlier": n, "persen": round(100 * n / len(df), 2)})
    return pd.DataFrame(rows)
