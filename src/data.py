"""Load and prepare the Palmer Penguins data for classification models."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.feature_extraction import DictVectorizer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler

TARGET_COLUMN = "species"
CATEGORICAL_COLUMNS = ("island", "sex")
NUMERIC_COLUMNS = (
    "bill_length_mm",
    "bill_depth_mm",
    "flipper_length_mm",
    "body_mass_g",
)
FEATURE_COLUMNS = CATEGORICAL_COLUMNS + NUMERIC_COLUMNS


@dataclass
class PreparedData:
    """Prepared splits and fitted transformers for training and inference."""

    X_train: np.ndarray
    X_test: np.ndarray
    y_train: np.ndarray
    y_test: np.ndarray
    vectorizer: DictVectorizer
    scaler: StandardScaler
    label_encoder: LabelEncoder


def load_penguins_data() -> pd.DataFrame:
    """Load the Seaborn penguins dataset and remove rows with missing values."""
    data = sns.load_dataset("penguins")
    return data.dropna().copy()


def transform_features(
    features: pd.DataFrame,
    vectorizer: DictVectorizer,
    scaler: StandardScaler,
) -> np.ndarray:
    """One-hot encode categories and standardize numeric features."""
    missing_columns = set(FEATURE_COLUMNS).difference(features.columns)
    if missing_columns:
        raise ValueError(f"Missing feature columns: {sorted(missing_columns)}")

    selected = features.loc[:, list(FEATURE_COLUMNS)]
    if selected.isna().any().any():
        raise ValueError("Features cannot contain missing values.")

    categorical = vectorizer.transform(
        selected.loc[:, list(CATEGORICAL_COLUMNS)].to_dict(orient="records")
    )
    numeric = scaler.transform(selected.loc[:, list(NUMERIC_COLUMNS)])
    return np.hstack((categorical.toarray(), numeric))


def prepare_data(
    test_size: float = 0.2,
    random_state: int = 42,
) -> PreparedData:
    """Create reproducible train/test splits and fit preprocessing on train only."""
    data = load_penguins_data()
    features = data.loc[:, list(FEATURE_COLUMNS)]
    target = data.loc[:, TARGET_COLUMN].astype(str)

    X_train_raw, X_test_raw, y_train_raw, y_test_raw = train_test_split(
        features,
        target,
        test_size=test_size,
        random_state=random_state,
        stratify=target,
    )

    vectorizer = DictVectorizer()
    vectorizer.fit(
        X_train_raw.loc[:, list(CATEGORICAL_COLUMNS)].to_dict(orient="records")
    )
    scaler = StandardScaler()
    scaler.fit(X_train_raw.loc[:, list(NUMERIC_COLUMNS)])

    label_encoder = LabelEncoder()
    y_train = label_encoder.fit_transform(y_train_raw)
    y_test = label_encoder.transform(y_test_raw)

    return PreparedData(
        X_train=transform_features(X_train_raw, vectorizer, scaler),
        X_test=transform_features(X_test_raw, vectorizer, scaler),
        y_train=y_train,
        y_test=y_test,
        vectorizer=vectorizer,
        scaler=scaler,
        label_encoder=label_encoder,
    )
