"""Save and load fitted classifiers with their preprocessing transformers."""

from dataclasses import dataclass
from pathlib import Path

import joblib
from sklearn.base import ClassifierMixin
from sklearn.feature_extraction import DictVectorizer
from sklearn.preprocessing import LabelEncoder, StandardScaler

from penguins_ml.data import PreparedData

DEFAULT_ARTIFACT_DIR = Path(__file__).resolve().parents[2] / "artifacts"
MODEL_NAMES = (
    "decision_tree",
    "knn",
    "svm",
    "logistic_regression",
)


@dataclass
class ModelArtifact:
    """A fitted classifier and the transformers required for inference."""

    estimator: ClassifierMixin
    vectorizer: DictVectorizer
    scaler: StandardScaler
    label_encoder: LabelEncoder


def model_artifact_path(
    model_name: str,
    artifact_dir: Path = DEFAULT_ARTIFACT_DIR,
) -> Path:
    """Return a known model's artifact path."""
    if model_name not in MODEL_NAMES:
        raise ValueError(f"Unknown model name: {model_name}")
    return artifact_dir / f"{model_name}.joblib"


def save_model_artifact(
    estimator: ClassifierMixin,
    data: PreparedData,
    model_name: str,
    artifact_dir: Path = DEFAULT_ARTIFACT_DIR,
) -> Path:
    """Persist a classifier together with its fitted preprocessing."""
    path = model_artifact_path(model_name, artifact_dir)
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(
        ModelArtifact(
            estimator=estimator,
            vectorizer=data.vectorizer,
            scaler=data.scaler,
            label_encoder=data.label_encoder,
        ),
        path,
    )
    return path


def load_model_artifact(path: Path) -> ModelArtifact:
    """Load a trusted artifact created by :func:`save_model_artifact`."""
    artifact = joblib.load(path)
    if not isinstance(artifact, ModelArtifact):
        raise ValueError(f"Invalid model artifact: {path}")
    return artifact
