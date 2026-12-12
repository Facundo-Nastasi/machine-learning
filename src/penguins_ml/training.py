"""Train all baseline classifiers and save their inference artifacts."""

from collections.abc import Callable
from pathlib import Path

from sklearn.base import ClassifierMixin

from penguins_ml.artifacts import DEFAULT_ARTIFACT_DIR, save_model_artifact
from penguins_ml.data import PreparedData, prepare_data
from penguins_ml.models.decision_tree import train_model as train_decision_tree
from penguins_ml.models.knn import train_model as train_knn
from penguins_ml.models.logistic_regression import (
    train_model as train_logistic_regression,
)
from penguins_ml.models.svm import train_model as train_svm

Trainer = Callable[[PreparedData], tuple[ClassifierMixin, PreparedData]]
MODEL_TRAINERS: dict[str, Trainer] = {
    "decision_tree": train_decision_tree,
    "knn": train_knn,
    "svm": train_svm,
    "logistic_regression": train_logistic_regression,
}


def train_and_save_models(
    artifact_dir: Path = DEFAULT_ARTIFACT_DIR,
) -> dict[str, Path]:
    """Train every model on one shared split and save its artifact."""
    data = prepare_data()
    saved_artifacts: dict[str, Path] = {}

    for model_name, train_model in MODEL_TRAINERS.items():
        estimator, prepared_data = train_model(data)
        path = save_model_artifact(
            estimator,
            prepared_data,
            model_name,
            artifact_dir,
        )
        print(f"Saved {model_name} artifact to {path}")
        saved_artifacts[model_name] = path

    return saved_artifacts


if __name__ == "__main__":
    train_and_save_models()
