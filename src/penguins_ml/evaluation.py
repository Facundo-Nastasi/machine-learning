"""Shared training and evaluation helpers for classifier modules."""

from __future__ import annotations

from typing import TypeVar

from sklearn.base import ClassifierMixin
from sklearn.metrics import accuracy_score, classification_report

from penguins_ml.data import PreparedData, prepare_data

Classifier = TypeVar("Classifier", bound=ClassifierMixin)


def train_and_evaluate(
    model: Classifier,
    model_name: str,
    data: PreparedData | None = None,
) -> tuple[Classifier, PreparedData]:
    """Train a classifier, print holdout metrics, and return model and data."""
    if data is None:
        data = prepare_data()

    model.fit(data.X_train, data.y_train)
    predictions = model.predict(data.X_test)
    accuracy = accuracy_score(data.y_test, predictions)

    print(f"{model_name} accuracy: {accuracy:.3f}")
    print(
        classification_report(
            data.y_test,
            predictions,
            target_names=data.label_encoder.classes_,
            digits=3,
        )
    )
    return model, data
