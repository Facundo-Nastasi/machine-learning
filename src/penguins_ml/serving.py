"""Create Flask prediction services for saved penguin classifiers."""

from math import isfinite
from pathlib import Path

import pandas as pd
from flask import Flask, Response, jsonify, request

from penguins_ml.data import (
    CATEGORICAL_COLUMNS,
    FEATURE_COLUMNS,
    transform_features,
)
from penguins_ml.artifacts import (
    DEFAULT_ARTIFACT_DIR,
    load_model_artifact,
    model_artifact_path,
)


def create_app(
    model_name: str,
    artifact_dir: Path = DEFAULT_ARTIFACT_DIR,
) -> Flask:
    """Create a prediction API backed by a saved model artifact."""
    artifact = load_model_artifact(
        model_artifact_path(model_name, artifact_dir)
    )
    app = Flask(__name__)

    @app.get("/health")
    def health() -> tuple[Response, int]:
        return jsonify(status="ok", model=model_name), 200

    @app.post("/predict")
    def predict() -> tuple[Response, int]:
        payload = request.get_json(silent=True)
        if not isinstance(payload, dict):
            return jsonify(error="Request body must be a JSON object."), 400

        missing_fields = sorted(set(FEATURE_COLUMNS).difference(payload))
        unexpected_fields = sorted(set(payload).difference(FEATURE_COLUMNS))
        if missing_fields or unexpected_fields:
            return (
                jsonify(
                    error="Request fields do not match the model features.",
                    missing_fields=missing_fields,
                    unexpected_fields=unexpected_fields,
                ),
                400,
            )

        for column in CATEGORICAL_COLUMNS:
            value = payload[column]
            if not isinstance(value, str) or not value:
                return (
                    jsonify(error=f"'{column}' must be a non-empty string."),
                    400,
                )
            if f"{column}={value}" not in artifact.vectorizer.vocabulary_:
                return (
                    jsonify(error=f"Unsupported value for '{column}': {value}."),
                    400,
                )

        for column in FEATURE_COLUMNS:
            if column in CATEGORICAL_COLUMNS:
                continue
            value = payload[column]
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                return jsonify(error=f"'{column}' must be a number."), 400
            try:
                finite_value = isfinite(value)
            except OverflowError:
                finite_value = False
            if not finite_value:
                return jsonify(error=f"'{column}' must be finite."), 400

        features = transform_features(
            pd.DataFrame([payload]),
            artifact.vectorizer,
            artifact.scaler,
        )
        prediction = artifact.estimator.predict(features)
        species = artifact.label_encoder.inverse_transform(prediction)[0]
        return jsonify(model=model_name, species=str(species)), 200

    return app
