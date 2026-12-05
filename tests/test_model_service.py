"""Tests for persisted model artifacts and prediction API validation."""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.feature_extraction import DictVectorizer
from sklearn.preprocessing import LabelEncoder, StandardScaler

from penguins_ml.data import (
    CATEGORICAL_COLUMNS,
    NUMERIC_COLUMNS,
    PreparedData,
    transform_features,
)
from penguins_ml.artifacts import save_model_artifact
from penguins_ml.serving import create_app


class ModelServiceTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temporary_directory = TemporaryDirectory()
        self.addCleanup(self.temporary_directory.cleanup)
        artifact_dir = Path(self.temporary_directory.name)

        rows = pd.DataFrame(
            [
                {
                    "island": "Dream",
                    "sex": "Female",
                    "bill_length_mm": 39.1,
                    "bill_depth_mm": 18.7,
                    "flipper_length_mm": 181,
                    "body_mass_g": 3750,
                },
                {
                    "island": "Biscoe",
                    "sex": "Male",
                    "bill_length_mm": 46.5,
                    "bill_depth_mm": 14.5,
                    "flipper_length_mm": 210,
                    "body_mass_g": 5000,
                },
            ]
        )
        vectorizer = DictVectorizer()
        vectorizer.fit(rows.loc[:, list(CATEGORICAL_COLUMNS)].to_dict("records"))
        scaler = StandardScaler()
        scaler.fit(rows.loc[:, list(NUMERIC_COLUMNS)])
        features = transform_features(rows, vectorizer, scaler)
        labels = np.array([0, 1])
        label_encoder = LabelEncoder()
        label_encoder.fit(["Adelie", "Gentoo"])
        estimator = DummyClassifier(strategy="constant", constant=0)
        estimator.fit(features, labels)
        prepared_data = PreparedData(
            X_train=features,
            X_test=features,
            y_train=labels,
            y_test=labels,
            vectorizer=vectorizer,
            scaler=scaler,
            label_encoder=label_encoder,
        )
        save_model_artifact(
            estimator,
            prepared_data,
            "decision_tree",
            artifact_dir,
        )
        self.client = create_app("decision_tree", artifact_dir).test_client()

        self.payload = rows.iloc[0].to_dict()

    def test_saved_artifact_predicts_species(self) -> None:
        response = self.client.post("/predict", json=self.payload)

        self.assertEqual(response.status_code, 200)
        self.assertEqual(
            response.get_json(),
            {"model": "decision_tree", "species": "Adelie"},
        )

    def test_invalid_fields_and_unseen_category_are_rejected(self) -> None:
        missing_field_payload = dict(self.payload)
        del missing_field_payload["sex"]
        missing_field_response = self.client.post(
            "/predict",
            json=missing_field_payload,
        )
        unseen_category_payload = dict(self.payload, island="Unknown")
        unseen_category_response = self.client.post(
            "/predict",
            json=unseen_category_payload,
        )

        self.assertEqual(missing_field_response.status_code, 400)
        self.assertEqual(unseen_category_response.status_code, 400)


if __name__ == "__main__":
    unittest.main()
