"""Send example penguin predictions to all four model services."""

import requests

SERVICE_URLS = {
    "decision_tree": "http://127.0.0.1:5001/predict",
    "knn": "http://127.0.0.1:5002/predict",
    "svm": "http://127.0.0.1:5003/predict",
    "logistic_regression": "http://127.0.0.1:5004/predict",
}

PENGUIN_EXAMPLES = (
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
        "bill_length_mm": 49.1,
        "bill_depth_mm": 15.0,
        "flipper_length_mm": 228,
        "body_mass_g": 5500,
    },
)


def main() -> None:
    """Request and display two predictions from each model service."""
    for model_name, url in SERVICE_URLS.items():
        for example_number, example in enumerate(PENGUIN_EXAMPLES, start=1):
            response = requests.post(url, json=example, timeout=5)
            response.raise_for_status()
            result = response.json()
            if (
                not isinstance(result, dict)
                or result.get("model") != model_name
                or not isinstance(result.get("species"), str)
            ):
                raise ValueError(f"Unexpected response from {model_name}: {result}")
            print(
                f"{model_name} example {example_number}: "
                f"{result['species']}"
            )


if __name__ == "__main__":
    main()
