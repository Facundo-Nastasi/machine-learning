"""Run one model's local Flask prediction service."""

import argparse

from penguins_ml.artifacts import MODEL_NAMES
from penguins_ml.serving import create_app

DEFAULT_PORTS = {
    "decision_tree": 5001,
    "knn": 5002,
    "svm": 5003,
    "logistic_regression": 5004,
}


def main() -> None:
    """Parse service options and start the selected model API."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=MODEL_NAMES, required=True)
    parser.add_argument("--port", type=int)
    arguments = parser.parse_args()
    port = (
        arguments.port
        if arguments.port is not None
        else DEFAULT_PORTS[arguments.model]
    )
    create_app(arguments.model).run(
        host="127.0.0.1",
        port=port,
        debug=False,
    )


if __name__ == "__main__":
    main()
