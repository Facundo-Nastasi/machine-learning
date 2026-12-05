"""Train and evaluate a support vector machine classifier."""

from sklearn.svm import SVC

from penguins_ml.data import PreparedData
from penguins_ml.evaluation import train_and_evaluate as evaluate_classifier


def train_model(
    data: PreparedData | None = None,
) -> tuple[SVC, PreparedData]:
    """Train the default RBF-kernel SVM baseline."""
    return evaluate_classifier(
        SVC(random_state=42),
        "Support Vector Machine",
        data,
    )


if __name__ == "__main__":
    train_model()
