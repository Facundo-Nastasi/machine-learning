"""Train and evaluate a k-nearest neighbors classifier."""

from sklearn.neighbors import KNeighborsClassifier

from penguins_ml.data import PreparedData
from penguins_ml.evaluation import train_and_evaluate as evaluate_classifier


def train_model(
    data: PreparedData | None = None,
) -> tuple[KNeighborsClassifier, PreparedData]:
    """Train the default 5-neighbor baseline and return its fitted preprocessing."""
    return evaluate_classifier(
        KNeighborsClassifier(n_neighbors=5),
        "K-Nearest Neighbors",
        data,
    )


if __name__ == "__main__":
    train_model()
