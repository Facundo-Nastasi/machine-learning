"""Train and evaluate a k-nearest neighbors classifier."""

from sklearn.neighbors import KNeighborsClassifier

from src.data import PreparedData
from src.evaluation import train_and_evaluate as evaluate_classifier


def train_model() -> tuple[KNeighborsClassifier, PreparedData]:
    """Train the default 5-neighbor baseline and return its fitted preprocessing."""
    return evaluate_classifier(
        KNeighborsClassifier(n_neighbors=5),
        "K-Nearest Neighbors",
    )


if __name__ == "__main__":
    train_model()
