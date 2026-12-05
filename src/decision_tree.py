"""Train and evaluate a decision tree classifier."""

from sklearn.tree import DecisionTreeClassifier

from src.data import PreparedData
from src.evaluation import train_and_evaluate as evaluate_classifier


def train_model() -> tuple[DecisionTreeClassifier, PreparedData]:
    """Train the decision tree baseline and return its fitted preprocessing."""
    return evaluate_classifier(
        DecisionTreeClassifier(random_state=42),
        "Decision Tree",
    )


if __name__ == "__main__":
    train_model()
