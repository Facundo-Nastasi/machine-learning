"""Train and evaluate a support vector machine classifier."""

from sklearn.svm import SVC

from src.data import PreparedData
from src.evaluation import train_and_evaluate as evaluate_classifier


def train_model() -> tuple[SVC, PreparedData]:
    """Train the default RBF-kernel SVM baseline."""
    return evaluate_classifier(SVC(random_state=42), "Support Vector Machine")


if __name__ == "__main__":
    train_model()
