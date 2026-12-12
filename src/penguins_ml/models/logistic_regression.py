"""Train and evaluate a logistic regression classifier."""

from sklearn.linear_model import LogisticRegression

from penguins_ml.data import PreparedData
from penguins_ml.evaluation import train_and_evaluate as evaluate_classifier


def train_model(
    data: PreparedData | None = None,
) -> tuple[LogisticRegression, PreparedData]:
    """Train a convergent logistic regression baseline."""
    model = LogisticRegression(max_iter=1000, random_state=42)
    return evaluate_classifier(model, "Logistic Regression", data)


if __name__ == "__main__":
    train_model()
