# Penguin Species Classification

Educational project comparing four classification models on the Palmer Penguins
dataset: Decision Tree, k-Nearest Neighbors (KNN), Support Vector Machine (SVM),
and Logistic Regression.

## Environment

Create and activate the Conda environment defined in `environment.yml`:

```bash
conda env create -f environment.yml
conda activate penguins-ml
```

In VS Code, select this environment's interpreter using **Python: Select
Interpreter**.

## Data preparation

`src/data.py` removes rows with missing values, splits the data into training
and test sets (80/20 by default), encodes `species` as numeric values, and
prepares the predictor variables. Categorical variables are one-hot encoded
with `DictVectorizer`, and numeric variables are standardized with
`StandardScaler`. Both transformers are fitted on the training data only.

The model modules import `prepare_data()` to get the arrays and fitted
transformers. For new data, `transform_features()` applies the same
transformations, and `PreparedData.label_encoder` converts predicted numeric
classes back to species names.

## Baseline models

Each model can be trained and evaluated independently from the repository root:

```bash
python -m src.decision_tree
python -m src.knn
python -m src.svm
python -m src.logistic_regression
```

Each run reports holdout accuracy and per-species precision, recall, and F1
scores. These are baseline configurations with no hyperparameter tuning.
`train_model()` in each module returns the fitted classifier and its
`PreparedData`, including the fitted feature and target transformers for later
serialization and deployment.
