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

Future model modules can import `prepare_data()` to get the arrays and fitted
transformers. For new data, `transform_features()` applies the same
transformations, and `PreparedData.label_encoder` converts predicted numeric
classes back to species names.
