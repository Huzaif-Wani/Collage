"""
Program 8: Missing Value Imputation (Statistical, KNN, and Iterative Imputation)
Course: Data Science Lab (25AIL33)
"""

from numpy import isnan, mean, std
from pandas import read_csv
from sklearn.ensemble import RandomForestClassifier
from sklearn.experimental import enable_iterative_imputer  # noqa: F401
from sklearn.impute import IterativeImputer, KNNImputer, SimpleImputer
from sklearn.model_selection import RepeatedStratifiedKFold, cross_val_score
from sklearn.pipeline import Pipeline

# Segment 0: Load dataset and split features (X) from target (y)
url = "https://raw.githubusercontent.com/jbrownlee/Datasets/master/horse-colic.csv"
dataframe = read_csv(url, header=None, na_values="?")
data = dataframe.values
ix = [i for i in range(data.shape[1]) if i != 23]
X, y = data[:, ix], data[:, 23]

# Segment A: Statistical Imputation
print("===== STATISTICAL IMPUTATION =====")
print("Missing values before imputation:", sum(isnan(X).flatten()))
stat_imputer = SimpleImputer(strategy="mean")
stat_imputer.fit(X)
X_stat = stat_imputer.transform(X)
print("Missing values after imputation:", sum(isnan(X_stat).flatten()))

# Segment B: KNN Imputation + Random Forest Evaluation
print("\n===== KNN IMPUTATION + RANDOM FOREST =====")
model = RandomForestClassifier()
knn_imputer = KNNImputer()
pipeline = Pipeline(steps=[("i", knn_imputer), ("m", model)])
cv = RepeatedStratifiedKFold(n_splits=10, n_repeats=3, random_state=1)
scores = cross_val_score(
    pipeline, X, y, scoring="accuracy", cv=cv, n_jobs=-1, error_score="raise"
)
print("Mean Accuracy: %.3f (%.3f)" % (mean(scores), std(scores)))

# Segment C: Iterative Imputation
print("\n===== ITERATIVE IMPUTATION =====")
print("Missing values before imputation:", sum(isnan(X).flatten()))
iter_imputer = IterativeImputer()
iter_imputer.fit(X)
X_iter = iter_imputer.transform(X)
print("Missing values after imputation:", sum(isnan(X_iter).flatten()))
