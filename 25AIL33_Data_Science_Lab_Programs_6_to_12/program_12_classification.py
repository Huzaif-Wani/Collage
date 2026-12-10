"""
Program 12: Binary and Multi-Class Classification using Logistic Regression
Course: Data Science Lab (25AIL33)
"""

import numpy as np
from sklearn.datasets import load_breast_cancer, load_iris
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split

# Segment 1: Binary Classification (Breast Cancer Dataset)
data = load_breast_cancer()
X, y = data.data, data.target  # Binary target (0 = malignant, 1 = benign)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

bin_model = LogisticRegression(max_iter=10000)
bin_model.fit(X_train, y_train)
y_pred = bin_model.predict(X_test)

print("Binary Classification (Breast Cancer)")
print("Accuracy:", accuracy_score(y_test, y_pred))
print("Confusion Matrix:\n", confusion_matrix(y_test, y_pred))
print("Classification Report:\n", classification_report(y_test, y_pred))

# Segment 2: Multi-class Classification (Iris Dataset)
iris = load_iris()
X, y = iris.data, iris.target  # 3 classes (Setosa, Versicolor, Virginica)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

multi_model = LogisticRegression(max_iter=10000)
multi_model.fit(X_train, y_train)
y_pred = multi_model.predict(X_test)

print("\nMulti-class Classification (Iris Dataset)")
print("Accuracy:", accuracy_score(y_test, y_pred))
print("Confusion Matrix:\n", confusion_matrix(y_test, y_pred))
print(
    "Classification Report:\n",
    classification_report(y_test, y_pred, target_names=iris.target_names),
)
