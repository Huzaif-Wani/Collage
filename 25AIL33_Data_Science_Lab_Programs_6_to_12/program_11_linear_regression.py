"""
Program 11: Linear Regression
Course: Data Science Lab (25AIL33)
"""

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

# Segment 1: Load dataset and encode categorical target into numeric
df = pd.read_csv("sonar.csv", header=None)
X = df.iloc[:, :-1].values
y = df.iloc[:, -1].values

encoder = LabelEncoder()
y = encoder.fit_transform(y)

# Segment 2: Split into train/test sets and train Linear Regression
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

model = LinearRegression()
model.fit(X_train, y_train)

# Segment 3: Predict on test set and evaluate performance
y_pred = model.predict(X_test)

mse = mean_squared_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)

print("Intercept:", model.intercept_)
print("First 5 Coefficients:", model.coef_[:5])
print("Mean Squared Error:", mse)
print("R2 Score:", r2)
