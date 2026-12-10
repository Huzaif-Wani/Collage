"""
Program 7: Principal Component Analysis (PCA) & Dimensionality Reduction Evaluation
Course: Data Science Lab (25AIL33)
"""

import matplotlib.pyplot as plt
import pandas as pd
from sklearn.datasets import load_breast_cancer
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score
from sklearn.preprocessing import StandardScaler

# Segment 1: Load dataset and convert into a DataFrame
cancer = load_breast_cancer()
df = pd.DataFrame(cancer.data, columns=cancer.feature_names)
df["target"] = pd.Series(data=cancer.target, index=df.index)

X = df.iloc[:, 0:30]
y = df["target"]

# Segment 2: Standardize the features
standardized = StandardScaler()
standardized.fit(X)
scaled_data = standardized.transform(X)

# Segment 3: Fit and transform scaled data into 3 Principal Components
pca = PCA(n_components=3)
pca.fit(scaled_data)
x_pca = pca.transform(scaled_data)

print("Scaled shape:", scaled_data.shape)
print("PCA shape:", x_pca.shape)

# Segment 4: Plot 3D PCA visualization
fig = plt.figure(figsize=(15, 8))
ax = fig.add_subplot(111, projection="3d")
ax.scatter(x_pca[:, 0], x_pca[:, 1], x_pca[:, 2], c=y, s=60)
ax.set_xlabel("First Principal Component")
ax.set_ylabel("Second Principal Component")
ax.set_zlabel("Third Principal Component")
ax.view_init(30, 120)
plt.show()

# Segment 5: Evaluate dimensionality reduction (Original 30 features vs 10 PCA components)
log_reg = LogisticRegression(max_iter=1000)
orig_scores = cross_val_score(log_reg, scaled_data, y, cv=5, scoring="accuracy")
print("Original Data - Logistic Regression Accuracy:", orig_scores.mean())

pca_10 = PCA(n_components=10)
X_pca_10 = pca_10.fit_transform(scaled_data)

pca_scores = cross_val_score(log_reg, X_pca_10, y, cv=5, scoring="accuracy")
print("PCA Reduced Data - Logistic Regression Accuracy:", pca_scores.mean())
