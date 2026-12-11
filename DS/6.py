"""
Program 6: Correlation Matrix Heatmap & One-Way ANOVA
Course: Data Science Lab (25AIL33)
"""

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
import statsmodels.api as sm
from statsmodels.formula.api import ols

# Segment 0: Load dataset and compute correlation matrix
df = pd.read_csv("housing.csv")
corr_matrix = df.corr(numeric_only=True)
print("Correlation Matrix:\n", corr_matrix)

# Segment A: Plot correlation heatmap
plt.figure(figsize=(12, 8))
sns.heatmap(corr_matrix, annot=True, cmap="coolwarm", fmt=".2f")
plt.title("Correlation Matrix Heatmap")
plt.show()

# Segment B: Interpret and filter strong correlations with housing price (MEDV)
target = "MEDV"
correlations = corr_matrix[target].sort_values(ascending=False)
print("\nCorrelation of features with Housing Price (MEDV):\n", correlations)

strong_corr = correlations[abs(correlations) > 0.5]
print("\nStrong correlations with MEDV:\n", strong_corr)

# Segment C: Perform ANOVA across categorical zones (CHAS)
model = ols("MEDV ~ C(CHAS)", data=df).fit()
anova_table = sm.stats.anova_lm(model, typ=2)
print("\nANOVA Results:\n", anova_table)
