"""
Program 9: Categorical Encoding Methods (Ordinal, One-Hot, and Dummy Variable Encoding)
Course: Data Science Lab (25AIL33)
"""

from numpy import asarray
from pandas import read_csv
from sklearn.preprocessing import LabelEncoder, OneHotEncoder, OrdinalEncoder

# Segment A: Ordinal Encoding on breast-cancer.csv
url = "https://raw.githubusercontent.com/jbrownlee/Datasets/master/breast-cancer.csv"
dataset = read_csv(url, header=None)
data = dataset.values
X = data[:, :-1].astype(str)
y = data[:, -1].astype(str)

ordinal_encoder = OrdinalEncoder()
X_ord = ordinal_encoder.fit_transform(X)

label_encoder = LabelEncoder()
y_enc = label_encoder.fit_transform(y)

print("=== ORDINAL ENCODING ===")
print("Input", X_ord.shape)
print(X_ord[:5, :])
print("Output", y_enc.shape)
print(y_enc[:5])

# Segment B: One-Hot Encoding on breast-cancer.csv
onehot_encoder = OneHotEncoder(sparse_output=False)
X_ohe = onehot_encoder.fit_transform(X)

print("\n=== ONE HOT ENCODING ===")
print("Input", X_ohe.shape)
print(X_ohe[:5, :])
print("Output", y_enc.shape)
print(y_enc[:5])

# Segment C: Dummy Variable Encoding
colors = asarray([["red"], ["green"], ["blue"]])
print("\n=== DUMMY VARIABLE ENCODING ===")
print("Original Data:")
print(colors)

dummy_encoder = OneHotEncoder(drop="first", sparse_output=False)
dummy_encoded = dummy_encoder.fit_transform(colors)
print("Dummy Encoded Data:")
print(dummy_encoded)
