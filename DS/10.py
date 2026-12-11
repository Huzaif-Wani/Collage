"""
Program 10: Discretization Transforms (Uniform and K-Means Discretization)
Course: Data Science Lab (25AIL33)
"""

from matplotlib import pyplot
from pandas import DataFrame, read_csv
from sklearn.preprocessing import KBinsDiscretizer

# Load sonar dataset and extract the 60 numeric input columns
url = "https://raw.githubusercontent.com/jbrownlee/Datasets/master/sonar.csv"
dataset = read_csv(url, header=None)
raw_data = dataset.values[:, :-1]

# Segment 1: Uniform Discretization Transform (10 equal-width bins)
uniform_trans = KBinsDiscretizer(n_bins=10, encode="ordinal", strategy="uniform")
uniform_data = uniform_trans.fit_transform(raw_data)
uniform_df = DataFrame(uniform_data)
uniform_df.hist()
pyplot.suptitle("Uniform Discretization (10 Bins)")
pyplot.show()

# Segment 2: K-Means Discretization Transform (3 cluster-based bins)
kmeans_trans = KBinsDiscretizer(n_bins=3, encode="ordinal", strategy="kmeans")
kmeans_data = kmeans_trans.fit_transform(raw_data)
kmeans_df = DataFrame(kmeans_data)
kmeans_df.hist()
pyplot.suptitle("K-Means Discretization (3 Bins)")
pyplot.show()
