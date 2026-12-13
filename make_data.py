import numpy as np
import pandas as pd
from sklearn.datasets import make_classification

X, y = make_classification(
    n_samples=2000, n_features=10, n_informative=6,
    n_redundant=2, random_state=42
)
df = pd.DataFrame(X, columns=[f"f{i}" for i in range(10)])
df["target"] = y
df.to_csv("data/dataset.csv", index=False)
print("saved data/dataset.csv, shape =", df.shape)
