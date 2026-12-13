import pandas as pd
import numpy as np

df = pd.read_csv("data/dataset.csv")
np.random.seed(123)
noise = np.random.normal(0, 0.05, size=(len(df), 10))
df[[f"f{i}" for i in range(10)]] += noise
df.to_csv("data/dataset.csv", index=False)
print("dataset v2 saved, shape =", df.shape)