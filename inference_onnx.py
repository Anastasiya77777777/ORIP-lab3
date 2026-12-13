import numpy as np
import onnxruntime as rt
import pandas as pd

sess = rt.InferenceSession("model.onnx", providers=["CPUExecutionProvider"])
input_name = sess.get_inputs()[0].name

df = pd.read_csv("data/dataset.csv")
X_sample = df.drop(columns=["target"]).head(5).astype(np.float32).values

onnx_preds = sess.run(None, {input_name: X_sample})[0]
print("ONNX Runtime predictions:", onnx_preds)