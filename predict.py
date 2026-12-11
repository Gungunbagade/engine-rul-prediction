"""Usage: python predict.py data/test_FD001.txt"""
import sys
import joblib
import numpy as np
from features import load, build_features

bundle = joblib.load("rul_model.joblib")
df = load(sys.argv[1])
last = df.groupby("engine").tail(1)
X = build_features(df, bundle["sensors"]).loc[last.index]
rul = np.clip(bundle["model"].predict(X), 0, 125)
for engine, r in zip(last.engine, rul):
    print(f"Engine {engine:3d}: {r:5.0f} cycles left{'  <-- SERVICE SOON' if r <= 30 else ''}")
