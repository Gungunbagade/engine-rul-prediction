"""Shared loading and feature code, used by the notebook and predict.py."""
import pandas as pd

SETTINGS = ["setting_1", "setting_2", "setting_3"]
SENSORS = [f"sensor_{i}" for i in range(1, 22)]
COLUMNS = ["engine", "cycle"] + SETTINGS + SENSORS
WINDOW = 20


def load(path):
    return pd.read_csv(path, sep=r"\s+", header=None, names=COLUMNS)


def build_features(df, sensors, window=WINDOW):
    """Rolling mean, std and change per engine. Uses only current and past cycles."""
    g = df.groupby("engine")[sensors]
    roll = g.rolling(window, min_periods=1)
    mean = roll.mean().reset_index(level=0, drop=True).sort_index()
    std = roll.std().reset_index(level=0, drop=True).sort_index().fillna(0)
    change = (mean - mean.groupby(df["engine"]).transform("first"))
    return pd.concat([df[["cycle"] + sensors], mean.add_suffix("_mean"),
                      std.add_suffix("_std"), change.add_suffix("_change")], axis=1)
