import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit

from src.data_loader import get_sensor_cols, get_constant_sensors


DEFAULT_HORIZON = 30
# C-MAPSS FD001 active sensors after dropping the 6 constant ones
ACTIVE_SENSORS = [
    "s2", "s3", "s4", "s6", "s7", "s8", "s9",
    "s11", "s12", "s13", "s14", "s15", "s17", "s20", "s21",
]


def _early_baseline(series):
    # Expanding mean over the first 20 cycles, then keep it fixed as the engine baseline
    n_early = min(20, len(series))
    early_vals = series.iloc[:n_early].expanding().mean()
    out = pd.Series(early_vals.iloc[-1], index=series.index, dtype=float)
    out.iloc[:n_early] = early_vals.values
    return out


def build_features(df, sensors=None, horizon=DEFAULT_HORIZON):
    df = df.sort_values(["engine_id", "cycle"]).copy()

    if sensors is None:
        const_cols = set(get_constant_sensors(df))
        sensors = [c for c in get_sensor_cols(df) if c not in const_cols]

    feat_frames = []
    for col in sensors:
        grp = df.groupby("engine_id")[col]
        rmean5 = grp.transform(lambda x: x.rolling(5, min_periods=1).mean())
        rstd10 = grp.transform(lambda x: x.rolling(10, min_periods=1).std()).fillna(0.0)
        baseline = grp.transform(_early_baseline)
        shift = rmean5 - baseline

        feat_frames.append(pd.DataFrame({
            f"{col}_rmean5": rmean5,
            f"{col}_rstd10": rstd10,
            f"{col}_shift": shift,
        }, index=df.index))

    out = pd.concat([df[["engine_id", "cycle"] + sensors]] + feat_frames, axis=1)

    if "rul" in df.columns:
        out["rul"] = df["rul"]
        # Cap RUL at 125 cycles for regression since early-life wear is flat
        out["rul_capped"] = df["rul"].clip(upper=125)
        out["failure_soon"] = (df["rul"] <= horizon).astype(int)

    feature_cols = sensors + [
        f"{col}_{suffix}"
        for col in sensors
        for suffix in ("rmean5", "rstd10", "shift")
    ]
    return out, feature_cols


def split_by_engine(df, test_size=0.2, random_state=42):
    # Split whole engines into train/val so cycles from one engine never leak across sets
    splitter = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=random_state)
    train_idx, val_idx = next(splitter.split(df, groups=df["engine_id"]))
    return df.iloc[train_idx].copy(), df.iloc[val_idx].copy()


def make_sequences(df, feature_cols, seq_len=30, target_col="failure_soon"):
    # Build (samples, seq_len, features) windows per engine for the LSTM
    X_list, y_list, meta_list = [], [], []
    for eng_id, grp in df.groupby("engine_id"):
        grp = grp.sort_values("cycle")
        vals = grp[feature_cols].to_numpy(dtype=np.float32)
        targets = grp[target_col].to_numpy(dtype=np.float32)
        cycles = grp["cycle"].to_numpy()

        if len(grp) < seq_len:
            continue

        for i in range(seq_len - 1, len(grp)):
            X_list.append(vals[i - seq_len + 1 : i + 1])
            y_list.append(targets[i])
            meta_list.append((int(eng_id), int(cycles[i])))

    X = np.array(X_list, dtype=np.float32)
    y = np.array(y_list, dtype=np.float32)
    meta = pd.DataFrame(meta_list, columns=["engine_id", "cycle"])
    return X, y, meta
