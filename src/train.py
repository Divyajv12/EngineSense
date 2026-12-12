from pathlib import Path
import os
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.utils.class_weight import compute_class_weight
from xgboost import XGBClassifier
import tensorflow as tf
from tensorflow import keras

from src.data_loader import load_fd001
from src.features import build_features, split_by_engine, make_sequences, ACTIVE_SENSORS
from src.evaluate import eval_classifier, eval_regressor, build_comparison_table


SEQ_LEN = 30


def _build_lstm(n_features, seq_len=SEQ_LEN):
    model = keras.Sequential([
        keras.Input(shape=(seq_len, n_features)),
        keras.layers.LSTM(32),
        keras.layers.Dropout(0.2),
        keras.layers.Dense(16, activation="relu"),
        keras.layers.Dense(1, activation="sigmoid"),
    ])
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=1e-3),
        loss="binary_crossentropy",
    )
    return model


def train_all_models(data_dir="data", reports_dir="reports"):
    np.random.seed(42)
    tf.random.set_seed(42)

    train_raw, test_raw = load_fd001(data_dir)

    # Build features for train and official test sets
    feat_df, feature_cols = build_features(train_raw, sensors=ACTIVE_SENSORS, horizon=30)
    test_feat_df, _ = build_features(test_raw, sensors=ACTIVE_SENSORS, horizon=30)

    # Split training engines (80 train / 20 val) by engine_id so no cycles leak
    train_df, val_df = split_by_engine(feat_df, test_size=0.2, random_state=42)
    val_eval = val_df[val_df["cycle"] >= SEQ_LEN].sort_values(["engine_id", "cycle"]).copy()

    X_train = train_df[feature_cols]
    y_train = train_df["failure_soon"]
    X_val = val_eval[feature_cols]
    y_val = val_eval["failure_soon"]

    results = []

    # 1. Logistic Regression (baseline)
    logreg = Pipeline([
        ("scaler", StandardScaler()),
        ("clf", LogisticRegression(max_iter=1000, class_weight="balanced", random_state=42)),
    ])
    logreg.fit(X_train, y_train)
    results.append(eval_classifier("Logistic Regression", y_val, logreg.predict(X_val)))

    # 2. Random Forest Classifier
    rf = RandomForestClassifier(
        n_estimators=150,
        max_depth=10,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1,
    )
    rf.fit(X_train, y_train)
    results.append(eval_classifier("Random Forest", y_val, rf.predict(X_val)))

    # 3. XGBoost Classifier
    n_neg = int((y_train == 0).sum())
    n_pos = int((y_train == 1).sum())
    xgb = XGBClassifier(
        n_estimators=200,
        max_depth=4,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        scale_pos_weight=n_neg / max(n_pos, 1),
        eval_metric="logloss",
        random_state=42,
        n_jobs=-1,
    )
    xgb.fit(X_train, y_train)
    results.append(eval_classifier("XGBoost", y_val, xgb.predict(X_val)))

    # 4. Small LSTM for time-series sequence classification
    seq_scaler = StandardScaler()
    seq_scaler.fit(train_df[feature_cols])

    # Split 80 train engines into 65 fit / 15 early-stopping engines
    tr_sub, es_sub = split_by_engine(train_df, test_size=0.2, random_state=7)
    for part in (tr_sub, es_sub):
        part[feature_cols] = seq_scaler.transform(part[feature_cols])

    val_scaled = val_df.copy()
    val_scaled[feature_cols] = seq_scaler.transform(val_scaled[feature_cols])

    X_seq_tr, y_seq_tr, _ = make_sequences(tr_sub, feature_cols, seq_len=SEQ_LEN)
    X_seq_es, y_seq_es, _ = make_sequences(es_sub, feature_cols, seq_len=SEQ_LEN)
    X_seq_val, _, meta_val = make_sequences(val_scaled, feature_cols, seq_len=SEQ_LEN)

    assert np.array_equal(val_eval["engine_id"].to_numpy(), meta_val["engine_id"].to_numpy())
    assert np.array_equal(val_eval["cycle"].to_numpy(), meta_val["cycle"].to_numpy())

    weights = compute_class_weight("balanced", classes=np.array([0.0, 1.0]), y=y_seq_tr)
    class_weight = {0: float(weights[0]), 1: float(weights[1])}

    lstm = _build_lstm(len(feature_cols), seq_len=SEQ_LEN)
    early_stop = keras.callbacks.EarlyStopping(
        monitor="val_loss", patience=3, restore_best_weights=True
    )
    lstm.fit(
        X_seq_tr, y_seq_tr,
        validation_data=(X_seq_es, y_seq_es),
        epochs=15,
        batch_size=64,
        class_weight=class_weight,
        callbacks=[early_stop],
        verbose=0,
    )
    lstm_probs = lstm.predict(X_seq_val, verbose=0).ravel()
    lstm_preds = (lstm_probs >= 0.5).astype(int)
    results.append(eval_classifier("LSTM (Keras)", y_val, lstm_preds))

    # 5. Random Forest RUL Regressor (predicts remaining cycles)
    rf_rul = RandomForestRegressor(
        n_estimators=150,
        max_depth=12,
        random_state=42,
        n_jobs=-1,
    )
    rf_rul.fit(X_train, train_df["rul_capped"])
    rul_metrics = eval_regressor("Random Forest RUL", val_eval["rul_capped"], rf_rul.predict(X_val))

    # Official test_FD001 check (last cycle of all 100 test engines)
    test_last = test_feat_df.groupby("engine_id").tail(1).sort_values("engine_id")
    test_scaled = test_feat_df.copy()
    test_scaled[feature_cols] = seq_scaler.transform(test_scaled[feature_cols])
    X_seq_test, _, meta_test = make_sequences(test_scaled, feature_cols, seq_len=SEQ_LEN)
    # Grab only the final window for each test engine
    last_mask = meta_test.groupby("engine_id")["cycle"].transform("max") == meta_test["cycle"]
    X_seq_test_last = X_seq_test[last_mask.to_numpy()]

    y_test = test_last["failure_soon"]
    test_results = [
        eval_classifier("Logistic Regression", y_test, logreg.predict(test_last[feature_cols])),
        eval_classifier("Random Forest", y_test, rf.predict(test_last[feature_cols])),
        eval_classifier("XGBoost", y_test, xgb.predict(test_last[feature_cols])),
        eval_classifier("LSTM (Keras)", y_test, (lstm.predict(X_seq_test_last, verbose=0).ravel() >= 0.5).astype(int)),
    ]

    # Save models and comparison tables
    out_dir = Path(reports_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(logreg, out_dir / "logreg_model.joblib")
    joblib.dump(rf, out_dir / "rf_model.joblib")
    joblib.dump(xgb, out_dir / "xgb_model.joblib")
    joblib.dump(rf_rul, out_dir / "rf_rul_model.joblib")
    joblib.dump(seq_scaler, out_dir / "seq_scaler.joblib")
    joblib.dump(feature_cols, out_dir / "feature_cols.joblib")
    lstm.save(out_dir / "lstm_model.keras")

    val_table = build_comparison_table(results)
    test_table = build_comparison_table(test_results)
    val_table.to_csv(out_dir / "03_model_comparison.csv", index=False)
    test_table.to_csv(out_dir / "03_test_comparison.csv", index=False)

    return val_table, test_table, rul_metrics


if __name__ == "__main__":
    val_table, test_table, rul_metrics = train_all_models()
    print("\n=== Validation Results (20 unseen engines, cycles >= 30) ===")
    print(val_table.to_string(index=False))
    print("\n=== Official test_FD001 Results (last cycle of 100 test engines) ===")
    print(test_table.to_string(index=False))
    print("\n=== RUL Estimation (Validation) ===")
    print(rul_metrics)
