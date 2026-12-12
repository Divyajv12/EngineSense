from pathlib import Path
import joblib
import pandas as pd

from src.data_loader import load_cmapss_file, add_train_rul, SENSOR_INFO
from src.features import build_features, ACTIVE_SENSORS


# Key sensors mapped to temperature, exhaust, pressure, speed, and fuel ratio
MONITORED_SENSORS = ["s2", "s3", "s4", "s7", "s8", "s11", "s12", "s15"]


def compute_healthy_bounds(train_df, sensors=MONITORED_SENSORS, z_thresh=2.5):
    healthy = train_df[train_df["rul"] > 30]
    bounds = {}
    for col in sensors:
        mean = float(healthy[col].mean())
        std = float(healthy[col].std())
        bounds[col] = {
            "mean": mean,
            "low": mean - z_thresh * std,
            "high": mean + z_thresh * std,
        }
    return bounds


def find_abnormal_sensors(row, bounds):
    flagged = []
    for col, lim in bounds.items():
        val = float(row[col])
        if val > lim["high"]:
            flagged.append(f"{col} high ({val:.2f} > {lim['high']:.2f})")
        elif val < lim["low"]:
            flagged.append(f"{col} low ({val:.2f} < {lim['low']:.2f})")
    return flagged


def classify_status(failure_prob, pred_rul, abnormal_count):
    if failure_prob >= 0.70 or pred_rul <= 15:
        return "CRITICAL"
    if failure_prob >= 0.40 or pred_rul <= 30 or abnormal_count >= 2:
        return "WARNING"
    return "NORMAL"


def score_incoming_data(incoming_df, data_dir="data", reports_dir="reports"):
    reports_path = Path(reports_dir)
    xgb = joblib.load(reports_path / "xgb_model.joblib")
    rf_rul = joblib.load(reports_path / "rf_rul_model.joblib")
    feature_cols = joblib.load(reports_path / "feature_cols.joblib")

    # Compute healthy bounds from training baseline
    train_raw = add_train_rul(load_cmapss_file(Path(data_dir) / "train_FD001.txt"))
    bounds = compute_healthy_bounds(train_raw)

    feat_df, _ = build_features(incoming_df, sensors=ACTIVE_SENSORS, horizon=30)
    X = feat_df[feature_cols]

    feat_df["failure_prob"] = xgb.predict_proba(X)[:, 1]
    feat_df["pred_rul"] = rf_rul.predict(X).round(1)

    # Check the latest cycle for each engine
    latest = feat_df.sort_values(["engine_id", "cycle"]).groupby("engine_id").tail(1).copy()

    rows = []
    alerts = []
    for _, r in latest.iterrows():
        abn = find_abnormal_sensors(r, bounds)
        prob = float(r["failure_prob"])
        rul_est = float(r["pred_rul"])
        status = classify_status(prob, rul_est, len(abn))

        row_info = {
            "engine_id": int(r["engine_id"]),
            "latest_cycle": int(r["cycle"]),
            "status": status,
            "failure_prob": round(prob, 4),
            "pred_rul": round(rul_est, 1),
            "abnormal_count": len(abn),
            "abnormal_sensors": "; ".join(abn) if abn else "None",
        }
        rows.append(row_info)

        if status in ("CRITICAL", "WARNING"):
            alerts.append({
                "engine_id": int(r["engine_id"]),
                "cycle": int(r["cycle"]),
                "status": status,
                "failure_prob": round(prob, 4),
                "pred_rul": round(rul_est, 1),
                "message": (
                    f"[{status}] Engine {int(r['engine_id'])} at cycle {int(r['cycle'])}: "
                    f"fail_prob={prob:.2%}, est_RUL={rul_est:.1f} cycles, "
                    f"abnormal_sensors={len(abn)}"
                ),
            })

    summary_df = pd.DataFrame(rows).sort_values(
        ["failure_prob", "engine_id"], ascending=[False, True]
    ).reset_index(drop=True)
    alerts_df = pd.DataFrame(alerts)
    return summary_df, alerts_df


def run_alert_check(input_file="data/test_FD001.txt", data_dir="data", reports_dir="reports"):
    incoming_df = load_cmapss_file(input_file)
    summary_df, alerts_df = score_incoming_data(incoming_df, data_dir=data_dir, reports_dir=reports_dir)

    out_path = Path(reports_dir) / "alerts_log.csv"
    alerts_df.to_csv(out_path, index=False)

    print(f"Processed {len(summary_df)} engines from {input_file}")
    print("Status breakdown:", summary_df["status"].value_counts().to_dict())
    print(f"Alerts generated: {len(alerts_df)} (saved to {out_path})\n")
    for msg in alerts_df["message"].head(10):
        print(" ", msg)
    if len(alerts_df) > 10:
        print(f"  ... and {len(alerts_df) - 10} more alerts (see {out_path})")
    return summary_df, alerts_df


if __name__ == "__main__":
    run_alert_check()
