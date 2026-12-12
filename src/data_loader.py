from pathlib import Path
import pandas as pd


COLUMNS = (
    ["engine_id", "cycle", "setting_1", "setting_2", "setting_3"]
    + [f"s{i}" for i in range(1, 22)]
)

# Physical meaning of the key sensors in C-MAPSS (from the NASA documentation)
SENSOR_INFO = {
    "s2": "T24 - LPC outlet temp (R)",
    "s3": "T30 - HPC outlet temp (R)",
    "s4": "T50 - LPT exhaust temp (R)",
    "s6": "P15 - Bypass-duct pressure (psia)",
    "s7": "P30 - HPC outlet pressure (psia)",
    "s8": "Nf - Physical fan speed (rpm)",
    "s9": "Nc - Physical core speed (rpm)",
    "s11": "Ps30 - HPC static pressure (psia)",
    "s12": "phi - Fuel flow to Ps30 ratio (pps/psi)",
    "s13": "NRf - Corrected fan speed (rpm)",
    "s14": "NRc - Corrected core speed (rpm)",
    "s15": "BPR - Bypass ratio",
    "s17": "htBleed - Bleed enthalpy",
    "s20": "W31 - HPT coolant bleed (lbm/s)",
    "s21": "W32 - LPT coolant bleed (lbm/s)",
}


def load_cmapss_file(filepath):
    # Files are space-separated with trailing spaces on each line
    df = pd.read_csv(filepath, sep=r"\s+", header=None)
    df = df.dropna(axis=1, how="all")
    df.columns = COLUMNS
    return df


def add_train_rul(df):
    df = df.copy()
    max_cycles = df.groupby("engine_id")["cycle"].transform("max")
    df["rul"] = max_cycles - df["cycle"]
    return df


def add_test_rul(test_df, rul_path):
    test_df = test_df.copy()
    rul_end = pd.read_csv(rul_path, sep=r"\s+", header=None, names=["rul_at_end"])
    rul_end["engine_id"] = range(1, len(rul_end) + 1)

    max_cycles = test_df.groupby("engine_id")["cycle"].transform("max")
    test_df = test_df.merge(rul_end, on="engine_id", how="left")
    test_df["rul"] = (max_cycles - test_df["cycle"]) + test_df["rul_at_end"]
    test_df = test_df.drop(columns=["rul_at_end"])
    return test_df


def load_fd001(data_dir="data"):
    data_path = Path(data_dir)
    train_df = load_cmapss_file(data_path / "train_FD001.txt")
    test_df = load_cmapss_file(data_path / "test_FD001.txt")

    train_df = add_train_rul(train_df)
    test_df = add_test_rul(test_df, data_path / "RUL_FD001.txt")
    return train_df, test_df


def get_sensor_cols(df):
    return [c for c in df.columns if c.startswith("s") and c[1:].isdigit()]


def get_constant_sensors(df, threshold=1e-6):
    # Drop sensors that never change (almost zero std across all cycles)
    sensor_cols = get_sensor_cols(df)
    stds = df[sensor_cols].std()
    return stds[stds < threshold].index.tolist()


def handle_missing_and_outliers(df, sensor_cols, z_thresh=4.0):
    # Forward/backfill per engine if any NaNs appear, and clip extreme single-cycle spikes
    df = df.copy()
    df[sensor_cols] = df.groupby("engine_id")[sensor_cols].ffill().bfill()

    for col in sensor_cols:
        mean = df[col].mean()
        std = df[col].std()
        if std > 0:
            lower = mean - z_thresh * std
            upper = mean + z_thresh * std
            df[col] = df[col].clip(lower=lower, upper=upper)
    return df
