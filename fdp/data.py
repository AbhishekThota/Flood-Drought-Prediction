"""Load IMD sub-division rainfall and turn it into model-ready sequences."""
import numpy as np
import pandas as pd

MONTHS = ["JAN", "FEB", "MAR", "APR", "MAY", "JUN", "JUL", "AUG", "SEP", "OCT", "NOV", "DEC"]


def load_monthly(path):
    """Wide IMD table (one row per sub-division-year) -> long table, one row per month."""
    wide = pd.read_csv(path)
    long = wide.melt(id_vars=["SUBDIVISION", "YEAR"], value_vars=MONTHS,
                     var_name="MONTH_NAME", value_name="rain_mm")
    long["month"] = long["MONTH_NAME"].map({m: i + 1 for i, m in enumerate(MONTHS)})
    long["date"] = pd.to_datetime(dict(year=long.YEAR, month=long.month, day=1))
    long = long.rename(columns={"SUBDIVISION": "subdivision"})
    long = long[["subdivision", "date", "month", "rain_mm"]].sort_values(["subdivision", "date"])

    # IMD data has a few gaps in some versions: fill with that sub-division's monthly mean.
    clim = long.groupby(["subdivision", "month"])["rain_mm"].transform("mean")
    long["rain_mm"] = long["rain_mm"].fillna(clim).clip(lower=0)
    return long.reset_index(drop=True)


def add_features(df, clim):
    """Features per month: log rainfall scaled by the sub-division's own history, season."""
    df = df.copy()
    key = list(zip(df.subdivision, df.month))
    df["clim_mean"] = [clim["mean"][k] for k in key]
    df["clim_std"] = [clim["std"][k] for k in key]
    # Rainfall is very skewed (0 in winter, 1000+ mm in monsoon), so model log1p
    # and standardise per sub-division and calendar month.
    df["log_rain"] = np.log1p(df.rain_mm)
    df["z"] = (df.log_rain - [clim["log_mean"][k] for k in key]) / [clim["log_std"][k] for k in key]
    df["month_sin"] = np.sin(2 * np.pi * df.month / 12)
    df["month_cos"] = np.cos(2 * np.pi * df.month / 12)
    return df


def climatology(df):
    """Long-period mean/std per (sub-division, calendar month), from the training years only."""
    g = df.assign(log_rain=np.log1p(df.rain_mm)).groupby(["subdivision", "month"])
    out = {
        "mean": g.rain_mm.mean().to_dict(),
        "std": g.rain_mm.std().to_dict(),
        "log_mean": g.log_rain.mean().to_dict(),
        "log_std": g.log_rain.std().clip(lower=1e-3).to_dict(),
    }
    return out


FEATURES = ["z", "month_sin", "month_cos"]


def make_sequences(df, window=24, target_start=None, target_end=None):
    """Sliding windows of `window` past months -> next month's z-score.

    Returns X (n, window, features), y (n,), and a meta table for each target month.
    """
    X, y, meta = [], [], []
    for sub, g in df.groupby("subdivision"):
        g = g.sort_values("date")
        feats = g[FEATURES].to_numpy(dtype="float32")
        z = g["z"].to_numpy(dtype="float32")
        dates = g["date"].to_numpy()
        for i in range(window, len(g)):
            d = pd.Timestamp(dates[i])
            if target_start and d < pd.Timestamp(target_start):
                continue
            if target_end and d > pd.Timestamp(target_end):
                continue
            X.append(feats[i - window:i])
            y.append(z[i])
            meta.append((sub, d, g.month.iloc[i], g.rain_mm.iloc[i]))
    meta = pd.DataFrame(meta, columns=["subdivision", "date", "month", "rain_mm"])
    return np.stack(X), np.array(y, dtype="float32"), meta


def z_to_mm(z, meta, clim):
    """Turn predicted z-scores back into millimetres."""
    key = list(zip(meta.subdivision, meta.month))
    mu = np.array([clim["log_mean"][k] for k in key])
    sd = np.array([clim["log_std"][k] for k in key])
    return np.expm1(z * sd + mu).clip(min=0)
