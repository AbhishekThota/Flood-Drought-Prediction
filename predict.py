"""Forecast one month for one sub-division and give the flood / drought outlook.

    python predict.py --subdivision TELANGANA --month 2015-08
"""
import argparse
import json
import pickle

import numpy as np
import pandas as pd

from fdp.assess import outlook, previous_two
from fdp.data import FEATURES, add_features, load_monthly, z_to_mm


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--subdivision", required=True)
    ap.add_argument("--month", required=True, help="target month, YYYY-MM")
    ap.add_argument("--data", default="data/imd_subdivision_monthly_rainfall.csv")
    ap.add_argument("--models", default="models")
    args = ap.parse_args()

    from tensorflow import keras
    model = keras.models.load_model(f"{args.models}/lstm_gru.keras")
    with open(f"{args.models}/climatology.pkl", "rb") as f:
        saved = pickle.load(f)
    clim, spi_params, window = saved["clim"], saved["spi"], saved["window"]
    threshold = saved.get("flood_threshold", 0.5)

    sub = args.subdivision.upper()
    target = pd.Timestamp(args.month + "-01")
    df = add_features(load_monthly(args.data), clim)
    hist = df[(df.subdivision == sub) & (df.date < target)].sort_values("date").tail(window)
    if len(hist) < window:
        raise SystemExit(f"need {window} months of history before {args.month} for {sub}")

    x = hist[FEATURES].to_numpy(dtype="float32")[None]
    meta = pd.DataFrame({"subdivision": [sub], "month": [target.month]})
    z, p_flood = model.predict(x, verbose=0)
    pred_mm = float(z_to_mm(z.ravel(), meta, clim)[0])

    result = {"subdivision": sub, "month": args.month,
              **outlook(sub, target.month, pred_mm, previous_two(df, sub, target), clim, spi_params)}
    p = float(p_flood[0, 0])
    result["flood_probability_score"] = round(p, 3)
    result["flood_risk"] = bool(p >= threshold and target.month in (6, 7, 8, 9))
    actual = df[(df.subdivision == sub) & (df.date == target)].rain_mm
    if len(actual):
        result["actual_mm"] = float(actual.iloc[0])
    print(json.dumps(result, indent=2, default=lambda o: bool(o) if isinstance(o, np.bool_) else o))


if __name__ == "__main__":
    main()
