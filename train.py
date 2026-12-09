"""Train the LSTM+GRU model and evaluate it on held-out years.

Split by time so the model never sees the future:
    train targets  1917-1995
    validation     1996-2005   (early stopping)
    test           2006-2015   (reported numbers)
Climatology and SPI parameters are also fitted on training years only.
"""
import argparse
import json
import os
import pickle

import numpy as np
import pandas as pd

from fdp.assess import event_scores
from fdp.data import FEATURES, add_features, climatology, load_monthly, make_sequences, z_to_mm
from fdp.indices import departure_pct, drought_flag, fit_spi, flood_flag, spi_value
from fdp.model import build_model

TRAIN_END, VAL_END = "1995-12-01", "2005-12-01"


def flood_labels(meta, clim):
    lpa = np.array([clim["mean"][k] for k in zip(meta.subdivision, meta.month)])
    dep = departure_pct(meta.rain_mm.to_numpy(), lpa)
    return np.array([flood_flag(d, m, l) for d, m, l in zip(dep, meta.month, lpa)], dtype="float32")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/imd_subdivision_monthly_rainfall.csv")
    ap.add_argument("--window", type=int, default=24)
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--out", default="models")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    import tensorflow as tf
    tf.keras.utils.set_random_seed(args.seed)

    df = load_monthly(args.data)
    clim = climatology(df[df.date <= TRAIN_END])
    df = add_features(df, clim)
    spi_params = fit_spi(df, fit_end=TRAIN_END)

    X_tr, y_tr, m_tr = make_sequences(df, args.window, target_end=TRAIN_END)
    X_va, y_va, m_va = make_sequences(df, args.window, "1996-01-01", VAL_END)
    X_te, y_te, meta = make_sequences(df, args.window, "2006-01-01")
    f_tr, f_va = flood_labels(m_tr, clim), flood_labels(m_va, clim)
    print(f"train {len(X_tr)}  val {len(X_va)}  test {len(X_te)} sequences; "
          f"flood months in train: {int(f_tr.sum())}")

    pos_weight = (len(f_tr) - f_tr.sum()) / max(f_tr.sum(), 1)
    model = build_model(args.window, len(FEATURES))
    model.fit(X_tr, [y_tr, f_tr],
              sample_weight=[np.ones(len(y_tr)), np.where(f_tr == 1, pos_weight, 1.0)],
              validation_data=(X_va, [y_va, f_va]),
              epochs=args.epochs, batch_size=256,
              callbacks=[tf.keras.callbacks.EarlyStopping(patience=6, restore_best_weights=True),
                         tf.keras.callbacks.ReduceLROnPlateau(patience=3, factor=0.5)],
              verbose=2)

    # Pick the flood-probability threshold that gives the best F1 on validation years.
    _, p_va = model.predict(X_va, verbose=0)
    threshold = max(np.arange(0.05, 0.96, 0.01),
                    key=lambda t: event_scores(f_va, p_va.ravel() >= t)["f1"])
    print(f"flood threshold (from validation): {threshold:.2f}")

    # ---- evaluation on 2006-2015 ----
    z_pred, p_te = model.predict(X_te, verbose=0)
    pred_mm = z_to_mm(z_pred.ravel(), meta, clim)
    actual = meta.rain_mm.to_numpy()
    lpa = np.array([clim["mean"][k] for k in zip(meta.subdivision, meta.month)])

    # Baselines: always predict the long-period average; or repeat last year's same month.
    persist = []
    for sub, d in zip(meta.subdivision, meta.date):
        prev = df[(df.subdivision == sub) & (df.date == d - pd.DateOffset(years=1))].rain_mm
        persist.append(prev.iloc[0])
    persist = np.array(persist)

    def mae(p):
        return round(float(np.mean(np.abs(p - actual))), 2)

    def rmse(p):
        return round(float(np.sqrt(np.mean((p - actual) ** 2))), 2)

    regression = {name: {"mae_mm": mae(p), "rmse_mm": rmse(p)}
                  for name, p in [("lstm_gru", pred_mm), ("climatology", lpa),
                                  ("same_month_last_year", persist)]}
    monsoon = meta.month.isin([6, 7, 8, 9]).to_numpy()
    regression["lstm_gru"]["monsoon_mae_mm"] = round(float(np.mean(np.abs(pred_mm - actual)[monsoon])), 2)
    regression["climatology"]["monsoon_mae_mm"] = round(float(np.mean(np.abs(lpa - actual)[monsoon])), 2)

    # Flood events: actual vs predicted large-excess monsoon months.
    dep_a, dep_p = departure_pct(actual, lpa), departure_pct(pred_mm, lpa)
    flood_a = [flood_flag(d, m, l) for d, m, l in zip(dep_a, meta.month, lpa)]
    flood_p = (p_te.ravel() >= threshold) & meta.month.isin([6, 7, 8, 9]).to_numpy()

    # Drought events: SPI-3 with the real last two months plus actual vs predicted target month.
    drought_a, drought_p, drought_clim = [], [], []
    rows = []
    for i, (sub, d, m) in enumerate(zip(meta.subdivision, meta.date, meta.month)):
        g = df[(df.subdivision == sub) & (df.date < d)].tail(2).rain_mm.sum()
        p = spi_params.get((sub, m))
        if p is None:
            continue
        sa, sp = spi_value(actual[i] + g, p), spi_value(pred_mm[i] + g, p)
        drought_a.append(drought_flag(sa))
        drought_p.append(drought_flag(sp))
        drought_clim.append(drought_flag(spi_value(lpa[i] + g, p)))
        rows.append((sub, d.date().isoformat(), m, actual[i], round(pred_mm[i], 1), round(lpa[i], 1),
                     round(sa, 2), round(sp, 2), flood_a[i], bool(flood_p[i]), round(float(p_te[i, 0]), 3)))

    metrics = {
        "test_period": "2006-2015",
        "sequences": {"train": len(X_tr), "val": len(X_va), "test": len(X_te)},
        "rainfall_forecast": regression,
        "flood_risk_detection": {**event_scores(flood_a, flood_p), "threshold": round(float(threshold), 2),
                                 "baseline_point_forecast": event_scores(
                                     flood_a, [flood_flag(d, m, l) for d, m, l in zip(dep_p, meta.month, lpa)])},
        "drought_detection_spi3": {**event_scores(drought_a, drought_p),
                                   "baseline_climatology_target_month": event_scores(drought_a, drought_clim)},
    }
    print(json.dumps(metrics, indent=2))

    os.makedirs(args.out, exist_ok=True)
    os.makedirs("reports", exist_ok=True)
    model.save(os.path.join(args.out, "lstm_gru.keras"))
    with open(os.path.join(args.out, "climatology.pkl"), "wb") as f:
        pickle.dump({"clim": clim, "spi": spi_params, "window": args.window,
                     "flood_threshold": float(threshold)}, f)
    with open("reports/metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)
    pd.DataFrame(rows, columns=["subdivision", "date", "month", "actual_mm", "predicted_mm", "lpa_mm",
                                "spi3_actual", "spi3_predicted", "flood_actual", "flood_predicted",
                                "flood_prob"]
                 ).to_csv("reports/test_predictions.csv", index=False)
    plot(meta, actual, pred_mm, lpa)


def plot(meta, actual, pred, lpa, sub="TELANGANA"):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    m = (meta.subdivision == sub).to_numpy()
    if not m.any():
        return
    d = meta.date[m]
    plt.figure(figsize=(11, 4))
    plt.plot(d, actual[m], label="actual", lw=2)
    plt.plot(d, pred[m], label="LSTM+GRU forecast", lw=1.5)
    plt.plot(d, lpa[m], label="long-period average", lw=1, ls="--", color="grey")
    plt.title(f"{sub.title()}: monthly rainfall, test years 2006-2015")
    plt.ylabel("mm")
    plt.legend()
    plt.tight_layout()
    plt.savefig("reports/telangana_forecast.png", dpi=120)


if __name__ == "__main__":
    main()
