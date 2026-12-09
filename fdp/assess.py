"""Combine a rainfall forecast with the indices to give a flood / drought outlook."""
import numpy as np
import pandas as pd

from .indices import (departure_pct, drought_flag, flood_flag, imd_category, spi_category,
                      spi_value)


def outlook(sub, month, pred_mm, prev_two_mm, clim, spi_params):
    """prev_two_mm: actual rainfall of the two months before the target (for SPI-3)."""
    lpa = clim["mean"][(sub, month)]
    dep = float(departure_pct(pred_mm, lpa))
    result = {
        "predicted_mm": round(float(pred_mm), 1),
        "long_period_average_mm": round(float(lpa), 1),
        "departure_pct": round(dep, 1),
        "imd_category": imd_category(dep),
        "flood_risk": flood_flag(dep, month, lpa),
    }
    p = spi_params.get((sub, month))
    if p is not None:
        spi = spi_value(pred_mm + sum(prev_two_mm), p)
        result.update(spi3=round(spi, 2), spi_category=spi_category(spi), drought=drought_flag(spi))
    return result


def event_scores(actual_flags, predicted_flags):
    a, p = np.asarray(actual_flags, bool), np.asarray(predicted_flags, bool)
    tp, fp, fn = int((a & p).sum()), int((~a & p).sum()), int((a & ~p).sum())
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {"events": int(a.sum()), "predicted": int(p.sum()), "tp": tp,
            "precision": round(precision, 3), "recall": round(recall, 3), "f1": round(f1, 3)}


def previous_two(df, sub, date):
    g = df[(df.subdivision == sub) & (df.date < pd.Timestamp(date))].sort_values("date")
    return g.rain_mm.tail(2).tolist()
