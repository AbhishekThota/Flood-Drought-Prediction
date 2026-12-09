"""Turn rainfall numbers into flood / drought categories.

Two standard measures are used:

1. IMD departure from the long-period average (LPA) for that month:
      large excess  >= +60%     excess  +20% .. +59%
      normal        -19% .. +19%
      deficient     -20% .. -59%     large deficient  <= -60%
   Large excess in the monsoon months (Jun-Sep) is flagged as FLOOD RISK.

2. SPI-3 (Standardised Precipitation Index over 3 months): the 3-month rainfall
   total is fitted to a gamma distribution per calendar month and converted to a
   standard-normal score. SPI <= -1.0 is drought (WMO: -1 moderate, -1.5 severe,
   -2 extreme).
"""
import numpy as np
import pandas as pd
from scipy import stats

MONSOON = {6, 7, 8, 9}


def departure_pct(rain, lpa):
    lpa = np.asarray(lpa, dtype=float)
    return np.where(lpa > 0, (np.asarray(rain) - lpa) / lpa * 100, 0.0)


def imd_category(dep):
    if dep >= 60:
        return "large excess"
    if dep >= 20:
        return "excess"
    if dep > -20:
        return "normal"
    if dep > -60:
        return "deficient"
    return "large deficient"


def flood_flag(dep, month, lpa, min_lpa_mm=50):
    """Flood risk = large excess during the monsoon in a month that normally gets real rain."""
    return bool(dep >= 60 and month in MONSOON and lpa >= min_lpa_mm)


def fit_spi(df, scale=3, fit_end=None):
    """Fit gamma parameters per (sub-division, calendar month) for SPI-`scale`.

    df needs columns subdivision, date, month, rain_mm (sorted by date in each group).
    Returns a dict {(sub, month): (p_zero, shape, loc, scale)}.
    """
    params = {}
    df = df.sort_values(["subdivision", "date"]).copy()
    df["acc"] = df.groupby("subdivision")["rain_mm"].transform(lambda s: s.rolling(scale).sum())
    fit_df = df if fit_end is None else df[df.date <= pd.Timestamp(fit_end)]
    for (sub, m), g in fit_df.dropna(subset=["acc"]).groupby(["subdivision", "month"]):
        vals = g.acc.to_numpy()
        p_zero = np.mean(vals <= 0)
        pos = vals[vals > 0]
        if len(pos) < 10:
            continue
        a, loc, sc = stats.gamma.fit(pos, floc=0)
        params[(sub, m)] = (p_zero, a, loc, sc)
    return params


def spi_value(acc_mm, p):
    p_zero, a, loc, sc = p
    cdf = p_zero + (1 - p_zero) * stats.gamma.cdf(acc_mm, a, loc=loc, scale=sc)
    cdf = np.clip(cdf, 1e-6, 1 - 1e-6)
    return float(stats.norm.ppf(cdf))


def spi_category(spi):
    if spi <= -2:
        return "extreme drought"
    if spi <= -1.5:
        return "severe drought"
    if spi <= -1:
        return "moderate drought"
    if spi >= 2:
        return "extremely wet"
    if spi >= 1.5:
        return "very wet"
    if spi >= 1:
        return "moderately wet"
    return "near normal"


def drought_flag(spi):
    return spi <= -1.0
