import os

import numpy as np
import pandas as pd
import pytest

from fdp.assess import event_scores
from fdp.data import add_features, climatology, load_monthly, make_sequences, z_to_mm
from fdp.indices import (departure_pct, fit_spi, flood_flag, imd_category, spi_category,
                         spi_value)

DATA = os.path.join(os.path.dirname(__file__), "..", "data", "imd_subdivision_monthly_rainfall.csv")


@pytest.fixture(scope="module")
def df():
    return load_monthly(DATA)


def test_load_shape(df):
    assert df.subdivision.nunique() == 30
    assert len(df) == 30 * 101 * 12
    assert df.rain_mm.min() >= 0 and not df.rain_mm.isna().any()


def test_sequences_and_roundtrip(df):
    sub = df[df.subdivision == "TELANGANA"]
    clim = climatology(sub)
    feat = add_features(sub, clim)
    X, y, meta = make_sequences(feat, window=24)
    assert X.shape == (len(sub) - 24, 24, 3)
    # z-score -> mm must give back the real rainfall
    np.testing.assert_allclose(z_to_mm(y, meta, clim), meta.rain_mm, rtol=1e-3, atol=0.05)


def test_sequences_respect_date_range(df):
    sub = df[df.subdivision == "KERALA"]
    feat = add_features(sub, climatology(sub))
    _, _, meta = make_sequences(feat, 24, "2006-01-01", "2006-12-01")
    assert len(meta) == 12 and meta.date.dt.year.eq(2006).all()


def test_imd_categories():
    assert imd_category(float(departure_pct(170, 100))) == "large excess"
    assert imd_category(float(departure_pct(125, 100))) == "excess"
    assert imd_category(float(departure_pct(100, 100))) == "normal"
    assert imd_category(float(departure_pct(70, 100))) == "deficient"
    assert imd_category(float(departure_pct(30, 100))) == "large deficient"


def test_flood_flag_only_in_monsoon_with_real_rain():
    assert flood_flag(80, 7, 200)
    assert not flood_flag(80, 1, 200)      # January
    assert not flood_flag(80, 7, 10)       # tiny LPA
    assert not flood_flag(30, 7, 200)


def test_spi_is_roughly_standard_normal(df):
    sub = df[df.subdivision == "TELANGANA"].copy()
    params = fit_spi(sub)
    sub["acc"] = sub.rain_mm.rolling(3).sum()
    jul = sub[(sub.month == 7)].dropna()
    spis = np.array([spi_value(a, params[("TELANGANA", 7)]) for a in jul.acc])
    assert abs(spis.mean()) < 0.2 and 0.8 < spis.std() < 1.2


def test_spi_categories():
    assert spi_category(-2.1) == "extreme drought"
    assert spi_category(-1.2) == "moderate drought"
    assert spi_category(0.0) == "near normal"
    assert spi_category(1.6) == "very wet"


def test_event_scores():
    s = event_scores([1, 1, 0, 0], [1, 0, 1, 0])
    assert s["tp"] == 1 and s["precision"] == 0.5 and s["recall"] == 0.5
