# Flood and Drought Prediction (LSTM + GRU)

Forecasts next month's rainfall for each of India's meteorological sub-divisions with an LSTM + GRU network, then turns the forecast into a **flood-risk** and **drought** outlook using the IMD departure-from-normal categories and the Standardised Precipitation Index (SPI-3).

## Data

`data/imd_subdivision_monthly_rainfall.csv`: India Meteorological Department monthly rainfall (mm) for 30 meteorological sub-divisions, 1915 to 2015, about 36,000 sub-division-months.

## Pipeline

1. **Preprocessing** (`fdp/data.py`)
   - wide IMD table → one row per sub-division-month; any gaps filled with that month's long-period mean
   - rainfall is very skewed (near 0 in winter, 1000+ mm in the Kerala monsoon), so it's `log1p`-transformed and standardised per sub-division and calendar month
   - month-of-year added as sin/cos features
   - 24-month sliding windows → next month
2. **Model** (`fdp/model.py`): LSTM(64) → GRU(32) → Dense, with two outputs:
   - `z_next`: next month's rainfall (regression, Huber loss)
   - `flood_prob`: probability of a "large excess" monsoon month (binary, class-weighted because flood months are rare)
3. **Indices** (`fdp/indices.py`)
   - **IMD departure from LPA**: large excess ≥ +60%, excess +20 to +59%, normal, deficient −20 to −59%, large deficient ≤ −60%
   - **Flood risk** = large excess in June to September
   - **SPI-3**: 3-month rainfall total fitted to a gamma distribution per calendar month, mapped to a standard-normal score. SPI ≤ −1 is drought (WMO categories).
4. **Evaluation** (`train.py`): split strictly by time so nothing from the future leaks into training:
   - train on 1917–1995
   - early stopping on 1996–2005
   - report on **2006–2015**
   - climatology and SPI parameters also come from training years only

## Results (test years 2006–2015)

| Rainfall forecast | MAE (mm) | RMSE (mm) | Monsoon MAE (mm) |
|---|---|---|---|
| **LSTM + GRU** | **35.7** | 64.2 | **72.8** |
| Climatology (long-period average) | 37.7 | 64.0 | 73.6 |
| Same month last year | 47.9 | 85.6 | – |

| Event detection | Precision | Recall | F1 |
|---|---|---|---|
| **Drought (SPI-3 ≤ −1), LSTM + GRU** | 0.78 | 0.57 | **0.66** |
| Drought, using climatology for the target month | 0.86 | 0.34 | 0.49 |
| Flood risk (flood head, threshold tuned on validation) | 0.08 | 0.42 | 0.14 |
| Flood risk from point forecast ≥ +60% | 0.00 | 0.00 | 0.00 |

Full numbers are in `reports/metrics.json`, per-month predictions in `reports/test_predictions.csv`.

![Telangana forecast](reports/telangana_forecast.png)

### What the numbers say

- Monthly rainfall is hard to predict from past rainfall alone. The model beats "same month last year" clearly, but is only about 5% better than the long-period average in MAE.
- **Drought detection works well.** Drought builds up over months, so the model's forecast combined with the two observed months gives a much better SPI-3 call than assuming an average month (F1 0.66 vs 0.49).
- **Floods are the hard part.** A regression forecast stays close to the average and never flags a +60% month, which is why the separate flood head exists. It recovers 42% of flood months, but with low precision (about the base rate of flood months). Past rainfall alone isn't enough signal for extreme months.

### Next steps

- Add climate drivers: ENSO (Niño 3.4 / ONI) and the Indian Ocean Dipole are the strongest known predictors of Indian monsoon anomalies.
- Use daily or weekly data (e.g. IMD 0.25° gridded) for flood-scale events rather than monthly totals.
- Add river discharge and reservoir levels for flood risk specifically.

## Run it

```bash
pip install -r requirements.txt
python train.py                                   # ~2 min on CPU; writes models/ and reports/
python predict.py --subdivision TELANGANA --month 2015-08
pytest
```

Example output:

```json
{
  "subdivision": "TELANGANA",
  "month": "2015-08",
  "predicted_mm": 201.0,
  "long_period_average_mm": 213.7,
  "departure_pct": -6.0,
  "imd_category": "normal",
  "spi3": -0.16,
  "spi_category": "near normal",
  "drought": false,
  "flood_probability_score": 0.687,
  "flood_risk": false,
  "actual_mm": 160.5
}
```
