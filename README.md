# Freight Rate Prediction

Predicts the price of truckload shipments for November–December 2025, using labelled loads from January–October 2025.

## Results

Every test trains on earlier months and predicts later ones, matching how the model is used.

| Train | Test | MAE | RMSE | MAPE |
|---|---|---|---|---|
| Jan–Apr | May–Jun | $34.15 | $49.66 | 1.40% |
| Jan–Jun | Jul–Aug | $38.58 | $55.80 | 1.64% |
| Jan–Aug | Sep–Oct | $35.65 | $51.28 | 1.53% |
| **Average** | | **$36.13** | **$52.24** | **1.52%** |

These scores exclude the 1.4% of loads flagged as bad prices. Including them, the average MAE is $90.17. On cities hidden from training, MAE is $36.10.

## Quick start

Requires Python 3.10+. On Windows:

```powershell
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt

python src/validate.py    # reproduce the results above
python src/predict.py     # train the model and write the predictions
python score.py --predictions validation_predictions.csv --december-predictions data/december_chart_inputs.csv
```

On macOS or Linux, activate with `source .venv/bin/activate`.

## Approach

The model is an interpretable ridge regression on the log of rate per mile:

```
log(rate per mile) = equipment + distance curve + weight curve
                   + market index + yearly trend + quarter-end climb
                   + pickup location + delivery location + market shifts

predicted price = rate per mile × distance
```

- **Why regression?** The test period comes after the training data. Tree models cannot extend a trend past the dates they have seen; this model can.
- **New cities:** 12% of validation loads involve a city missing from training, so location is a smooth map over latitude and longitude instead of city names.
- **Market shifts:** sudden jumps in `market_index` mark lasting changes in price level.

## Data issues

| Issue | Treatment |
|---|---|
| `quote_signal` reverses its relationship with price from month to month | Not used |
| 677 prices far from those of similar loads | Excluded from training |
| Negative weights | Treated as sign errors |
| Missing `weight` | Filled with the typical weight |
| Missing `market_index` | Filled with that day's median |

## Assumption

Prices climb through March, June and September, then reset. December has no labels, so it is assumed to follow the same quarter-end pattern.

## Project structure

```
├── data/                        input files, with December predictions filled in
├── scorer_results/              December chart
├── src/
│   ├── data.py                  loading, cleaning and features
│   ├── model.py                 the pricing model
│   ├── validate.py              time-based and unseen-city validation
│   └── predict.py               final training and predictions
├── score.py                     provided scorer
├── validation_predictions.csv   final predictions
└── requirements.txt
```
