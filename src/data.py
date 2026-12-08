"""Load the data, fix input errors and create features."""
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"

TYPICAL_WEIGHT = 31_500          # median weight in the training data (lb)
QUARTER_END_MONTHS = [3, 6, 9, 12]


def load(filename):
    return prepare(pd.read_csv(DATA / filename))


def prepare(df):
    """Clean the inputs and add features. Price is only used to flag bad labels."""
    df = df.copy()
    df["dt"] = pd.to_datetime(df["date"])
    df["month"] = df["dt"].dt.month

    # Negative weights have normal magnitudes, so they are treated as sign errors.
    df["weight_fix"] = df["weight"].abs().fillna(TYPICAL_WEIGHT)

    # market_index barely varies within a day, so gaps are filled with that day's median.
    daily_median = df.groupby("date")["market_index"].transform("median")
    df["market"] = df["market_index"].fillna(daily_median)

    # Long-term price growth.
    df["trend"] = (df["dt"] - pd.Timestamp("2025-01-01")).dt.days / 365

    # Prices climb through the last month of each quarter, then reset.
    # December has no labels: it is assumed to behave like March, June and September.
    is_quarter_end = df["month"].isin(QUARTER_END_MONTHS)
    df["q_ramp"] = np.where(is_quarter_end, df["dt"].dt.day / df["dt"].dt.days_in_month, 0.0)
    df["q_month"] = is_quarter_end.astype(float)

    if "posted_rate" in df:
        df["rate_per_mile"] = df["posted_rate"] / df["distance"]
        df["is_outlier"] = flag_bad_prices(df)
    return df


def flag_bad_prices(df):
    """Flag prices far from similar loads (same equipment, similar distance)."""
    distance_band = pd.qcut(df["distance"], 20, labels=False, duplicates="drop")
    typical = df.groupby([df["equipment"], distance_band])["rate_per_mile"].transform("median")
    ratio = df["rate_per_mile"] / typical
    return (ratio < 0.6) | (ratio > 1.6)
