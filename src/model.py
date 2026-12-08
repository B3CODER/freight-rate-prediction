"""Freight rate model: an interpretable additive regression.

    log(rate per mile) = equipment + f(distance) + g(weight)
                       + market index + yearly trend
                       + quarter-end climb (per equipment type)
                       + h(pickup location) + h(delivery location)
                       + market shifts

    predicted price = rate per mile x distance

The log makes effects act as percentages. f and g are smooth curves and h is a smooth map,
so cities missing from training still get sensible values. quote_signal is left out because
its relationship with price reverses from month to month.
"""
import numpy as np
from sklearn.linear_model import Ridge
from sklearn.preprocessing import SplineTransformer

EQUIPMENT = ["Dry Van", "Flatbed", "Reefer"]
SHIFT_THRESHOLD = 0.06           # week-over-week jump in market_index
SHIFT_MIN_DAYS = 7               # days of data needed to estimate a shift


def find_market_shifts(df):
    """Dates when market_index suddenly jumped against the same weekday a week earlier."""
    daily = df.groupby("dt")["market"].median()
    change = daily - daily.shift(7, freq="D").reindex(daily.index)
    jumps = change.index[change.abs() > SHIFT_THRESHOLD]
    starts = [d for i, d in enumerate(jumps) if i == 0 or (d - jumps[i - 1]).days > 7]
    return [d for d in starts if (daily.index.max() - d).days >= SHIFT_MIN_DAYS]


class FreightRateModel:
    def fit(self, df):
        df = df[~df["is_outlier"]]           # never learn from bad prices

        self.distance_curve = SplineTransformer(
            n_knots=8, knots="quantile", extrapolation="linear").fit(self._log_distance(df))
        self.weight_curve = SplineTransformer(
            n_knots=6, knots="quantile", extrapolation="linear").fit(self._weight(df))
        self.lat_curve = SplineTransformer(n_knots=5).fit(df[["pickup_lat"]].to_numpy())
        self.lon_curve = SplineTransformer(n_knots=5).fit(df[["pickup_lon"]].to_numpy())
        self.shift_dates = find_market_shifts(df)

        self.ridge = Ridge(alpha=0.1).fit(self._features(df), np.log(df["rate_per_mile"]))
        return self

    def predict(self, df):
        rate_per_mile = np.exp(self.ridge.predict(self._features(df)))
        return rate_per_mile * df["distance"].to_numpy()

    def _features(self, df):
        equipment = np.column_stack([df["equipment"].eq(e) for e in EQUIPMENT]).astype(float)
        columns = [
            equipment,
            self.distance_curve.transform(self._log_distance(df)),
            self.weight_curve.transform(self._weight(df)),
            df[["market", "trend"]].to_numpy(),
            equipment * df[["q_ramp"]].to_numpy(),
            equipment * df[["q_month"]].to_numpy(),
            self._location(df, "pickup") + self._location(df, "delivery"),
        ]
        columns += [(df["dt"] >= d).to_numpy(float)[:, None] for d in self.shift_dates]
        return np.hstack(columns)

    def _location(self, df, side):
        """Smooth price map over latitude and longitude."""
        lat = self.lat_curve.transform(df[[f"{side}_lat"]].to_numpy())
        lon = self.lon_curve.transform(df[[f"{side}_lon"]].to_numpy())
        return (lat[:, :, None] * lon[:, None, :]).reshape(len(df), -1)

    @staticmethod
    def _log_distance(df):
        return np.log(df[["distance"]].to_numpy())

    @staticmethod
    def _weight(df):
        return df[["weight_fix"]].to_numpy() / 10_000
