"""Validate the model the way it will be used: train on the past, test on the future."""
import numpy as np

from data import load
from model import FreightRateModel


def evaluate(train, test):
    error = FreightRateModel().fit(train).predict(test) - test["posted_rate"]
    clean = ~test["is_outlier"]
    actual = test.loc[clean, "posted_rate"]
    return {
        "MAE": error[clean].abs().mean(),
        "RMSE": np.sqrt((error[clean] ** 2).mean()),
        "MAPE": (error[clean].abs() / actual).mean() * 100,
        "MAE_all": error.abs().mean(),
    }


def show(label, r):
    print(f"{label:34s} MAE ${r['MAE']:6.2f}   RMSE ${r['RMSE']:6.2f}   "
          f"MAPE {r['MAPE']:.2f}%   MAE incl. bad prices ${r['MAE_all']:6.2f}")


def average(results):
    return {k: np.mean([r[k] for r in results]) for k in results[0]}


def main():
    df = load("train_test.csv")
    print(f"{len(df):,} loads, {df['is_outlier'].sum()} flagged as bad prices\n")

    print("Time-based validation")
    results = []
    for train_to, test_from, label in (
        (4, 5, "Train Jan-Apr, test May-Jun"),
        (6, 7, "Train Jan-Jun, test Jul-Aug"),
        (8, 9, "Train Jan-Aug, test Sep-Oct"),
    ):
        train = df[df["month"] <= train_to]
        test = df[df["month"].between(test_from, test_from + 1)]
        results.append(evaluate(train, test))
        show(label, results[-1])
    show("Average", average(results))

    print("\nUnseen cities (8 groups of 8 hidden cities, train Jan-Aug, test Sep-Oct)")
    cities = np.random.RandomState(0).permutation(sorted(df["pickup"].unique()))
    results = []
    for hidden in np.array_split(cities, 8):
        is_hidden = df["pickup"].isin(hidden) | df["delivery"].isin(hidden)
        results.append(evaluate(df[~is_hidden & (df["month"] <= 8)],
                                df[is_hidden & (df["month"] >= 9)]))
    show("Average", average(results))


if __name__ == "__main__":
    main()
