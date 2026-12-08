"""Train on all labelled loads and write both submission files."""
import pandas as pd

from data import DATA, ROOT, load, prepare
from model import FreightRateModel


def predict_validation(model, validation):
    output = pd.read_csv(DATA / "validation_predictions_template.csv")
    predictions = pd.Series(model.predict(validation), index=validation["load_id"])
    output["predicted_rate"] = output["load_id"].map(predictions).round(2)
    output.to_csv(ROOT / "validation_predictions.csv", index=False)


def predict_december(model, train, validation):
    """The December file has no coordinates or market_index.

    Coordinates come from the training data. market_index is each day's median in
    validation.csv, which is an input column, not a price.
    """
    path = DATA / "december_chart_inputs.csv"
    december = pd.read_csv(path)
    loads = december.drop(columns="predicted_rate")
    cities = train.drop_duplicates("pickup").set_index("pickup")
    for side in ("pickup", "delivery"):
        loads[f"{side}_lat"] = loads[side].map(cities["pickup_lat"])
        loads[f"{side}_lon"] = loads[side].map(cities["pickup_lon"])
    loads["market_index"] = loads["date"].map(validation.groupby("date")["market_index"].median())
    december["predicted_rate"] = model.predict(prepare(loads)).round(2)
    december.to_csv(path, index=False)


def main():
    train, validation = load("train_test.csv"), load("validation.csv")
    model = FreightRateModel().fit(train)
    predict_validation(model, validation)
    predict_december(model, train, validation)
    print("Wrote validation_predictions.csv and data/december_chart_inputs.csv")


if __name__ == "__main__":
    main()
