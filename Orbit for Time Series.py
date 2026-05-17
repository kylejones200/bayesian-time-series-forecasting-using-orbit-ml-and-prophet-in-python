"""Generated from Jupyter notebook: Orbit for Time Series

Magics and shell lines are commented out. Run with a normal Python interpreter."""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from orbit.diagnostics.metrics import rmse, smape
from orbit.diagnostics.plot import plot_predicted_data
from orbit.models import DLT
from orbit.utils.dataset import load_iclaims
from prophet import Prophet


def rmse(actual, predicted):
    return np.sqrt(np.mean((actual - predicted) ** 2))


def load_sample_data() -> None:
    data = load_iclaims()

    data["week"] = pd.to_datetime(data["week"])

    data = data.rename(columns={"week": "date", "claims": "value"})

    train_size = len(data) - 52

    train_df = data.iloc[:train_size]

    test_df = data.iloc[train_size:]

    model = DLT(response_col="value", date_col="date", seasonality=52)

    model.fit(df=train_df)

    predictions = model.predict(df=data)

    plot_predicted_data(
        df=data,
        predicted_df=predictions,
        date_col="date",
        actual_col="value",
        pred_col="prediction",
    )

    test_predictions = predictions.iloc[train_size:]

    test_actual = test_df["value"]

    print("\nTest Set Metrics:")

    print("SMAPE:", smape(test_actual, test_predictions["prediction"]))

    print("RMSE:", rmse(test_actual, test_predictions["prediction"]))

    print("\nPrediction Intervals:")

    print(predictions[["prediction", "prediction_5", "prediction_95"]].head())


def load_sample_data_2() -> None:
    data = load_iclaims()

    data["week"] = pd.to_datetime(data["week"])

    data = data.rename(columns={"week": "date", "claims": "value"})

    train_size = len(data) - 52

    train_df = data.iloc[:train_size]

    test_df = data.iloc[train_size:]

    model = DLT(response_col="value", date_col="date", seasonality=52)

    model.fit(df=train_df)

    predictions = model.predict(df=data)

    plot_predicted_data(data, predictions, "date", "value", "prediction")

    test_predictions = predictions.iloc[train_size:]

    test_actual = test_df["value"]

    print("\nTest Set Metrics:")

    print("SMAPE:", smape(test_actual, test_predictions["prediction"]))

    print("RMSE:", rmse(test_actual, test_predictions["prediction"]))

    print("\nPrediction Intervals:")

    print(predictions[["prediction", "prediction_5", "prediction_95"]].head())

    plt.figure(figsize=(15, 7))

    plt.plot(data["date"], data["value"], label="Actual", alpha=0.5)

    plt.plot(
        predictions["date"], predictions["prediction"], label="Predicted", color="red"
    )

    plt.fill_between(
        predictions["date"],
        predictions["prediction_5"],
        predictions["prediction_95"],
        color="red",
        alpha=0.1,
    )

    plt.axvline(
        x=train_df["date"].iloc[-1],
        color="black",
        linestyle="--",
        label="Train/Test Split",
    )

    plt.legend()

    plt.title("Time Series Forecast")

    plt.show()


def define_our_own_rmse_function() -> None:
    data = load_iclaims()

    data["week"] = pd.to_datetime(data["week"])

    data = data.rename(columns={"week": "date", "claims": "value"})

    train_size = len(data) - 52

    train_df = data.iloc[:train_size]

    test_df = data.iloc[train_size:]

    model = DLT(response_col="value", date_col="date", seasonality=52)

    model.fit(df=train_df)

    predictions = model.predict(df=data)

    plt.figure(figsize=(15, 7))

    plt.plot(data["date"], data["value"], label="Actual", alpha=0.5)

    plt.plot(
        predictions["date"], predictions["prediction"], label="Predicted", color="red"
    )

    plt.fill_between(
        predictions["date"],
        predictions["prediction_5"],
        predictions["prediction_95"],
        color="red",
        alpha=0.1,
    )

    plt.axvline(
        x=train_df["date"].iloc[-1],
        color="black",
        linestyle="--",
        label="Train/Test Split",
    )

    plt.legend()

    plt.title("Time Series Forecast")

    plt.show()

    test_predictions = predictions.iloc[train_size:]

    test_actual = test_df["value"]

    print("\nTest Set Metrics:")

    print("SMAPE:", smape(test_actual, test_predictions["prediction"]))

    print("RMSE:", rmse(test_actual, test_predictions["prediction"]))

    print("\nPrediction Intervals:")

    print(predictions[["prediction", "prediction_5", "prediction_95"]].head())


def define_our_own_rmse_function_2() -> None:
    data = pd.read_csv("SN_m_tot_V2.0.csv")

    data["Month"] = pd.to_datetime(data["Month"])

    data = data.rename(
        columns={"Month": "date", "Monthly mean total sunspot number": "value"}
    )

    train_size = len(data) - 48

    train_df = data.iloc[:train_size]

    test_df = data.iloc[train_size:]

    model = DLT(response_col="value", date_col="date", seasonality=12)

    model.fit(df=train_df)

    predictions = model.predict(df=data)

    plt.figure(figsize=(15, 7))

    plt.plot(data["date"], data["value"], label="Actual", alpha=0.5)

    plt.plot(
        predictions["date"], predictions["prediction"], label="Predicted", color="red"
    )

    plt.fill_between(
        predictions["date"],
        predictions["prediction_5"],
        predictions["prediction_95"],
        color="red",
        alpha=0.1,
    )

    plt.axvline(
        x=train_df["date"].iloc[-1],
        color="black",
        linestyle="--",
        label="Train/Test Split",
    )

    plt.legend()

    plt.title("Sunspot Forecast")

    plt.savefig("timeseries.png")

    plt.show()

    test_predictions = predictions.iloc[train_size:]

    test_actual = test_df["value"]

    print("\nTest Set Metrics:")

    print("SMAPE:", smape(test_actual, test_predictions["prediction"]))

    print("RMSE:", rmse(test_actual, test_predictions["prediction"]))

    print("\nPrediction Intervals:")

    print(predictions[["prediction", "prediction_5", "prediction_95"]].head())


def load_sample_data_3() -> None:
    data = pd.read_csv("monthly-sunspots.csv")

    data["Month"] = pd.to_datetime(data["Month"])

    data = data.rename(columns={"Month": "date", "Sunspots": "value"})

    train_size = len(data) - 52

    train_df = data.iloc[:train_size]

    test_df = data.iloc[train_size:]

    all_predictions = []

    dates = test_df["date"].tolist()

    actual_values = test_df["value"].tolist()

    window_size = 12

    step_size = 6

    for i in range(0, len(test_df), step_size):
        current_train = pd.concat([train_df, data.iloc[train_size : train_size + i]])
        model = DLT(
            response_col="value",
            date_col="date",
            seasonality=12,
            global_trend_option="linear",
        )
        model.fit(df=current_train)
        future_df = data.iloc[
            train_size + i : min(train_size + i + window_size, len(data))
        ]
        pred = model.predict(df=future_df)
        all_predictions.extend(pred["prediction"].tolist()[:step_size])

    all_predictions = all_predictions[: len(test_df)]

    final_predictions = pd.DataFrame(
        {
            "date": test_df["date"],
            "prediction": all_predictions,
            "actual": test_df["value"],
        }
    )

    plt.figure(figsize=(15, 7))

    plt.plot(data["date"], data["value"], label="Actual", alpha=0.5)

    plt.plot(train_df["date"], train_df["value"], label="Training Data", color="blue")

    plt.plot(
        final_predictions["date"],
        final_predictions["prediction"],
        label="Predicted",
        color="red",
    )

    plt.axvline(
        x=train_df["date"].iloc[-1],
        color="black",
        linestyle="--",
        label="Train/Test Split",
    )

    plt.legend()

    plt.title("Sunspots Forecast - Rolling Prediction")

    plt.show()

    print("\nTest Set Metrics:")

    print("SMAPE:", smape(final_predictions["actual"], final_predictions["prediction"]))

    print("RMSE:", rmse(final_predictions["actual"], final_predictions["prediction"]))

    print("\nPrediction Summary:")

    print(final_predictions.describe())


def notebook_step_006() -> None:
    df = pd.read_csv("monthly-sunspots.csv")

    df.head()


def define_rmse_function() -> None:
    data = pd.read_csv("SN_m_tot_V2.0.csv")

    data["Month"] = pd.to_datetime(data["Month"])

    data = data.rename(
        columns={"Month": "date", "Monthly mean total sunspot number": "value"}
    )

    train_size = len(data) - 48

    train_df = data.iloc[:train_size]

    test_df = data.iloc[train_size:]

    model_orbit = DLT(response_col="value", date_col="date", seasonality=12)

    model_orbit.fit(df=train_df)

    predictions_orbit = model_orbit.predict(df=data)

    prophet_data = data.rename(columns={"date": "ds", "value": "y"})

    prophet_train = prophet_data.iloc[:train_size]

    model_prophet = Prophet(yearly_seasonality=True)

    model_prophet.fit(prophet_train)

    future = prophet_data[["ds"]]

    predictions_prophet = model_prophet.predict(future)

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(15, 12))

    ax1.plot(data["date"], data["value"], label="Actual", alpha=0.5)

    ax1.plot(
        predictions_orbit["date"],
        predictions_orbit["prediction"],
        label="Predicted",
        color="red",
    )

    ax1.fill_between(
        predictions_orbit["date"],
        predictions_orbit["prediction_5"],
        predictions_orbit["prediction_95"],
        color="red",
        alpha=0.1,
    )

    ax1.axvline(
        x=train_df["date"].iloc[-1],
        color="black",
        linestyle="--",
        label="Train/Test Split",
    )

    ax1.legend()

    ax1.set_title("Orbit Model Forecast")

    ax2.plot(data["date"], data["value"], label="Actual", alpha=0.5)

    ax2.plot(
        predictions_prophet["ds"],
        predictions_prophet["yhat"],
        label="Predicted",
        color="green",
    )

    ax2.fill_between(
        predictions_prophet["ds"],
        predictions_prophet["yhat_lower"],
        predictions_prophet["yhat_upper"],
        color="green",
        alpha=0.1,
    )

    ax2.axvline(
        x=train_df["date"].iloc[-1],
        color="black",
        linestyle="--",
        label="Train/Test Split",
    )

    ax2.legend()

    ax2.set_title("Prophet Model Forecast")

    plt.tight_layout()

    plt.savefig("timeseries_comparison.png")

    plt.show()

    test_predictions_orbit = predictions_orbit.iloc[train_size:]

    test_actual = test_df["value"]

    print("\nOrbit Test Set Metrics:")

    print("SMAPE:", smape(test_actual, test_predictions_orbit["prediction"]))

    print("RMSE:", rmse(test_actual, test_predictions_orbit["prediction"]))

    test_predictions_prophet = predictions_prophet.iloc[train_size:]

    print("\nProphet Test Set Metrics:")

    print("SMAPE:", smape(test_actual, test_predictions_prophet["yhat"]))

    print("RMSE:", rmse(test_actual, test_predictions_prophet["yhat"]))

    print("\nOrbit Prediction Intervals:")

    print(predictions_orbit[["prediction", "prediction_5", "prediction_95"]].head())

    print("\nProphet Prediction Intervals:")

    print(predictions_prophet[["yhat", "yhat_lower", "yhat_upper"]].head())


def define_rmse_function_2() -> None:
    data = pd.read_csv("SN_m_tot_V2.0.csv")

    data["Month"] = pd.to_datetime(data["Month"])

    orbit_data = data.copy()

    prophet_data = data.copy()

    orbit_data = orbit_data.rename(columns={"Month": "date", "Sunspot": "response"})

    prophet_data = prophet_data.rename(columns={"Month": "ds", "Sunspot": "y"})

    train_size = len(data) - 48

    orbit_train = orbit_data.iloc[:train_size]

    orbit_test = orbit_data.iloc[train_size:]

    prophet_train = prophet_data.iloc[:train_size]

    prophet_test = prophet_data.iloc[train_size:]

    model_orbit = DLT(response_col="response", date_col="date", seasonality=12)

    model_orbit.fit(df=orbit_train)

    predictions_orbit = model_orbit.predict(df=orbit_data)

    model_prophet = Prophet(yearly_seasonality=True)

    model_prophet.fit(prophet_train)

    future = prophet_data[["ds"]]

    predictions_prophet = model_prophet.predict(future)

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(15, 12))

    ax1.plot(orbit_data["date"], orbit_data["response"], label="Actual", alpha=0.5)

    ax1.plot(
        predictions_orbit["date"],
        predictions_orbit["prediction"],
        label="Predicted",
        color="red",
    )

    ax1.fill_between(
        predictions_orbit["date"],
        predictions_orbit["prediction_5"],
        predictions_orbit["prediction_95"],
        color="red",
        alpha=0.1,
    )

    ax1.axvline(
        x=orbit_train["date"].iloc[-1],
        color="black",
        linestyle="--",
        label="Train/Test Split",
    )

    ax1.legend()

    ax1.set_title("Orbit Model Forecast")

    ax2.plot(prophet_data["ds"], prophet_data["y"], label="Actual", alpha=0.5)

    ax2.plot(
        predictions_prophet["ds"],
        predictions_prophet["yhat"],
        label="Predicted",
        color="green",
    )

    ax2.fill_between(
        predictions_prophet["ds"],
        predictions_prophet["yhat_lower"],
        predictions_prophet["yhat_upper"],
        color="green",
        alpha=0.1,
    )

    ax2.axvline(
        x=prophet_train["ds"].iloc[-1],
        color="black",
        linestyle="--",
        label="Train/Test Split",
    )

    ax2.legend()

    ax2.set_title("Prophet Model Forecast")

    plt.tight_layout()

    plt.savefig("timeseries_comparison.png")

    plt.show()

    test_predictions_orbit = predictions_orbit.iloc[train_size:]

    test_actual = orbit_test["response"]

    print("\nOrbit Test Set Metrics:")

    print("SMAPE:", smape(test_actual, test_predictions_orbit["prediction"]))

    print("RMSE:", rmse(test_actual, test_predictions_orbit["prediction"]))

    test_predictions_prophet = predictions_prophet.iloc[train_size:]

    print("\nProphet Test Set Metrics:")

    print("SMAPE:", smape(test_actual, test_predictions_prophet["yhat"]))

    print("RMSE:", rmse(test_actual, test_predictions_prophet["yhat"]))

    print("\nOrbit Prediction Intervals:")

    print(predictions_orbit[["prediction", "prediction_5", "prediction_95"]].head())

    print("\nProphet Prediction Intervals:")

    print(predictions_prophet[["yhat", "yhat_lower", "yhat_upper"]].head())


def main() -> None:
    load_sample_data()
    load_sample_data_2()
    define_our_own_rmse_function()
    define_our_own_rmse_function_2()
    load_sample_data_3()
    notebook_step_006()
    define_rmse_function()
    define_rmse_function_2()


if __name__ == "__main__":
    main()
