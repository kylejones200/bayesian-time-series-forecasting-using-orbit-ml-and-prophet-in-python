"""Generated from Jupyter notebook: orbit-ml

Magics and shell lines are commented out. Run with a normal Python interpreter."""

import pandas as pd
from cmdstanpy import install_cmdstan
from orbit.diagnostics.metrics import rmse, smape
from orbit.diagnostics.plot import plot_predicted_data
from orbit.models import DLT, KTR
from orbit.utils.dataset import load_iclaims
from pathlib import Path
import matplotlib.pyplot as plt

plt.style.use(Path(__file__).with_name("article.mplstyle"))


def load_sample_data() -> None:
    df = load_iclaims()
    df["week"] = pd.to_datetime(df["week"])
    df = df.rename(columns={"week": "date", "claims": "value"})
    print(df.head())


def initialize_the_dlt_model() -> None:
    model = DLT(response_col="value", date_col="date", seasonality=52)
    model.fit(df)


def load_sample_data_2() -> None:
    df = load_iclaims()
    df["week"] = pd.to_datetime(df["week"])
    df = df.rename(columns={"week": "date", "claims": "value"})
    print(df.head())
    train_df = df.iloc[:-20]
    test_df = df.iloc[-20:]
    model = DLT(response_col="value", date_col="date", seasonality=52)
    model.fit(df=train_df)
    forecast = model.predict(df=test_df)
    plot_predicted_data(
        training_actual_df=train_df,
        predicted_df=forecast,
        date_col="date",
        actual_col="value",
        pred_col="prediction",
        test_actual_df=test_df,
    )


def install_or_overwrite_the_existing_installation() -> None:
    install_cmdstan(overwrite=True)


def predict_future_values() -> None:
    predictions = model.predict(df=data)
    plot_predicted_data(
        data, predictions, date_col="date", actual_col="value", pred_col="prediction"
    )


def extract_prediction_intervals() -> None:
    predictions[["prediction", "prediction_5", "prediction_95"]].head()


def initialize_a_model_with_custom_parameters() -> None:
    model = DLT(response_col="value", date_col="date", seasonality=52, damped=True)
    model.fit(train_df=data)


def use_kernel_trend_regression_ktr_with_custom_prio() -> None:
    model = KTR(
        response_col="value", date_col="date", seasonality=52, level_knot_prior=0.5
    )
    model.fit(train_df=data)


def calculate_smape_and_rmse() -> None:
    true_values = data["value"]
    predicted_values = predictions["prediction"]
    print("SMAPE:", smape(true_values, predicted_values))
    print("RMSE:", rmse(true_values, predicted_values))


def add_external_regressors_e_g_economic_indicators() -> None:
    data["recession"] = [1 if x % 12 < 3 else 0 for x in range(len(data))]
    model = DLT(
        response_col="value",
        date_col="date",
        seasonality=52,
        regressor_col=["recession"],
    )
    model.fit(train_df=data)


def main() -> None:
    load_sample_data()
    initialize_the_dlt_model()
    load_sample_data_2()
    install_or_overwrite_the_existing_installation()
    predict_future_values()
    extract_prediction_intervals()
    initialize_a_model_with_custom_parameters()
    use_kernel_trend_regression_ktr_with_custom_prio()
    calculate_smape_and_rmse()
    add_external_regressors_e_g_economic_indicators()


if __name__ == "__main__":
    main()
