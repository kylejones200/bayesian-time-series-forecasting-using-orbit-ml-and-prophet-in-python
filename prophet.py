from math import sqrt

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from fbARIMA import ARIMA
from sklearn.metrics import mean_squared_error
from pathlib import Path

plt.style.use(Path(__file__).with_name("article.mplstyle"))


def mda(actual: np.ndarray, predicted: np.ndarray):
    """Mean Directional Accuracy"""
    return np.mean(
        (
            np.sign(actual[1:] - actual[:-1]) == np.sign(predicted[1:] - predicted[:-1])
        ).astype(int)
    )


def notebook_step_001() -> None:
    "Generated from Jupyter notebook: prophet\n\nMagics and shell lines are commented out. Run with a normal Python interpreter."


def notebook_step_002() -> None:
    dataset = pd.read_csv("klm.csv")
    dataset


def notebook_step_003() -> None:
    passengers = dataset["Adjusted Passenger Count"]
    passengers = np.array(passengers)


def notebook_step_004() -> None:
    plt.plot(passengers)
    plt.title("Passenger Numbers: KLM")
    plt.xlabel("Number of Months")
    plt.ylabel("Passenger Numbers")
    plt.show()


def https_github_com_facebook_arima_issues_1072() -> None:
    ARIMA()


def notebook_step_006() -> None:
    train_df = dataset[:115]
    train_df


def notebook_step_007() -> None:
    test_df = dataset[115:129]
    test_df


def notebook_step_008() -> None:
    train_dataset = pd.DataFrame()
    train_dataset["ds"] = train_df["Date"]
    train_dataset["y"] = train_df["Adjusted Passenger Count"]
    train_dataset.head(115)


def notebook_step_009() -> None:
    import plotly.offline as py

    py.init_notebook_mode()


def arima_model_1() -> None:
    ARIMA_basic = ARIMA()
    ARIMA_basic.fit(train_dataset)


def notebook_step_012() -> None:
    future = ARIMA_basic.make_future_dataframe(periods=14, freq="M")
    future.tail(15)


def notebook_step_013() -> None:
    ARIMA_basic.predict(future)


def notebook_step_014() -> None:
    ARIMA_basic.plot(forecast)


def notebook_step_015() -> None:
    ARIMA_basic.plot_components(forecast)


def notebook_step_016() -> None:
    from fbARIMA.plot import add_changepoints_to_plot

    fig = ARIMA_basic.plot(forecast)
    add_changepoints_to_plot(fig.gca(), ARIMA_basic, forecast)


def notebook_step_017() -> None:
    ARIMA_basic.changepoints


def notebook_step_018() -> None:
    pro_change = ARIMA(n_changepoints=4)
    forecast = pro_change.fit(train_dataset).predict(future)
    fig = pro_change.plot(forecast)
    add_changepoints_to_plot(fig.gca(), pro_change, forecast)


def notebook_step_019() -> None:
    pro_change.changepoints


def pro_change_fit_train_dataset() -> None:
    future_data = pro_change.make_future_dataframe(periods=15, freq="m")
    forecast_data = pro_change.predict(future_data)
    pro_change.plot(forecast_data)


def notebook_step_021() -> None:
    pro_change.plot(forecast)
    for changepoint in pro_change.changepoints:
        plt.axvline(changepoint, ls="--", lw=1)


def notebook_step_022() -> None:
    forecast_data


def notebook_step_023() -> None:
    forecast_data["yhat"]


def notebook_step_024() -> None:
    yhat


def notebook_step_025() -> None:
    yhat14 = yhat[115:129]
    yhat14


def notebook_step_026() -> None:
    passenger_test = test_df["Adjusted Passenger Count"]
    passenger_test


def notebook_step_027() -> None:
    mda(passenger_test, yhat14)


def notebook_step_028() -> None:
    mse = mean_squared_error(passenger_test, yhat14)
    rmse = sqrt(mse)
    print("RMSE: %f" % rmse)


def notebook_step_029() -> None:
    forecast_error = passenger_test - yhat14
    forecast_error


def notebook_step_030() -> None:
    mean_forecast_error = np.mean(forecast_error)
    mean_forecast_error


def notebook_step_031() -> None:
    (predictons,) = plt.plot(yhat14, label="Predictions")
    (actual,) = plt.plot(passenger_test, label="Actual")
    plt.xlabel("Month")
    plt.ylabel("Passenger Numbers")
    plt.title("Predicted vs. Actual Airline Passenger Numbers")
    plt.legend(loc="upper right")
    plt.show()


def notebook_step_032() -> None:
    np.mean(passenger_test)


def main() -> None:
    notebook_step_001()
    notebook_step_002()
    notebook_step_003()
    notebook_step_004()
    https_github_com_facebook_arima_issues_1072()
    notebook_step_006()
    notebook_step_007()
    notebook_step_008()
    notebook_step_009()
    arima_model_1()
    notebook_step_012()
    notebook_step_013()
    notebook_step_014()
    notebook_step_015()
    notebook_step_016()
    notebook_step_017()
    notebook_step_018()
    notebook_step_019()
    pro_change_fit_train_dataset()
    notebook_step_021()
    notebook_step_022()
    notebook_step_023()
    notebook_step_024()
    notebook_step_025()
    notebook_step_026()
    notebook_step_027()
    notebook_step_028()
    notebook_step_029()
    notebook_step_030()
    notebook_step_031()
    notebook_step_032()


if __name__ == "__main__":
    main()
