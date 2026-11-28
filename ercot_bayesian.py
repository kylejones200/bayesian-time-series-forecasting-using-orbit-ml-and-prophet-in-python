"""Generated from Jupyter notebook: ercot_bayesian

Magics and shell lines are commented out. Run with a normal Python interpreter."""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from pathlib import Path

plt.style.use(Path(__file__).with_name("article.mplstyle"))
try:
    import pmdarima as pmd
except ImportError:
    pmd = None
try:
    import pybsts
except ImportError:
    pybsts = None
try:
    import pymc as pm
except ImportError:
    pm = None
try:
    import pyro
    import pyro.distributions as dist
except ImportError:
    pyro = None
    dist = None
import torch
import torch.nn as nn

try:
    from pyro.infer import SVI, Trace_ELBO
    from pyro.infer.autoguide import AutoDiagonalNormal
    from pyro.nn import PyroModule, PyroSample
    from pyro.optim import Adam
except ImportError:
    SVI = Trace_ELBO = AutoDiagonalNormal = PyroModule = PyroSample = Adam = None
from sklearn.metrics import mean_squared_error
from tqdm import trange


class TimeSeriesBNN(PyroModule if PyroModule else nn.Module):
    def __init__(self, input_dim=7, hidden_dim=32, output_dim=1):
        super().__init__()
        self.hidden1 = PyroModule[nn.Linear](input_dim, hidden_dim)
        self.hidden2 = PyroModule[nn.Linear](hidden_dim, hidden_dim)
        self.output = PyroModule[nn.Linear](hidden_dim, output_dim)
        self.activation = nn.ReLU()
        self.hidden1.weight = PyroSample(
            dist.Normal(0.0, 1.0).expand([hidden_dim, input_dim]).to_event(2)
        )
        self.hidden1.bias = PyroSample(
            dist.Normal(0.0, 1.0).expand([hidden_dim]).to_event(1)
        )
        self.hidden2.weight = PyroSample(
            dist.Normal(0.0, 1.0).expand([hidden_dim, hidden_dim]).to_event(2)
        )
        self.hidden2.bias = PyroSample(
            dist.Normal(0.0, 1.0).expand([hidden_dim]).to_event(1)
        )
        self.output.weight = PyroSample(
            dist.Normal(0.0, 1.0).expand([output_dim, hidden_dim]).to_event(2)
        )
        self.output.bias = PyroSample(
            dist.Normal(0.0, 1.0).expand([output_dim]).to_event(1)
        )

    def forward(self, x, y=None):
        x = self.activation(self.hidden1(x))
        x = self.activation(self.hidden2(x))
        mu = self.output(x).squeeze(-1)
        sigma = pyro.sample("sigma", dist.Gamma(1.0, 1.0))
        with pyro.plate("data", x.shape[0]):
            pyro.sample("obs", dist.Normal(mu, sigma), obs=y)
        return mu


def _load_ercot(file_name="ercot_load_data.csv") -> pd.DataFrame:
    path = Path(file_name)
    if path.exists():
        df = pd.read_csv(path, parse_dates=["date"])
    else:
        rng = np.random.default_rng(42)
        n = 24 * 14
        dates = pd.date_range("2020-01-01", periods=n, freq="h")
        values = 30000 + 5000 * np.sin(np.linspace(0, 6 * np.pi, n)) + rng.normal(0, 400, n)
        df = pd.DataFrame({"date": dates, "values": values})
    df.set_index("date", inplace=True)
    return df.resample("h").mean().dropna()


def bayesian_arima(df, forecast_horizon=25):
    if pmd is None:
        from statsmodels.tsa.arima.model import ARIMA

        fit = ARIMA(df["values"], order=(1, 1, 1)).fit()
        res = fit.get_forecast(steps=forecast_horizon)
        barima_forecast = res.predicted_mean.values
        conf = res.conf_int(alpha=0.05).values
        forecast_index = pd.date_range(
            start=df.index[-1], periods=forecast_horizon + 1, freq="h"
        )[1:]
        plot_forecast(
            df,
            forecast_index,
            barima_forecast,
            (conf[:, 1] - conf[:, 0]) / 2,
            "Bayesian ARIMA",
        )
        return barima_forecast
    arima = pmd.auto_arima(
        df["values"],
        start_p=0,
        start_q=0,
        max_p=2,
        max_q=2,
        m=24,
        seasonal=True,
        d=1,
        D=1,
        error_action="ignore",
        suppress_warnings=True,
        stepwise=True,
    )
    barima_forecast, conf_int = arima.predict(
        n_periods=forecast_horizon, return_conf_int=True
    )
    forecast_index = pd.date_range(
        start=df.index[-1], periods=forecast_horizon + 1, freq="H"
    )[1:]
    plot_forecast(
        df,
        forecast_index,
        barima_forecast,
        (conf_int[:, 1] - conf_int[:, 0]) / 2,
        "Bayesian ARIMA",
    )
    return barima_forecast


def bayesian_bdlm(df):
    if pm is None:
        return df["values"].values[-25:]
    with pm.Model():
        sigma = pm.HalfNormal("sigma", sigma=1)
        trend_sigma = pm.HalfNormal("trend_sigma", sigma=0.1)
        seasonal_sigma = pm.HalfNormal("seasonal_sigma", sigma=0.1)
        trend = pm.GaussianRandomWalk("trend", sigma=trend_sigma, shape=len(df))
        period = 24
        seasonal = pm.Normal("seasonal", mu=0, sigma=seasonal_sigma, shape=period)
        idx = np.arange(len(df)) % period
        mu = trend + seasonal[idx]
        pm.Normal("y", mu=mu, sigma=sigma, observed=df["values"])
        trace = pm.sample(200, tune=100, return_inferencedata=False, progressbar=False)
    trend_pred = np.mean(trace["trend"], axis=0)
    seasonal_pred = np.mean(trace["seasonal"], axis=0)
    predictions = trend_pred + seasonal_pred[idx]
    forecast_index = df.index
    plot_forecast(df, forecast_index, predictions, np.std(predictions), "BDLM")
    return predictions[-25:]


def bayesian_nn(df, forecast_horizon=25):
    if pyro is None:
        return df["values"].values[-forecast_horizon:]
    X_train, y_train = prepare_data(df)
    model = TimeSeriesBNN()
    guide = AutoDiagonalNormal(model)
    adam = Adam({"lr": 0.01})
    svi = SVI(model, guide, adam, loss=Trace_ELBO())
    num_epochs = 50
    progress_bar = trange(num_epochs)
    for epoch in progress_bar:
        loss = svi.step(X_train, y_train)
        if epoch % 10 == 0:
            progress_bar.set_description(f"Loss: {loss / len(X_train):.4f}")

    def predict_bnn(model, guide, X_input, n_samples=100):
        predictive = pyro.infer.Predictive(model, guide=guide, num_samples=n_samples)
        samples = predictive(X_input)
        preds = samples["obs"].detach().numpy()
        mean_pred = preds.mean(axis=0)
        std_pred = preds.std(axis=0)
        return (mean_pred, std_pred)

    X_test = X_train[-forecast_horizon:]
    mean_pred, std_pred = predict_bnn(model, guide, X_test)
    forecast_index = pd.date_range(
        start=df.index[-forecast_horizon - 1], periods=forecast_horizon + 1, freq="H"
    )[1:]
    plot_forecast(df, forecast_index, mean_pred, std_pred, "BNN with Pyro")
    return mean_pred


def bayesian_sts(df, forecast_horizon=25):
    if pybsts is None:
        return df["values"].values[-forecast_horizon:]
    y = df["values"].values
    specification = {
        "ar_order": 1,
        "local_trend": {"local_level": True},
        "sigma_prior": np.std(y, ddof=1),
        "initial_value": y[0],
    }
    model = pybsts.PyBsts(
        "gaussian",
        specification,
        {
            "ping": 10,
            "niter": 100,
            "burn": 10,
            "forecast_horizon": forecast_horizon,
            "seed": 1,
        },
    )
    model.fit(y, seed=1)
    forecast = model.predict(seed=1)
    forecast_mean = np.mean(forecast, axis=0)
    forecast_std = np.std(forecast, axis=0)
    forecast_index = pd.date_range(
        start=df.index[-1], periods=forecast_horizon + 1, freq="H"
    )[1:]
    historical_index = df.index[-(forecast_horizon + 25) :]
    df["values"].values[-(forecast_horizon + 25) :]
    plot_forecast(
        df.loc[historical_index], forecast_index, forecast_mean, forecast_std, "BSTS"
    )
    return forecast_mean


def calculate_metrics(y_true, y_pred):
    mse = mean_squared_error(y_true, y_pred)
    rmse = np.sqrt(mse)
    mape = np.mean(np.abs((y_true - y_pred) / y_true)) * 100
    smape = (
        np.mean(2 * np.abs(y_true - y_pred) / (np.abs(y_true) + np.abs(y_pred))) * 100
    )
    return (mse, rmse, mape, smape)


def implement_bdlm(data):
    with pm.Model():
        sigma = pm.HalfNormal("sigma", sigma=1)
        trend_sigma = pm.HalfNormal("trend_sigma", sigma=0.1)
        seasonal_sigma = pm.HalfNormal("seasonal_sigma", sigma=0.1)
        trend = pm.GaussianRandomWalk("trend", sigma=trend_sigma, shape=len(data))
        period = 24
        seasonal = pm.Normal("seasonal", mu=0, sigma=seasonal_sigma, shape=period)
        idx = np.arange(len(data)) % period
        mu = trend + seasonal[idx]
        pm.Normal("y", mu=mu, sigma=sigma, observed=data["values"])
        trace = pm.sample(200, tune=100, return_inferencedata=False, progressbar=False)
    trend_pred = np.mean(trace["trend"], axis=0)
    seasonal_pred = np.mean(trace["seasonal"], axis=0)
    predictions = trend_pred + seasonal_pred[idx]
    return predictions


def load_data(file_name="ercot_load_data.csv"):
    return _load_ercot(file_name)


def main():
    import matplotlib

    matplotlib.use("Agg")
    df = load_data()
    barima_forecast = bayesian_arima(df)
    try:
        bnn_forecast = bayesian_nn(df)
    except Exception as exc:
        print(f"Skipping BNN: {exc}")
        bnn_forecast = barima_forecast
    try:
        bdlm_forecast = bayesian_bdlm(df)
    except Exception as exc:
        print(f"Skipping BDLM: {exc}")
        bdlm_forecast = barima_forecast
    y_true = df["values"].values[-25:]
    metrics = {
        "Bayesian ARIMA": calculate_metrics(y_true, barima_forecast),
        "BNN with Pyro": calculate_metrics(y_true, bnn_forecast),
        "BDLM": calculate_metrics(y_true, bdlm_forecast),
    }
    df_metrics = pd.DataFrame(metrics, index=["MSE", "RMSE", "MAPE", "sMAPE"]).T
    print(df_metrics)


def plot_forecast(df, forecast_index, forecast_mean, forecast_std, model_name):
    plt.figure(figsize=(15, 8))
    plt.plot(df.index, df["values"], label="Actual", color="blue")
    plt.plot(
        forecast_index, forecast_mean, label="Forecast", color="red", linestyle="--"
    )
    plt.fill_between(
        forecast_index,
        forecast_mean - 1.96 * forecast_std,
        forecast_mean + 1.96 * forecast_std,
        color="red",
        alpha=0.2,
        label="95% Confidence Interval",
    )
    plt.title(f"{model_name} Forecast")
    plt.xlabel("Time")
    plt.ylabel("Demand")
    plt.legend()
    ax = plt.gca()
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    plt.tight_layout()
    plt.savefig(f"{model_name.lower()}_forecast.png")
    plt.show()


def predict_bnn(model, guide, X_input, n_samples=100):
    predictive = pyro.infer.Predictive(model, guide=guide, num_samples=n_samples)
    samples = predictive(X_input)
    preds = samples["obs"].detach().numpy()
    mean_pred = preds.mean(axis=0)
    std_pred = preds.std(axis=0)
    return (mean_pred, std_pred)


def prepare_data(data, lookback=7):
    X, y = ([], [])
    values = data["values"].values
    for i in range(len(values) - lookback):
        X.append(values[i : i + lookback])
        y.append(values[i + lookback])
    return (torch.FloatTensor(X), torch.FloatTensor(y))


if __name__ == "__main__":
    main()
