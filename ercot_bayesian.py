"""Generated from Jupyter notebook: ercot_bayesian

Magics and shell lines are commented out. Run with a normal Python interpreter."""


# --- code cell ---

# !pip install pybsts pymc  # Jupyter-only


# --- code cell ---

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pybsts

# Load and parse the dataset
df = pd.read_csv("ercot_load_data.csv", parse_dates=["date"])

# Set date as index and resample to hourly mean
df.set_index("date", inplace=True)
df = df.resample("h").mean().dropna()

y = df["values"].values
# Define and fit the BSTS model
specification = {
    "ar_order": 1,
    "local_trend": {"local_level": True},
    "sigma_prior": np.std(y, ddof=1),
    "initial_value": y[0],
}
model = pybsts.PyBsts(
    "gaussian",
    specification,
    {"ping": 10, "niter": 100, "forecast_horizon": 25, "seed": 1, "burn": 10},
)

model.fit(y)


# Plotting
plt.figure(figsize=(15, 8))
plt.plot(df.index, df["values"], label="Actual")
plt.title("BSTS Forecast")
plt.xlabel("Time")
plt.ylabel("Demand")
plt.grid(false)
plt.tight_layout()
plt.savefig("bsts_forecast.png")
plt.show()


# --- code cell ---

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pybsts

# Load and parse the dataset
df = pd.read_csv("ercot_load_data.csv", parse_dates=["date"])

# Set date as index and resample to hourly mean
df.set_index("date", inplace=True)
df = df.resample("h").mean().dropna()

# Extract the values
y = df["values"].values

# Define and fit the BSTS model
specification = {
    "ar_order": 1,
    "local_trend": {"local_level": True},
    "sigma_prior": np.std(y, ddof=1),
    "initial_value": y[0],
}

model = pybsts.PyBsts(
    "gaussian",
    specification,
    {"ping": 10, "niter": 100, "burn": 10, "forecast_horizon": 25, "seed": 1},
)

model.fit(y, seed=1)

# Forecasting
forecast_horizon = 25
forecast = model.predict(seed=1)

# Extract forecast mean and standard deviation
forecast_mean = np.mean(forecast, axis=0)
forecast_std = np.std(forecast, axis=0)

# Create forecast index for plotting
forecast_index = pd.date_range(
    start=df.index[-1], periods=forecast_horizon + 1, freq="h"
)[1:]

# Plotting
plt.figure(figsize=(15, 8))
plt.plot(df.index, df["values"], label="Actual", color="blue")
plt.plot(forecast_index, forecast_mean, label="Forecast", color="red", linestyle="--")
plt.fill_between(
    forecast_index,
    forecast_mean - 1.96 * forecast_std,
    forecast_mean + 1.96 * forecast_std,
    color="red",
    alpha=0.2,
    label="95% Confidence Interval",
)

plt.title("BSTS Forecast")
plt.xlabel("Time")
plt.ylabel("Demand")
plt.legend()
plt.grid(False)
plt.tight_layout()
plt.savefig("pybsts_forecast.png")
plt.show()


# --- code cell ---

import matplotlib.pyplot as plt
import numpy as np
import pymc as pm


# Bayesian Dynamic Linear Model (BDLM)
def implement_bdlm(data):
    with pm.Model() as model:
        # Enhanced priors for trend and seasonal components
        sigma = pm.HalfNormal("sigma", sigma=1)
        trend_sigma = pm.HalfNormal("trend_sigma", sigma=0.1)
        seasonal_sigma = pm.HalfNormal("seasonal_sigma", sigma=0.1)

        # Trend component
        trend = pm.GaussianRandomWalk("trend", sigma=trend_sigma, shape=len(data))

        # Seasonal components (daily)
        period = 24
        seasonal = pm.Normal("seasonal", mu=0, sigma=seasonal_sigma, shape=period)

        # Combine components
        idx = np.arange(len(data)) % period
        mu = trend + seasonal[idx]

        # Likelihood
        y = pm.Normal("y", mu=mu, sigma=sigma, observed=data["values"])

        # Sample from posterior
        trace = pm.sample(2000, tune=1000, return_inferencedata=False)

    # Generate predictions
    trend_pred = np.mean(trace["trend"], axis=0)
    seasonal_pred = np.mean(trace["seasonal"], axis=0)
    predictions = trend_pred + seasonal_pred[idx]

    return predictions


# Apply BDLM
predictions = implement_bdlm(df)

# Plotting
plt.figure(figsize=(15, 8))
plt.plot(df.index, df["values"], label="Actual")
plt.plot(df.index, predictions, label="BDLM Predictions")
plt.title("BDLM Forecast")
plt.xlabel("Time")
plt.ylabel("Demand")
plt.legend()
plt.grid(False)
plt.tight_layout()
plt.savefig("bdlm_forecast.png")
plt.show()


# --- code cell ---

# !pip install pyro-ppl  # Jupyter-only


# --- code cell ---

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pyro
import pyro.distributions as dist
import torch
import torch.nn as nn
from pyro.infer import SVI, Trace_ELBO
from pyro.infer.autoguide import AutoDiagonalNormal
from pyro.nn import PyroModule, PyroSample
from pyro.optim import Adam
from tqdm import trange

# Load and parse the dataset
df = pd.read_csv("ercot_load_data.csv", parse_dates=["date"])

# Set date as index and resample to hourly mean
df.set_index("date", inplace=True)
df = df.resample("h").mean().dropna()


# Prepare data for BNN
def prepare_data(data, lookback=7):
    X, y = [], []
    values = data["values"].values
    for i in range(len(values) - lookback):
        X.append(values[i : i + lookback])
        y.append(values[i + lookback])
    return torch.FloatTensor(X), torch.FloatTensor(y)


X_train, y_train = prepare_data(df)


class TimeSeriesBNN(PyroModule):
    def __init__(self, input_dim=7, hidden_dim=32, output_dim=1):
        super().__init__()
        self.hidden1 = PyroModule[nn.Linear](input_dim, hidden_dim)
        self.hidden2 = PyroModule[nn.Linear](hidden_dim, hidden_dim)
        self.output = PyroModule[nn.Linear](hidden_dim, output_dim)
        self.activation = nn.ReLU()

        # Set priors for weights and biases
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
            obs = pyro.sample("obs", dist.Normal(mu, sigma), obs=y)
        return mu


# Initialize model, guide, optimizer, and SVI
model = TimeSeriesBNN()
guide = AutoDiagonalNormal(model)
adam = Adam({"lr": 0.01})
svi = SVI(model, guide, adam, loss=Trace_ELBO())

# Training loop
num_epochs = 1000
progress_bar = trange(num_epochs)
for epoch in progress_bar:
    loss = svi.step(X_train, y_train)
    if epoch % 100 == 0:
        progress_bar.set_description(f"Loss: {loss / len(X_train):.4f}")


# Function for prediction
def predict_bnn(model, guide, X_input, n_samples=100):
    predictive = pyro.infer.Predictive(model, guide=guide, num_samples=n_samples)
    samples = predictive(X_input)
    preds = samples["obs"].detach().numpy()
    mean_pred = preds.mean(axis=0)
    std_pred = preds.std(axis=0)
    return mean_pred, std_pred


# Forecasting
forecast_horizon = 25
X_test = X_train[-forecast_horizon:]
mean_pred, std_pred = predict_bnn(model, guide, X_test)

# Create forecast index
forecast_index = pd.date_range(
    start=df.index[-forecast_horizon - 1], periods=forecast_horizon + 1, freq="h"
)[1:]

# Plotting
plt.figure(figsize=(15, 8))
plt.plot(df.index, df["values"], label="Actual", color="blue")
plt.plot(forecast_index, mean_pred, label="Forecast", color="red", linestyle="--")
plt.fill_between(
    forecast_index,
    mean_pred - 1.96 * std_pred,
    mean_pred + 1.96 * std_pred,
    color="red",
    alpha=0.2,
    label="95% Confidence Interval",
)

plt.title("BNN Forecast with Pyro")
plt.xlabel("Time")
plt.ylabel("Demand")
plt.legend()
plt.grid(False)
plt.tight_layout()
plt.savefig("bnn_pyro_forecast.png")
plt.show()


# --- code cell ---

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pmdarima as pmd

# Load and parse the dataset
df = pd.read_csv("ercot_load_data.csv", parse_dates=["date"])

# Set date as index and resample to hourly mean
df.set_index("date", inplace=True)
df = df.resample("h").mean().dropna()

# Fit Bayesian ARIMA model
arima = pmd.auto_arima(
    df["values"],
    start_p=0,
    start_q=0,
    max_p=2,
    max_q=2,
    m=24,  # Seasonality (daily pattern for hourly data)
    seasonal=True,
    d=1,
    D=1,
    error_action="ignore",
    suppress_warnings=True,
    stepwise=True,
)

# In-sample predictions
barima_pred = arima.predict_in_sample()
barima_std = np.ones_like(barima_pred) * np.sqrt(arima.arima_res_.mse)

# Out-of-sample forecast
forecast_horizon = 25
barima_forecast, conf_int = arima.predict(
    n_periods=forecast_horizon, return_conf_int=True
)

# Create forecast index
forecast_index = pd.date_range(
    start=df.index[-1], periods=forecast_horizon + 1, freq="h"
)[1:]

# Plotting
plt.figure(figsize=(15, 8))
plt.plot(df.index, df["values"], label="Actual", color="blue")
plt.plot(df.index, barima_pred, label="In-sample Predictions", color="green")
plt.plot(
    forecast_index,
    barima_forecast,
    label="Out-of-sample Forecast",
    color="red",
    linestyle="--",
)
plt.fill_between(
    forecast_index,
    conf_int[:, 0],
    conf_int[:, 1],
    color="red",
    alpha=0.2,
    label="95% Confidence Interval",
)

plt.title("Bayesian ARIMA Forecast")
plt.xlabel("Time")
plt.ylabel("Demand")
plt.legend()
plt.grid(False)
plt.tight_layout()
plt.savefig("barima_forecast.png")
plt.show()


# --- code cell ---

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pmdarima as pmd
import pybsts
import pymc as pm
import pyro
import pyro.distributions as dist
import torch
import torch.nn as nn
from pyro.infer import SVI, Trace_ELBO
from pyro.infer.autoguide import AutoDiagonalNormal
from pyro.nn import PyroModule, PyroSample
from pyro.optim import Adam
from sklearn.metrics import mean_squared_error
from tqdm import trange


# === Data Loading ===
def load_data(file_name="ercot_load_data.csv"):
    df = pd.read_csv(file_name, parse_dates=["date"])
    df.set_index("date", inplace=True)
    df = df.resample("h").mean().dropna()
    return df


# === Plotting Function ===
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


# === Performance Metrics ===
def calculate_metrics(y_true, y_pred):
    mse = mean_squared_error(y_true, y_pred)
    rmse = np.sqrt(mse)
    mape = np.mean(np.abs((y_true - y_pred) / y_true)) * 100
    smape = (
        np.mean(2 * np.abs(y_true - y_pred) / (np.abs(y_true) + np.abs(y_pred))) * 100
    )
    return mse, rmse, mape, smape


# === Bayesian ARIMA ===
def bayesian_arima(df, forecast_horizon=25):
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


# === Bayesian Neural Network (BNN) ===
class TimeSeriesBNN(PyroModule):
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
            obs = pyro.sample("obs", dist.Normal(mu, sigma), obs=y)
        return mu


def prepare_data(data, lookback=7):
    X, y = [], []
    values = data["values"].values
    for i in range(len(values) - lookback):
        X.append(values[i : i + lookback])
        y.append(values[i + lookback])
    return torch.FloatTensor(X), torch.FloatTensor(y)


def bayesian_nn(df, forecast_horizon=25):
    X_train, y_train = prepare_data(df)
    model = TimeSeriesBNN()
    guide = AutoDiagonalNormal(model)
    adam = Adam({"lr": 0.01})
    svi = SVI(model, guide, adam, loss=Trace_ELBO())

    num_epochs = 1000
    progress_bar = trange(num_epochs)
    for epoch in progress_bar:
        loss = svi.step(X_train, y_train)
        if epoch % 100 == 0:
            progress_bar.set_description(f"Loss: {loss / len(X_train):.4f}")

    def predict_bnn(model, guide, X_input, n_samples=100):
        predictive = pyro.infer.Predictive(model, guide=guide, num_samples=n_samples)
        samples = predictive(X_input)
        preds = samples["obs"].detach().numpy()
        mean_pred = preds.mean(axis=0)
        std_pred = preds.std(axis=0)
        return mean_pred, std_pred

    X_test = X_train[-forecast_horizon:]
    mean_pred, std_pred = predict_bnn(model, guide, X_test)
    forecast_index = pd.date_range(
        start=df.index[-forecast_horizon - 1], periods=forecast_horizon + 1, freq="H"
    )[1:]

    plot_forecast(df, forecast_index, mean_pred, std_pred, "BNN with Pyro")
    return mean_pred


# === Bayesian Neural Network (BNN) ===
class TimeSeriesBNN(PyroModule):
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
            obs = pyro.sample("obs", dist.Normal(mu, sigma), obs=y)
        return mu


# === Bayesian Dynamic Linear Model (BDLM) ===
def bayesian_bdlm(df):
    with pm.Model() as model:
        sigma = pm.HalfNormal("sigma", sigma=1)
        trend_sigma = pm.HalfNormal("trend_sigma", sigma=0.1)
        seasonal_sigma = pm.HalfNormal("seasonal_sigma", sigma=0.1)

        trend = pm.GaussianRandomWalk("trend", sigma=trend_sigma, shape=len(df))

        period = 24
        seasonal = pm.Normal("seasonal", mu=0, sigma=seasonal_sigma, shape=period)

        idx = np.arange(len(df)) % period
        mu = trend + seasonal[idx]

        y = pm.Normal("y", mu=mu, sigma=sigma, observed=df["values"])

        trace = pm.sample(2000, tune=1000, return_inferencedata=False)

    trend_pred = np.mean(trace["trend"], axis=0)
    seasonal_pred = np.mean(trace["seasonal"], axis=0)
    predictions = trend_pred + seasonal_pred[idx]

    forecast_index = df.index
    plot_forecast(df, forecast_index, predictions, np.std(predictions), "BDLM")
    return predictions[-25:]


# === Main Function ===
def main():
    df = load_data()

    barima_forecast = bayesian_arima(df)
    bnn_forecast = bayesian_nn(df)
    bdlm_forecast = bayesian_bdlm(df)
    TimeSeriesBNN_forecast = TimeSeriesBNN(df)

    y_true = df["values"].values[-25:]

    metrics = {
        "Bayesian ARIMA": calculate_metrics(y_true, barima_forecast),
        "BNN with not pyro": calculate_metrics(y_true, bnn_forecast),
        "BDLM": calculate_metrics(y_true, bdlm_forecast),
        "pyro": calculate_metrics(y_true, TimeSeriesBNN_forecast),
    }

    # Convert to DataFrame for better readability
    df_metrics = pd.DataFrame(metrics, index=["MSE", "RMSE", "MAPE", "sMAPE"]).T
    print(df_metrics)

    # Plot comparison
    df_metrics.plot(kind="bar", figsize=(15, 8))
    plt.title("Model Comparison")
    plt.ylabel("Error")
    ax = plt.gca()
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    plt.tight_layout()
    plt.savefig("model_comparison.png")
    plt.show()


if __name__ == "__main__":
    main()


# --- code cell ---


# === Bayesian Structural Time Series (BSTS) ===
def bayesian_sts(df, forecast_horizon=25):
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

    # Only plot the last 25 steps
    historical_index = df.index[-(forecast_horizon + 25) :]
    historical_values = df["values"].values[-(forecast_horizon + 25) :]

    plot_forecast(
        df.loc[historical_index], forecast_index, forecast_mean, forecast_std, "BSTS"
    )
    return forecast_mean


# === Bayesian Dynamic Linear Model (BDLM) ===
def bayesian_bdlm(df, forecast_horizon=25):
    with pm.Model() as model:
        sigma = pm.HalfNormal("sigma", sigma=1)
        trend_sigma = pm.HalfNormal("trend_sigma", sigma=0.1)
        seasonal_sigma = pm.HalfNormal("seasonal_sigma", sigma=0.1)

        trend = pm.GaussianRandomWalk("trend", sigma=trend_sigma, shape=len(df))

        period = 24
        seasonal = pm.Normal("seasonal", mu=0, sigma=seasonal_sigma, shape=period)

        idx = np.arange(len(df)) % period
        mu = trend + seasonal[idx]

        y = pm.Normal("y", mu=mu, sigma=sigma, observed=df["values"])

        trace = pm.sample(2000, tune=1000, return_inferencedata=False)

    trend_pred = np.mean(trace["trend"], axis=0)
    seasonal_pred = np.mean(trace["seasonal"], axis=0)
    predictions = trend_pred + seasonal_pred[idx]

    # Only plot the last 25 steps
    forecast_index = df.index[-forecast_horizon:]
    historical_index = df.index[-(forecast_horizon + 25) :]
    historical_values = df["values"].values[-(forecast_horizon + 25) :]

    plot_forecast(
        df.loc[historical_index],
        forecast_index,
        predictions[-forecast_horizon:],
        np.std(predictions),
        "BDLM",
    )
    return predictions[-forecast_horizon:]


# === Bayesian Neural Network (BNN) ===
def bayesian_nn(df, forecast_horizon=25):
    X_train, y_train = prepare_data(df)
    model = TimeSeriesBNN()
    guide = AutoDiagonalNormal(model)
    adam = Adam({"lr": 0.01})
    svi = SVI(model, guide, adam, loss=Trace_ELBO())

    num_epochs = 1000
    progress_bar = trange(num_epochs)
    for epoch in progress_bar:
        loss = svi.step(X_train, y_train)
        if epoch % 100 == 0:
            progress_bar.set_description(f"Loss: {loss / len(X_train):.4f}")

    def predict_bnn(model, guide, X_input, n_samples=100):
        predictive = pyro.infer.Predictive(model, guide=guide, num_samples=n_samples)
        samples = predictive(X_input)
        preds = samples["obs"].detach().numpy()
        mean_pred = preds.mean(axis=0)
        std_pred = preds.std(axis=0)
        return mean_pred, std_pred

    X_test = X_train[-forecast_horizon:]
    mean_pred, std_pred = predict_bnn(model, guide, X_test)
    forecast_index = pd.date_range(
        start=df.index[-forecast_horizon - 1], periods=forecast_horizon + 1, freq="H"
    )[1:]

    # Only plot the last 25 steps
    historical_index = df.index[-(forecast_horizon + 25) :]
    historical_values = df["values"].values[-(forecast_horizon + 25) :]

    plot_forecast(
        df.loc[historical_index], forecast_index, mean_pred, std_pred, "BNN with Pyro"
    )
    return mean_pred


# === Bayesian ARIMA ===
def bayesian_arima(df, forecast_horizon=25):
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

    # Forecasting
    barima_forecast, conf_int = arima.predict(
        n_periods=forecast_horizon, return_conf_int=True
    )
    forecast_index = pd.date_range(
        start=df.index[-1], periods=forecast_horizon + 1, freq="H"
    )[1:]

    # Only plot the last 25 steps
    historical_index = df.index[-(forecast_horizon + 25) :]
    historical_values = df["values"].values[-(forecast_horizon + 25) :]

    plot_forecast(
        df.loc[historical_index],
        forecast_index,
        barima_forecast,
        (conf_int[:, 1] - conf_int[:, 0]) / 2,
        "Bayesian ARIMA",
    )
    return barima_forecast


# --- code cell ---

if __name__ == "__main__":
    main()


# --- code cell ---


# === Main Function ===
def main():
    df = load_data()

    barima_forecast = bayesian_arima(df)
    bnn_forecast = bayesian_nn(df)
    bdlm_forecast = bayesian_bdlm(df)
    bsts_forecast = bayesian_sts(df)

    y_true = df["values"].values[-25:]

    metrics = {
        "Bayesian ARIMA": calculate_metrics(y_true, barima_forecast),
        "BNN with Pyro": calculate_metrics(y_true, bnn_forecast),
        "BDLM": calculate_metrics(y_true, bdlm_forecast),
        "BSTS": calculate_metrics(y_true, bsts_forecast),
    }

    # Convert to DataFrame for better readability
    df_metrics = pd.DataFrame(metrics, index=["MSE", "RMSE", "MAPE", "sMAPE"]).T
    print(df_metrics)

    # Plot comparison
    df_metrics.plot(kind="bar", figsize=(15, 8))
    plt.title("Model Comparison")
    plt.ylabel("Error")
    ax = plt.gca()
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    plt.tight_layout()
    plt.savefig("model_comparison.png")
    plt.show()


if __name__ == "__main__":
    main()


# --- code cell ---


# === Bayesian ARIMA ===
def bayesian_arima(df, forecast_horizon=25):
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

    # Forecasting
    barima_forecast, conf_int = arima.predict(
        n_periods=forecast_horizon, return_conf_int=True
    )
    forecast_index = pd.date_range(
        start=df.index[-1], periods=forecast_horizon + 1, freq="H"
    )[1:]

    # Plot all historical data
    plt.figure(figsize=(15, 8))
    plt.plot(df.index, df["values"], label="Actual", color="blue")

    # Plot only the last 25 steps of the forecast
    plt.plot(
        forecast_index, barima_forecast, label="Forecast", color="red", linestyle="--"
    )
    plt.fill_between(
        forecast_index,
        conf_int[-forecast_horizon:, 0],
        conf_int[-forecast_horizon:, 1],
        color="red",
        alpha=0.2,
        label="95% Confidence Interval",
    )

    # Customizations
    plt.title("Bayesian ARIMA Forecast")
    plt.xlabel("Time")
    plt.ylabel("Demand")
    plt.legend()
    ax = plt.gca()
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    plt.tight_layout()
    plt.savefig("bayesian_arima_forecast.png")
    plt.show()

    return barima_forecast


# --- code cell ---

bayesian_arima(df)


# --- code cell ---


# === Bayesian ARIMA with Proper Alignment ===
def bayesian_arima(df, forecast_horizon=25):
    # Prepare TimeSeriesSplit to hold out the last 25 values
    tscv = TimeSeriesSplit(n_splits=config.get('cv', {}).get('n_splits', 5))
    y = df["values"].values

    # Split the data, holding out the last 25 values
    for train_index, test_index in tscv.split(y):
        train, test = y[train_index], y[test_index]

    # Train ARIMA on the training set with enhanced parameters
    arima = pmd.auto_arima(
        train,
        start_p=0,
        start_q=0,
        max_p=3,
        max_q=3,
        start_P=0,
        start_Q=0,
        max_P=2,
        max_Q=2,
        m=24,
        seasonal=True,
        d=None,
        D=1,
        test="adf",
        trace=True,
        error_action="ignore",
        suppress_warnings=True,
        stepwise=True,
    )

    # Forecast the held-out values
    barima_forecast, conf_int = arima.predict(
        n_periods=forecast_horizon, return_conf_int=True
    )

    # Align the forecast index with the last 25 steps of the actuals
    forecast_index = df.index[-forecast_horizon:]

    # Plot all historical data
    plt.figure(figsize=(15, 8))
    plt.plot(df.index, df["values"], label="Actual", color="blue")

    # Plot the forecast aligned with the last 25 points
    plt.plot(
        forecast_index, barima_forecast, label="Forecast", color="red", linestyle="--"
    )
    plt.fill_between(
        forecast_index,
        conf_int[:, 0],
        conf_int[:, 1],
        color="red",
        alpha=0.2,
        label="95% Confidence Interval",
    )

    # Add dashed vertical line where holdout set begins
    holdout_start = df.index[-forecast_horizon]
    plt.axvline(x=holdout_start, color="black", linestyle="--", label="Holdout Start")

    # Customizations
    plt.title("Properly Aligned Bayesian ARIMA Forecast with TimeSeriesSplit")
    plt.xlabel("Time")
    plt.ylabel("Demand")
    plt.legend()
    ax = plt.gca()
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    plt.tight_layout()
    plt.savefig("properly_aligned_bayesian_arima_timesplit_forecast.png")
    plt.show()

    return barima_forecast


bayesian_arima(df)


# --- code cell ---


# === Simplified Bayesian ARIMA ===
def bayesian_arima(df, forecast_horizon=25):
    # Train on all but the last 25 points
    train = df["values"].iloc[:-forecast_horizon].values
    test = df["values"].iloc[-forecast_horizon:].values

    # Train ARIMA on the training set
    arima = pmd.auto_arima(
        train,
        start_p=0,
        start_q=0,
        max_p=3,
        max_q=3,
        start_P=0,
        start_Q=0,
        max_P=2,
        max_Q=2,
        m=24,
        seasonal=True,
        d=None,
        D=1,
        test="adf",
        trace=True,
        error_action="ignore",
        suppress_warnings=True,
        stepwise=True,
    )

    # Forecast the last 25 points
    barima_forecast, conf_int = arima.predict(
        n_periods=forecast_horizon, return_conf_int=True
    )
    forecast_index = df.index[-forecast_horizon:]

    # Plot all historical data
    plt.figure(figsize=(15, 8))
    plt.plot(df.index, df["values"], label="Actual", color="blue")

    # Plot the forecast for the last 25 points
    plt.plot(
        forecast_index, barima_forecast, label="Forecast", color="red", linestyle="--"
    )
    plt.fill_between(
        forecast_index,
        conf_int[:, 0],
        conf_int[:, 1],
        color="red",
        alpha=0.2,
        label="95% Confidence Interval",
    )

    # Add dashed vertical line where holdout set begins
    holdout_start = df.index[-forecast_horizon]
    plt.axvline(x=holdout_start, color="black", linestyle="--", label="Holdout Start")

    # Customizations
    plt.title("Simplified Bayesian ARIMA Forecast")
    plt.xlabel("Time")
    plt.ylabel("Demand")
    plt.legend()
    ax = plt.gca()
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    plt.tight_layout()
    plt.savefig("simplified_bayesian_arima_forecast.png")
    plt.show()

    return barima_forecast


# --- duplicate code cell omitted (identical to earlier cell) ---


# --- code cell ---


# === Simplified Bayesian Neural Network (BNN) ===
def bayesian_nn(df, forecast_horizon=25):
    # Prepare data for BNN
    def prepare_data(data, lookback=7):
        X, y = [], []
        values = data["values"].values
        for i in range(len(values) - lookback):
            X.append(values[i : i + lookback])
            y.append(values[i + lookback])
        return torch.FloatTensor(X), torch.FloatTensor(y)

    X_train, y_train = prepare_data(df.iloc[:-forecast_horizon])
    X_test, y_test = prepare_data(df.iloc[-(forecast_horizon + 7) :])

    # Define BNN model
    class TimeSeriesBNN(PyroModule):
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
                obs = pyro.sample("obs", dist.Normal(mu, sigma), obs=y)
            return mu

    # Train the BNN model
    model = TimeSeriesBNN()
    guide = AutoDiagonalNormal(model)
    adam = Adam({"lr": 0.01})
    svi = SVI(model, guide, adam, loss=Trace_ELBO())

    num_epochs = 1000
    for epoch in trange(num_epochs):
        svi.step(X_train, y_train)

    # Predict using the BNN model
    def predict_bnn(model, guide, X_input, n_samples=100):
        predictive = pyro.infer.Predictive(model, guide=guide, num_samples=n_samples)
        samples = predictive(X_input)
        preds = samples["obs"].detach().numpy()
        mean_pred = preds.mean(axis=0)
        std_pred = preds.std(axis=0)
        return mean_pred, std_pred

    mean_pred, std_pred = predict_bnn(model, guide, X_test)

    # Forecast index for the last 25 points
    forecast_index = df.index[-forecast_horizon:]

    # Plot all historical data
    plt.figure(figsize=(15, 8))
    plt.plot(df.index, df["values"], label="Actual", color="blue")

    # Plot the forecast for the last 25 points
    plt.plot(forecast_index, mean_pred, label="Forecast", color="red", linestyle="--")
    plt.fill_between(
        forecast_index,
        mean_pred - 1.96 * std_pred,
        mean_pred + 1.96 * std_pred,
        color="red",
        alpha=0.2,
        label="95% Confidence Interval",
    )

    # Add dashed vertical line where holdout set begins
    holdout_start = df.index[-forecast_horizon]
    plt.axvline(x=holdout_start, color="black", linestyle="--", label="Holdout Start")

    # Customizations
    plt.title("Simplified BNN Forecast")
    plt.xlabel("Time")
    plt.ylabel("Demand")
    plt.legend()
    ax = plt.gca()
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    plt.tight_layout()
    plt.savefig("simplified_bnn_forecast.png")
    plt.show()

    return mean_pred


# --- code cell ---

bayesian_nn(df)


# --- code cell ---


# === Simplified Bayesian Dynamic Linear Model (BDLM) with Confidence Interval ===
def bayesian_bdlm(df, forecast_horizon=25):
    # Split into training and test set
    train = df.iloc[:-forecast_horizon]
    test = df.iloc[-forecast_horizon:]

    # Fit BDLM model
    with pm.Model() as model:
        sigma = pm.HalfNormal("sigma", sigma=1)
        trend_sigma = pm.HalfNormal("trend_sigma", sigma=0.1)
        seasonal_sigma = pm.HalfNormal("seasonal_sigma", sigma=0.1)

        trend = pm.GaussianRandomWalk("trend", sigma=trend_sigma, shape=len(train))

        period = 24
        seasonal = pm.Normal("seasonal", mu=0, sigma=seasonal_sigma, shape=period)

        idx = np.arange(len(train)) % period
        mu = trend + seasonal[idx]

        y = pm.Normal("y", mu=mu, sigma=sigma, observed=train["values"])

        trace = pm.sample(2000, tune=1000, return_inferencedata=False)

    # Forecasting
    trend_pred = np.mean(trace["trend"], axis=0)
    seasonal_pred = np.mean(trace["seasonal"], axis=0)
    predictions = trend_pred + seasonal_pred[idx]

    # Calculate 95% credible intervals
    lower_bound = np.percentile(trace["trend"], 2.5, axis=0) + seasonal_pred[idx]
    upper_bound = np.percentile(trace["trend"], 97.5, axis=0) + seasonal_pred[idx]

    # Forecast index for the last 25 points
    forecast_index = df.index[-forecast_horizon:]

    # Plot all historical data
    plt.figure(figsize=(15, 8))
    plt.plot(df.index, df["values"], label="Actual", color="blue")

    # Plot the forecast for the last 25 points
    plt.plot(
        forecast_index,
        predictions[-forecast_horizon:],
        label="Forecast",
        color="red",
        linestyle="--",
    )
    plt.fill_between(
        forecast_index,
        lower_bound[-forecast_horizon:],
        upper_bound[-forecast_horizon:],
        color="red",
        alpha=0.2,
        label="95% Confidence Interval",
    )

    # Add dashed vertical line where holdout set begins
    holdout_start = df.index[-forecast_horizon]
    plt.axvline(x=holdout_start, color="black", linestyle="--", label="Holdout Start")

    # Customizations
    plt.title("Simplified BDLM Forecast with Confidence Interval")
    plt.xlabel("Time")
    plt.ylabel("Demand")
    plt.legend()
    ax = plt.gca()
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    plt.tight_layout()
    plt.savefig("simplified_bdlm_forecast.png")
    plt.show()

    return predictions[-forecast_horizon:]


# --- code cell ---

bayesian_bdlm(df)


# --- code cell ---


# === Simplified Bayesian Structural Time Series (BSTS) ===
def bayesian_sts(df, forecast_horizon=25):
    train = df["values"].iloc[:-forecast_horizon].values

    # Define and fit the BSTS model
    specification = {
        "ar_order": 1,
        "local_trend": {"local_level": True},
        "sigma_prior": np.std(train, ddof=1),
        "initial_value": train[0],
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

    model.fit(train, seed=1)
    forecast = model.predict(seed=1)
    forecast_mean = np.mean(forecast, axis=0)
    forecast_std = np.std(forecast, axis=0)

    # Forecast index for the last 25 points
    forecast_index = df.index[-forecast_horizon:]

    # Use modular visualization
    plot_forecast(
        df,
        forecast_index,
        forecast_mean,
        forecast_mean - 1.96 * forecast_std,
        forecast_mean + 1.96 * forecast_std,
        model_name="BSTS",
    )

    return forecast_mean


# --- code cell ---


# === Simplified Bayesian Neural Network (BNN) ===
def bayesian_nn(df, forecast_horizon=25):
    # Prepare data for BNN
    def prepare_data(data, lookback=7):
        X, y = [], []
        values = data["values"].values
        for i in range(len(values) - lookback):
            X.append(values[i : i + lookback])
            y.append(values[i + lookback])
        return torch.FloatTensor(X), torch.FloatTensor(y)

    X_train, y_train = prepare_data(df.iloc[:-forecast_horizon])
    X_test, y_test = prepare_data(df.iloc[-(forecast_horizon + 7) :])

    # Define BNN model
    class TimeSeriesBNN(PyroModule):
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
                obs = pyro.sample("obs", dist.Normal(mu, sigma), obs=y)
            return mu

    # Train the BNN model
    model = TimeSeriesBNN()
    guide = AutoDiagonalNormal(model)
    adam = Adam({"lr": 0.01})
    svi = SVI(model, guide, adam, loss=Trace_ELBO())

    num_epochs = 1000
    for epoch in trange(num_epochs):
        svi.step(X_train, y_train)

    # Predict using the BNN model
    def predict_bnn(model, guide, X_input, n_samples=100):
        predictive = pyro.infer.Predictive(model, guide=guide, num_samples=n_samples)
        samples = predictive(X_input)
        preds = samples["obs"].detach().numpy()
        mean_pred = preds.mean(axis=0)
        std_pred = preds.std(axis=0)
        return mean_pred, std_pred

    mean_pred, std_pred = predict_bnn(model, guide, X_test)

    # Forecast index for the last 25 points
    forecast_index = df.index[-forecast_horizon:]

    # Use modular visualization
    plot_forecast(
        df,
        forecast_index,
        mean_pred,
        mean_pred - 1.96 * std_pred,
        mean_pred + 1.96 * std_pred,
        model_name="BNN",
    )

    return mean_pred


# --- code cell ---


# === Modular Visualization Function ===
def plot_forecast(
    df, forecast_index, forecast_mean, forecast_lower, forecast_upper, model_name
):
    """
    Plots the historical data, forecast, and confidence intervals for the last 25 points.

    Parameters:
    - df: DataFrame containing the historical data
    - forecast_index: Index for the forecasted values
    - forecast_mean: Forecasted mean values
    - forecast_lower: Lower bound of the confidence interval
    - forecast_upper: Upper bound of the confidence interval
    - model_name: Name of the model for the title and filename
    """
    # Plot all historical data
    plt.figure(figsize=(15, 8))
    plt.plot(df.index, df["values"], label="Actual", color="blue")

    # Plot the forecast for the last 25 points
    plt.plot(
        forecast_index, forecast_mean, label="Forecast", color="red", linestyle="--"
    )
    plt.fill_between(
        forecast_index,
        forecast_lower,
        forecast_upper,
        color="red",
        alpha=0.2,
        label="95% Confidence Interval",
    )

    # Add dashed vertical line where holdout set begins
    holdout_start = df.index[-len(forecast_index)]
    plt.axvline(x=holdout_start, color="black", linestyle="--", label="Holdout Start")

    # Customizations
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


# --- code cell ---


# === Simplified BDLM with Confidence Interval ===
def bayesian_bdlm(df, forecast_horizon=25):
    train = df.iloc[:-forecast_horizon]

    # Fit BDLM model
    with pm.Model() as model:
        sigma = pm.HalfNormal("sigma", sigma=1)
        trend_sigma = pm.HalfNormal("trend_sigma", sigma=0.1)
        seasonal_sigma = pm.HalfNormal("seasonal_sigma", sigma=0.1)

        trend = pm.GaussianRandomWalk("trend", sigma=trend_sigma, shape=len(train))

        period = 24
        seasonal = pm.Normal("seasonal", mu=0, sigma=seasonal_sigma, shape=period)

        idx = np.arange(len(train)) % period
        mu = trend + seasonal[idx]

        y = pm.Normal("y", mu=mu, sigma=sigma, observed=train["values"])

        trace = pm.sample(2000, tune=1000, return_inferencedata=False)

    # Forecasting
    trend_pred = np.mean(trace["trend"], axis=0)
    seasonal_pred = np.mean(trace["seasonal"], axis=0)
    predictions = trend_pred + seasonal_pred[idx]

    # Calculate 95% credible intervals
    lower_bound = np.percentile(trace["trend"], 2.5, axis=0) + seasonal_pred[idx]
    upper_bound = np.percentile(trace["trend"], 97.5, axis=0) + seasonal_pred[idx]

    # Forecast index for the last 25 points
    forecast_index = df.index[-forecast_horizon:]

    # Use modular visualization
    plot_forecast(
        df,
        forecast_index,
        predictions[-forecast_horizon:],
        lower_bound[-forecast_horizon:],
        upper_bound[-forecast_horizon:],
        model_name="BDLM",
    )

    return predictions[-forecast_horizon:]


# --- code cell ---


# === Simplified Bayesian ARIMA ===
def bayesian_arima(df, forecast_horizon=25):
    train = df["values"].iloc[:-forecast_horizon].values

    # Train ARIMA on the training set
    arima = pmd.auto_arima(
        train,
        start_p=0,
        start_q=0,
        max_p=3,
        max_q=3,
        start_P=0,
        start_Q=0,
        max_P=2,
        max_Q=2,
        m=24,
        seasonal=True,
        d=None,
        D=1,
        test="adf",
        trace=True,
        error_action="ignore",
        suppress_warnings=True,
        stepwise=True,
    )

    # Forecast the last 25 points
    barima_forecast, conf_int = arima.predict(
        n_periods=forecast_horizon, return_conf_int=True
    )
    forecast_index = df.index[-forecast_horizon:]

    # Use modular visualization
    plot_forecast(
        df,
        forecast_index,
        barima_forecast,
        conf_int[:, 0],
        conf_int[:, 1],
        model_name="Bayesian ARIMA",
    )

    return barima_forecast


# --- duplicate code cell omitted (identical to earlier cell) ---


# --- duplicate code cell omitted (identical to earlier cell) ---


# --- duplicate code cell omitted (identical to earlier cell) ---


# --- code cell ---

bayesian_sts(df)


# --- duplicate code cell omitted (identical to earlier cell) ---
