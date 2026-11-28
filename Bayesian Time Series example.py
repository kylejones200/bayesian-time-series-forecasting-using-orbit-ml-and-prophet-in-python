"""Generated from Jupyter notebook: Bayesian Time Series example

Magics and shell lines are commented out. Run with a normal Python interpreter."""

import arviz as az
import matplotlib.pyplot as plt
import numpy as np
import pmdarima as pmd
import pymc as pm
from pmdarima import model_selection
from pathlib import Path

plt.style.use(Path(__file__).with_name("article.mplstyle"))


def simulate_time_series(n=200, seed=42):
    """Linear trend with Gaussian noise."""
    rng = np.random.default_rng(seed)
    x = np.arange(n)
    y = 5 + 0.5 * x + rng.normal(0, 2, n)
    return x, y


def plot_observed_data(x, y, output_path="observed_data.png"):
    plt.figure(figsize=(10, 6))
    plt.plot(x, y, label="Observed Data")
    plt.xlabel("Time")
    plt.ylabel("Value")
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_path)
    plt.show()


def fit_bayesian_random_walk(y):
    """Fit a Gaussian random walk with Normal likelihood; return model and trace."""
    n = len(y)
    with pm.Model() as model:
        pm.Normal("phi", mu=0, sigma=1)  # AR coefficient (prior; unused in GRW spec)
        sigma = pm.HalfNormal("sigma", sigma=1)
        init_dist = pm.Normal.dist(0, 10)
        y_obs = pm.GaussianRandomWalk(
            "y_obs", sigma=sigma, init_dist=init_dist, shape=n
        )
        pm.Normal("y_like", mu=y_obs, sigma=sigma, observed=y)
        trace = pm.sample(1000, tune=1000, return_inferencedata=True, cores=1)
    return model, trace


def plot_model_trace(trace, output_path="bayesian.png"):
    az.plot_trace(trace)
    plt.tight_layout()
    plt.savefig(output_path)
    plt.show()


def sample_posterior_predictive(model, trace):
    with model:
        return pm.sample_posterior_predictive(trace)


def prepare_posterior_samples(posterior_predictive, var_name="y_like"):
    """Extract posterior predictive draws as (num_samples, num_time_points)."""
    posterior_samples = posterior_predictive.posterior_predictive[var_name].values
    print(f"Original shape of posterior_samples: {posterior_samples.shape}")
    posterior_samples = posterior_samples.squeeze()
    print(f"Shape after squeeze: {posterior_samples.shape}")
    if posterior_samples.ndim > 2:
        posterior_samples = posterior_samples[:, 0, :]
        print(f"Shape after indexing: {posterior_samples.shape}")

    return posterior_samples


def summarize_posterior(posterior_samples):
    posterior_mean = posterior_samples.mean(axis=0)
    lower_bound = np.percentile(posterior_samples, 2.5, axis=0)
    upper_bound = np.percentile(posterior_samples, 97.5, axis=0)
    return posterior_mean, lower_bound, upper_bound


def plot_posterior_forecast(
    x, y, posterior_mean, lower_bound, upper_bound, output_path="observed_predicted.png"
):
    print(f"x shape: {x.shape}, posterior_mean shape: {posterior_mean.shape}")
    plt.figure(figsize=(10, 6))
    plt.plot(x, y, label="Observed Data")
    plt.plot(x, posterior_mean, label="Posterior Mean", color="r")
    plt.fill_between(
        x, lower_bound, upper_bound, color="r", alpha=0.3, label="95% Credible Interval"
    )
    plt.xlabel("Time")
    plt.ylabel("Value")
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_path)
    plt.show()


def mean_absolute_percentage_error(actual, predicted):
    return np.mean(np.abs((actual - predicted) / actual)) * 100


def run_arima_benchmark(y, train_size=150, output_path="pdmarima.png"):
    train, test = model_selection.train_test_split(y, train_size=train_size)
    arima = pmd.auto_arima(
        train,
        error_action="ignore",
        trace=True,
        suppress_warnings=True,
        seasonal=False,
        maxiter=5,
    )
    forecasts = arima.predict(n_periods=test.shape[0])
    mape = mean_absolute_percentage_error(test, forecasts)
    print(f"Mean Absolute Percentage Error (MAPE): {mape:.2f}%")
    x_test = np.arange(test.shape[0])
    plt.figure(figsize=(10, 6))
    plt.plot(x_test, test, color="red", label="Actual")
    plt.plot(x_test, forecasts, color="blue", label="Forecast")
    plt.title("Actual Test Samples vs. Forecasts")
    plt.xlabel("Time Index")
    plt.ylabel("Value")
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_path)
    plt.show()


def main():
    x, y = simulate_time_series()
    plot_observed_data(x, y)
    model, trace = fit_bayesian_random_walk(y)
    plot_model_trace(trace)
    posterior_predictive = sample_posterior_predictive(model, trace)
    posterior_samples = prepare_posterior_samples(posterior_predictive)
    posterior_mean, lower_bound, upper_bound = summarize_posterior(posterior_samples)
    plot_posterior_forecast(x, y, posterior_mean, lower_bound, upper_bound)
    mape = mean_absolute_percentage_error(y, posterior_mean)
    print(f"Mean Absolute Percentage Error (MAPE): {mape:.2f}%")
    run_arima_benchmark(y)


if __name__ == "__main__":
    main()
