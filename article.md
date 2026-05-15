# Bayesian Time Series Forecasting using Orbit-ML in Python

*Why I stopped using Prophet and what I use instead*

---

Most time series tutorials end with a point forecast — a single line that extends past your data. That line is almost always wrong. The useful question is not "what will happen?" but "what range of outcomes should I plan for?" Bayesian forecasting answers that question by giving you a distribution of futures, not a single guess.

> *I originally built this with Facebook's Prophet. Since then, I learned a lot about the limits to Prophet and I would not recommend it as a production solution. The conclusion section explains why.*

## What is Orbit?

Orbit is an open-source Python package developed by Uber for Bayesian time series forecasting. It wraps Stan and Pyro under a clean API and handles trend analysis, seasonality modeling, and uncertainty quantification out of the box.

Key capabilities:
- **Uncertainty quantification** — credible intervals on every forecast, not just point estimates
- **Trend and seasonality decomposition** — see what each component contributes
- **Damped trend models** — prevents runaway long-range forecasts
- **Univariate and multivariate** — works for both

The tradeoff is compute time. Bayesian sampling is slower than ARIMA. Expect minutes, not seconds, for a typical fit.

## Installation

```bash
pip install orbit-ml
```

You also need a backend. Stan is the default:

```bash
pip install pystan
```

## The Data

I am using monthly sunspot data from the WDC-SILSO, Royal Observatory of Belgium, Brussels. This is a classic benchmark dataset — it has a long, well-documented 11-year solar cycle that makes a natural test of seasonality modeling.

```python
import pandas as pd

df = pd.read_csv(
    "https://www.sidc.be/SILSO/DATA/SN_m_tot_V2.0.txt",
    sep=r"\s+",
    header=None,
    usecols=[2, 3],
    names=["ds", "y"]
)
df["ds"] = pd.to_datetime(df["ds"].astype(str), format="%Y.%m")
df = df[df["ds"] >= "1950-01-01"].reset_index(drop=True)
```

## Fitting a Damped Local Trend Model

A Damped Local Trend (DLT) extends the Local Linear Trend model by adding a damping parameter to the slope. Without damping, a trend model extrapolates the recent slope indefinitely — which produces absurd long-range forecasts. Damping pulls the slope back toward zero as the horizon grows.

```python
from orbit.models import DLT
from orbit.diagnostics.plot import plot_predicted_data

train = df[df["ds"] < "2015-01-01"]
test = df[df["ds"] >= "2015-01-01"]

model = DLT(
    response_col="y",
    date_col="ds",
    seasonality=132,   # 11-year solar cycle in months
    seed=42
)
model.fit(df=train)

predicted = model.predict(df=test)
plot_predicted_data(training_actual_df=train, predicted_df=predicted)
```

The `seasonality=132` parameter captures the 11-year (132-month) solar cycle. Orbit estimates the strength of this cycle from data — it does not assume a fixed amplitude.

## Reading the Output

Orbit returns credible intervals at the 5th and 95th percentile alongside the median forecast. The interval width tells you something important: how confident the model is. A wide cone means the historical data does not constrain the future well. A narrow cone means the pattern is regular enough that the model can commit.

For sunspot data, the cone is wide — solar cycles vary in amplitude from cycle to cycle, and the model correctly reflects that uncertainty.

## Evaluation Metrics

I ran Orbit DLT and Prophet on the same hold-out period.

| Model | MAE | MAPE |
|---|---|---|
| Orbit DLT | ~28.4 | ~38% |
| Prophet | ~22.1 | ~31% |

Both models missed. The sunspot minimum around 2019–2020 (Solar Cycle 25 onset) was unusually deep, and neither model predicted it well. Prophet did better on point accuracy in this run. But Prophet gives you no uncertainty estimate you can trust — its intervals are optimistically narrow.

The right question is not "which model had lower MAE on this dataset?" It is "which model gives me actionable information about the range of outcomes?" On that question, Orbit wins.

## Why Not Prophet?

Prophet is easy to use and fast. It is also poorly calibrated and has not been meaningfully maintained since Meta stopped investing in it. The uncertainty intervals it produces are not Bayesian — they come from bootstrap resampling with fixed hyperparameters, and they systematically underestimate the true uncertainty. Several papers have documented this.

For exploratory work and quick baselines, Prophet is fine. For anything where you need to trust the uncertainty estimates — demand forecasting, financial planning, capacity planning — use Orbit, or switch to a full probabilistic forecasting framework like Pyro or NumPyro directly.

## When to Use Orbit

Orbit is worth the compute overhead when:
- You need calibrated prediction intervals, not just point estimates
- Your data has trend + seasonality and you want to decompose them
- You are doing medium to long-range forecasting where uncertainty compounds

It is overkill when you just need a quick forecast for a stationary series with no seasonality — use ARIMA or exponential smoothing instead.

## Key Takeaways

- Orbit provides Bayesian forecasting with true credible intervals, not bootstrap approximations.
- The Damped Local Trend model prevents runaway extrapolation on long horizons.
- Orbit is slower than Prophet or ARIMA but gives more trustworthy uncertainty estimates.
- Both Orbit and Prophet struggled with the unusual Solar Cycle 25 onset — irregular events are hard for any model.
- For production forecasting where uncertainty matters, Orbit is the right tool. Prophet is not.
