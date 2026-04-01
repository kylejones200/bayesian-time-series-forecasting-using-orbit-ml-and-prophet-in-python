# Bayesian Time Series Forecasting using Orbit-ML and Prophet in Python

Orbit is an open-source Python package developed by Uber for Bayesian
time series forecasting. It is designed to handle real-world...

::::::::### Bayesian Time Series Forecasting using Orbit-ML and Prophet in Python 

**Orbit** is an open-source Python package developed by Uber for
Bayesian time series forecasting. It is designed to handle real-world
forecasting scenarios with features like trend analysis, seasonality
modeling, and uncertainty quantification. Orbit supports models like the
Bayesian Structural Time Series (BSTS) and Generalized Additive Models
(GAM), making it versatile for a variety of time series problems.

> *I originally built this with Facebook's Prophet. Since then, I
> learned a lot about the limits to Prophet and I would not recommend it
> as a solution anymore.*

Orbit provides a Bayesian approach to time series forecasting that has
built in support for Uncertainty Quantification and Trend and
Seasonality Decomposition. It works with univariate and multivariate
time series. and the API is simple to use.

Like all Bayesian approaches, it is computationally intensive. So expect
it to take longer to get your forecasts than ARIMA.

You can install Orbit using pip:


I'm using the sunspot data inspired by Jason Brownlee. I am using
updated data from [WDC-SILSO, Royal Observatory of Belgium,
Brussels.](https://www.sidc.be/SILSO/datafiles)


I created a Damped Local Trend (DLT). This extends Local Linear Trend
(LLT) by introducing damping for long-term trends.

The seasonality is 12 since this is monthly data.

Orbit provides credible intervals for each prediction, allowing you to
assess the uncertainty of your forecasts.


### Evaluation Metrics
I ran Orbit and Prophet on the same data.



Clearly both models missed. Prophet did better. The cone of uncertainty
for the Orbit model is huge.

We should spend some more time tuning these before moving to prod with
these.
::::Orbit is a Bayesian forecasting library that is useful when
understanding prediction uncertainty is important, such as demand
forecasting, financial planning, and policy impact analysis. While Orbit
requires more computational resources than simpler forecasting methods,
its Bayesian framework and feature set make it an good choice when you
are focused on quantifying uncertainty.
::::Update (2025--11--04) I reran this analsyis using a different dataset
about US Energy Generation. I included Prophet but I don't recommend
using Prophet.
