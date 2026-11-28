# Bayesian Forecasting with Orbit-ML and Prophet

This project demonstrates Bayesian forecasting techniques using Orbit-ML and Prophet.

## Business context

Most time series tutorials end with a point forecast — a single line that extends past your data. That line is almost always wrong. The useful question is not "what will happen?" but "what range of outcomes should I plan for?" Bayesian forecasting answers that question by giving you a distribution of futures, not a single guess.

> *I originally built this with Facebook's Prophet. Since then, I learned a lot about the limits to Prophet and I would not recommend it as a production solution. The conclusion section explains why.*

## How to run

Install the locked environment, then run any of the article scripts:

```bash
uv sync
uv run python orbit_forecasting_demo.py
```

| Script | What it shows |
|---|---|
| `orbit_forecasting_demo.py` | Orbit DLT and KTR on the iClaims dataset bundled with orbit-ml |
| `orbit-ml.py`, `Orbit for Bayesian Time Series Forecasting in Python.py` | Orbit DLT/KTR forecasts on iClaims |
| `Orbit for Time Series.py` | Orbit and Prophet on iClaims and monthly sunspot data (`SN_m_tot_V2.0.csv`, `monthly-sunspots.csv`) |
| `Bayesian Time Series example.py` | PyMC Bayesian random walk with an ARIMA benchmark |
| `ercot_bayesian.py` | Bayesian forecast of ERCOT load (`ercot_load_data.csv`) |
| `prophet_klm_passengers.py` | KLM passenger series (`klm.csv`) with fbARIMA |
| `prophet for DCA.py` | Hyperbolic decline-curve fit alongside fbARIMA |
| `2025-01-31_…-181077b3b388.py` | Code from the article as published |

The notebooks (`*.ipynb`) are the interactive versions of the same scripts. Plots use the shared
matplotlib style in `article.mplstyle`. Scripts that read a CSV expect it in the working directory.

## Bayesian Forecasting

### Orbit-ML
- Bayesian structural time series
- Probabilistic forecasts
- Automatic seasonality detection
- Uncertainty quantification

### Prophet
- Additive time series model
- Handles holidays and events
- Robust to missing data
- Fast and scalable

## Caveats

- Full implementations require orbit-ml and prophet packages.
- Model performance depends on data characteristics.

## Disclaimer

Educational/demo code only. Not financial, safety, or engineering advice. Use at your own risk. Verify results independently before any production or operational use.

## License

MIT — see [LICENSE](LICENSE).