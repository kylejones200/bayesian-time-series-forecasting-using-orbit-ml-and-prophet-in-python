# Bayesian Forecasting with Orbit-ML and Prophet

This project demonstrates Bayesian forecasting techniques using Orbit-ML and Prophet.

## Business context

Most time series tutorials end with a point forecast — a single line that extends past your data. That line is almost always wrong. The useful question is not "what will happen?" but "what range of outcomes should I plan for?" Bayesian forecasting answers that question by giving you a distribution of futures, not a single guess.

> *I originally built this with Facebook's Prophet. Since then, I learned a lot about the limits to Prophet and I would not recommend it as a production solution. The conclusion section explains why.*

## Project Structure

```
.
├── README.md           # This file
├── main.py            # Main entry point
├── config.yaml        # Configuration file
├── requirements.txt   # Python dependencies
├── src/               # Core functions
│   ├── core.py        # Forecasting functions
│   └── plotting.py    # Tufte-style plotting utilities
├── tests/             # Unit tests
├── data/              # Data files
└── images/            # Generated plots and figures
```

## Configuration

Edit `config.yaml` to customize:
- Data source or synthetic generation
- Forecast horizon
- Model selection (Orbit, Prophet)
- Output settings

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

- By default, generates synthetic time series data.
- Full implementations require orbit-ml and prophet packages.
- Model performance depends on data characteristics.

## Disclaimer

Educational/demo code only. Not financial, safety, or engineering advice. Use at your own risk. Verify results independently before any production or operational use.

## License

MIT — see [LICENSE](LICENSE).