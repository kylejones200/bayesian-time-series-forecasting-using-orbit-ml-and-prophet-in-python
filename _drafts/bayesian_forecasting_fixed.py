import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import signalplot
import statsmodels.api as sm
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import TimeSeriesSplit

logging.basicConfig(
    level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)
np.random.seed(42)

signalplot.apply(font_family="serif")


@dataclass
class Config:
    csv_path: str = "bayesian_series.csv"  # expected: date, value
    time_col: str = "date"
    value_col: str = "value"
    freq: str = "M"
    horizon: int = 12
    n_splits: int = 5


def load_series(cfg: Config) -> pd.Series:
    p = Path(cfg.csv_path)
    if not p.exists():
        raise FileNotFoundError(
            "bayesian_series.csv not found. See DATA_Bayesian_Forecasting.md for required columns."
        )
    df = pd.read_csv(p)
    df[cfg.time_col] = pd.to_datetime(df[cfg.time_col])
    s = (
        df.sort_values(cfg.time_col)
        .set_index(cfg.time_col)[cfg.value_col]
        .asfreq(cfg.freq)
    )
    return s


def rolling_origin_eval(series: pd.Series, horizon: int, n_splits: int):
    tscv = TimeSeriesSplit(n_splits=n_splits)
    idx = np.arange(len(series))
    ets_metrics, arima_metrics = [], []
    last_plot = None
    for fold, (tr, te) in enumerate(tscv.split(idx), start=1):
        y_tr = series.iloc[tr]
        y_te = series.iloc[te][:horizon]
        if len(y_te) == 0:
            continue
        # ETS (Exponential Smoothing) on train only
        ets = sm.tsa.ExponentialSmoothing(
            y_tr,
            trend="add",
            seasonal="add",
            seasonal_periods=12,
            initialization_method="estimated",
        ).fit()
        ets_fore = ets.forecast(len(y_te))
        ets_mae = mean_absolute_error(y_te, ets_fore)
        ets_metrics.append({"fold": fold, "mae": float(ets_mae)})
        # SARIMAX on train only
        arima = sm.tsa.statespace.SARIMAX(
            y_tr,
            order=(1, 1, 1),
            seasonal_order=(0, 1, 1, 12),
            enforce_stationarity=False,
            enforce_invertibility=False,
        ).fit(disp=False)
        arima_fore = arima.forecast(len(y_te))
        arima_mae = mean_absolute_error(y_te, arima_fore)
        arima_metrics.append({"fold": fold, "mae": float(arima_mae)})
        last_plot = (
            y_tr.index,
            y_tr.values,
            y_te.index,
            y_te.values,
            ets_fore.values,
            arima_fore.values,
        )
    return ets_metrics, arima_metrics, last_plot


def main(plot: bool = False):
    cfg = Config()
    s = load_series(cfg)
    ets_metrics, arima_metrics, last = rolling_origin_eval(
        s, horizon=cfg.horizon, n_splits=cfg.n_splits
    )
    logger.info("ETS mean MAE:", float(np.mean([m["mae"] for m in ets_metrics])))
    logger.info("SARIMAX mean MAE:", float(np.mean([m["mae"] for m in arima_metrics])))
    if last:
        tr_idx, tr_vals, te_idx, te_vals, ets_vals, arima_vals = last
    if plot:
        plt.figure(figsize=(9, 4))
        plt.plot(tr_idx, tr_vals, label="Train")
        plt.plot(te_idx, te_vals, label="Test")
        plt.plot(te_idx, ets_vals, label="ETS Forecast", linestyle="--")
        plt.plot(te_idx, arima_vals, label="SARIMAX Forecast", linestyle=":")
        plt.legend()
        plt.title("Rolling-Origin Comparison (last fold)")
        plt.xlabel("Time")
        plt.ylabel("Value")
        signalplot.save("bayesian_like_last_fold.png")


if __name__ == "__main__":
    main()
