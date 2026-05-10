import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
from dataclasses import dataclass
from sklearn.model_selection import TimeSeriesSplit
from sklearn.metrics import mean_absolute_error

import logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)
# Prophet / Orbit
from prophet import Prophet
import cmdstanpy
from orbit.models import DLT
from orbit.diagnostics.metrics import smape

np.random.seed(42)
plt.rcParams.update(
    {
        "font.family": "serif",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.linewidth": 0.8,
    }
)


def save_fig(path: str):
    plt.tight_layout()
    plt.savefig(path, bbox_inches="tight")
    plt.close()


@dataclass
class Config:
    csv_path: str = "2001-2025 Net_generation_United_States_all_sectors_monthly.csv"
    freq: str = "MS"
    horizon: int = 12
    n_splits: int = 5


def ensure_cmdstan():
    try:
        path = cmdstanpy.cmdstan_path()
        if path is None:
            raise RuntimeError("CmdStan not installed")
    except Exception:
        # This will download and compile CmdStan (~1GB) on first run
        cmdstanpy.install_cmdstan()


def load_df(cfg: Config) -> pd.DataFrame:
    p = Path(cfg.csv_path)
    if not p.exists():
        raise FileNotFoundError("EIA CSV not found")
    df = pd.read_csv(p, header=None, usecols=[0, 1], names=["date", "value"], sep=",")
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    df["value"] = pd.to_numeric(df["value"], errors="coerce")
    df = df.dropna().sort_values("date").reset_index(drop=True)
    return df


def rolling_origin_prophet(df: pd.DataFrame, cfg: Config):
    tscv = TimeSeriesSplit(n_splits=cfg.n_splits)
    idx = np.arange(len(df))
    maes = []
    last_true, last_pred = None, None
    for tr, te in tscv.split(idx):
        end = tr[-1]
        df_tr = (
            df.loc[:end, ["date", "value"]]
            .rename(columns={"date": "ds", "value": "y"})
            .copy()
        )
        df_te = df.loc[end + 1 :, ["date", "value"]].copy()
        df_te = df_te.iloc[: cfg.horizon]
        m = Prophet(
            seasonality_mode="additive",
            yearly_seasonality=True,
            weekly_seasonality=False,
            daily_seasonality=False,
        )
        m.fit(df_tr)
        future = pd.DataFrame({"ds": df_te["date"].values})
        fcst = m.predict(future)
        yhat = fcst["yhat"].values
        mae = mean_absolute_error(df_te["value"].values, yhat)
        maes.append(mae)
        last_true = df_te.set_index("date")["value"]
        last_pred = pd.Series(yhat, index=df_te["date"])
    return np.mean(maes), (last_true, last_pred)


def rolling_origin_orbit(df: pd.DataFrame, cfg: Config):
    tscv = TimeSeriesSplit(n_splits=cfg.n_splits)
    idx = np.arange(len(df))
    maes = []
    last_true, last_pred = None, None
    for tr, te in tscv.split(idx):
        end = tr[-1]
        df_tr = df.loc[:end, ["date", "value"]].copy()
        df_te = df.loc[end + 1 :, ["date", "value"]].copy()
        df_te = df_te.iloc[: cfg.horizon]
        # Orbit DLT
        dlt = DLT(
            date_col="date", response_col="value", seasonality=12, estimator="stan-map"
        )
        dlt.fit(df_tr)
        # Forecast on exact future dates
        fcst = dlt.predict(df=df_te)
        yhat = fcst["prediction"].values
        mae = mean_absolute_error(df_te["value"].values, yhat)
        maes.append(mae)
        last_true = df_te.set_index("date")["value"]
        last_pred = pd.Series(yhat, index=df_te["date"])
    return np.mean(maes), (last_true, last_pred)


def main(plot: bool = False):
    cfg = Config()
    ensure_cmdstan()
    df = load_df(cfg)

    results = {}
    preds = {}

    p_mae, (p_true, p_pred) = rolling_origin_prophet(df, cfg)
    results["Prophet mean MAE"] = p_mae
    preds["Prophet"] = (p_true, p_pred)

    o_mae, (o_true, o_pred) = rolling_origin_orbit(df, cfg)
    results["Orbit DLT mean MAE"] = o_mae
    preds["Orbit DLT"] = (o_true, o_pred)

    logger.info("\n".join(f"{k}: {v}" for k, v in results.items()))

    if plot:
        plt.figure(figsize=(9, 4))
        plt.plot(df["date"], df["value"], label="history", alpha=0.6)
        for name, (yt, yp) in preds.items():
            plt.plot(yp.index, yp.values, label=f"{name} last fold")
        plt.legend()
        save_fig("eia_orbit_prophet_last_fold.png")


if __name__ == "__main__":
    main()
