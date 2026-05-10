# Description: Short example for Bayesian Time Series Forecasting using Orbit ML and Prophet in Python.



from data_io import read_csv
from dataclasses import dataclass
from orbit.diagnostics.metrics import smape
from orbit.diagnostics.plot import plot_predicted_data
from orbit.models import DLT
from orbit.utils.dataset import load_iclaims
from pathlib import Path
from prophet import Prophet
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import TimeSeriesSplit
import cmdstanpy
import logging
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)




# Define RMSE function
def rmse(actual, predicted):
    return np.sqrt(np.mean((actual - predicted) ** 2))

# Load sample data
data = read_csv("SN_m_tot_V2.0.csv")
data["Month"] = pd.to_datetime(data["Month"])

# Create separate dataframes for Orbit and Prophet with correct column names
orbit_data = data.copy()
prophet_data = data.copy()

# Rename columns for Orbit
orbit_data = orbit_data.rename(columns={
    "Month": "date",
    "Sunspot": "response"  # Changed from "value" to "response"
})

# Rename columns for Prophet
prophet_data = prophet_data.rename(columns={
    "Month": "ds",
    "Sunspot": "y"
})

# Split the data
train_size = len(data) - 48

# Orbit train/test split
orbit_train = orbit_data.iloc[:train_size]
orbit_test = orbit_data.iloc[train_size:]

# Prophet train/test split
prophet_train = prophet_data.iloc[:train_size]
prophet_test = prophet_data.iloc[train_size:]

# --- Orbit Model ---
model_orbit = DLT(
    response_col="response",  
    date_col="date",
    seasonality=12,
)

# Fit Orbit model
model_orbit.fit(df=orbit_train)
predictions_orbit = model_orbit.predict(df=orbit_data)

# --- Prophet Model ---
# Initialize and fit Prophet model
model_prophet = Prophet(yearly_seasonality=True)
model_prophet.fit(prophet_train)

# Make predictions with Prophet
future = prophet_data[['ds']]
predictions_prophet = model_prophet.predict(future)

# Create subplot for both models
fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(15, 12))

# Plot Orbit results
ax1.plot(orbit_data['date'], orbit_data['response'], label='Actual', alpha=0.5)
ax1.plot(predictions_orbit['date'], predictions_orbit['prediction'], label='Predicted', color='red')
ax1.fill_between(predictions_orbit['date'], 
                predictions_orbit['prediction_5'], 
                predictions_orbit['prediction_95'], 
                color='red', 
                alpha=0.1)
ax1.axvline(x=orbit_train['date'].iloc[-1], color='black', linestyle='--', label='Train/Test Split')
ax1.legend()
ax1.set_title('Orbit Model Forecast')

# Plot Prophet results
ax2.plot(prophet_data['ds'], prophet_data['y'], label='Actual', alpha=0.5)
ax2.plot(predictions_prophet['ds'], predictions_prophet['yhat'], label='Predicted', color='green')
ax2.fill_between(predictions_prophet['ds'],
                predictions_prophet['yhat_lower'],
                predictions_prophet['yhat_upper'],
                color='green',
                alpha=0.1)
ax2.axvline(x=prophet_train['ds'].iloc[-1], color='black', linestyle='--', label='Train/Test Split')
ax2.legend()
ax2.set_title('Prophet Model Forecast')

plt.tight_layout()
plt.savefig("timeseries_comparison.png")
plt.show()

# Calculate metrics for test set - Orbit
test_predictions_orbit = predictions_orbit.iloc[train_size:]
test_actual = orbit_test['response']

logger.info("\nOrbit Test Set Metrics:")
logger.info("SMAPE:", smape(test_actual, test_predictions_orbit['prediction']))
logger.info("RMSE:", rmse(test_actual, test_predictions_orbit['prediction']))

# Calculate metrics for test set - Prophet
test_predictions_prophet = predictions_prophet.iloc[train_size:]
logger.info("\nProphet Test Set Metrics:")
logger.info("SMAPE:", smape(test_actual, test_predictions_prophet['yhat']))
logger.info("RMSE:", rmse(test_actual, test_predictions_prophet['yhat']))

# Show prediction intervals for both models
logger.info("\nOrbit Prediction Intervals:")
logger.info(predictions_orbit[["prediction", "prediction_5", "prediction_95"]].head())

logger.info("\nProphet Prediction Intervals:")
logger.info(predictions_prophet[["yhat", "yhat_lower", "yhat_upper"]].head())

# Extract prediction intervals
predictions[["prediction", "prediction_5", "prediction_95"]].head()

# Orbit Test Set Metrics:
# SMAPE: 1.2577330909302515
# RMSE: 99.90859640412387

# Prophet Test Set Metrics:
# SMAPE: 0.6695273556170346
# RMSE: 64.91185978677316


# Prophet / Orbit

np.random.seed(42)
plt.rcParams.update({
    'axes.grid': False,'font.family': 'serif','axes.spines.top': False,'axes.spines.right': False,'axes.linewidth': 0.8})

def save_fig(path: str):
    plt.tight_layout(); plt.savefig(path, bbox_inches='tight'); plt.close()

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
    df = read_csv(p, header=None, usecols=[0,1], names=["date","value"], sep=",")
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
        df_tr = df.loc[:end, ["date","value"]].rename(columns={"date":"ds","value":"y"}).copy()
        df_te = df.loc[end+1:, ["date","value"]].copy()
        df_te = df_te.iloc[:cfg.horizon]
        m = Prophet(seasonality_mode='additive', yearly_seasonality=True, weekly_seasonality=False, daily_seasonality=False)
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
        df_tr = df.loc[:end, ["date","value"]].copy()
        df_te = df.loc[end+1:, ["date","value"]].copy()
        df_te = df_te.iloc[:cfg.horizon]
        # Orbit DLT
        dlt = DLT(date_col='date', response_col='value', seasonality=12, estimator='stan-map')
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
    results['Prophet mean MAE'] = p_mae; preds['Prophet'] = (p_true, p_pred)

    o_mae, (o_true, o_pred) = rolling_origin_orbit(df, cfg)
    results['Orbit DLT mean MAE'] = o_mae; preds['Orbit DLT'] = (o_true, o_pred)

    logger.info("\n".join(f"{k}: {v}" for k,v in results.items()))

    if plot:
        plt.figure(figsize=(9,4))
        plt.plot(df['date'], df['value'], label='history', alpha=0.6)
        for name,(yt,yp) in preds.items():
            plt.plot(yp.index, yp.values, label=f"{name} last fold")
        plt.legend()
        save_fig("eia_orbit_prophet_last_fold.png")

if __name__ == "__main__":
    main()
