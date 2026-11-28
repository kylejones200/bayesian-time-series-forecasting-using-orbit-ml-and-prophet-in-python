"""Orbit for Bayesian Time Series Forecasting in Python.

Run with a normal Python interpreter. Install orbit-ml first: pip install orbit-ml
"""

import pandas as pd
from orbit.diagnostics.metrics import rmse, smape
from orbit.diagnostics.plot import plot_predicted_data
from orbit.models import DLT, KTR
from orbit.utils.dataset import load_iclaims
from pathlib import Path
import matplotlib.pyplot as plt

plt.style.use(Path(__file__).with_name("article.mplstyle"))


def main():
    # Load sample data
    data = load_iclaims()
    data["week"] = pd.to_datetime(data["week"])
    data = data.rename(columns={"week": "date", "claims": "value"})
    print(data.head())
    # Initialize the DLT model
    model = DLT(
        response_col="value",
        date_col="date",
        seasonality=52,  # Weekly seasonality
    )
    # Fit the model
    model.fit(train_df=data)
    # Predict future values
    predictions = model.predict(df=data)
    # Plot the predicted data
    plot_predicted_data(
        data, predictions, date_col="date", actual_col="value", pred_col="prediction"
    )
    # Extract prediction intervals
    print(predictions[["prediction", "prediction_5", "prediction_95"]].head())
    # Initialize a model with custom parameters
    model = DLT(
        response_col="value",
        date_col="date",
        seasonality=52,
        damped=True,  # Damped trend
    )
    model.fit(train_df=data)
    # Use Kernel Trend Regression (KTR) with custom priors
    model = KTR(
        response_col="value",
        date_col="date",
        seasonality=52,
        level_knot_prior=0.5,
    )
    model.fit(train_df=data)
    # Calculate SMAPE and RMSE
    true_values = data["value"]
    predicted_values = predictions["prediction"]
    print("SMAPE:", smape(true_values, predicted_values))
    print("RMSE:", rmse(true_values, predicted_values))
    # Add external regressors (e.g., economic indicators)
    data["recession"] = [
        1 if x % 12 < 3 else 0 for x in range(len(data))
    ]  # Simulated example
    # Initialize the model with regressors
    model = DLT(
        response_col="value",
        date_col="date",
        seasonality=52,
        regressor_col=["recession"],
    )
    model.fit(train_df=data)


if __name__ == "__main__":
    main()
