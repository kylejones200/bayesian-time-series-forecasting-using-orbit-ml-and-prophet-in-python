"""Generated from Jupyter notebook: Orbit for Time Series

Magics and shell lines are commented out. Run with a normal Python interpreter."""


# --- code cell ---

import matplotlib.pyplot as plt
import pandas as pd
from orbit.diagnostics.plot import plot_predicted_data
from orbit.models import DLT
from orbit.utils.dataset import load_iclaims

# Load sample data
data = load_iclaims()
data["week"] = pd.to_datetime(data["week"])
data = data.rename(columns={"week": "date", "claims": "value"})

# Split the data into train and test sets (using the last 52 weeks as test set)
train_size = len(data) - 52  # Reserve last 52 weeks for testing
train_df = data.iloc[:train_size]
test_df = data.iloc[train_size:]

# Initialize the DLT model
model = DLT(
    response_col="value",
    date_col="date",
    seasonality=52,  # Weekly seasonality
)

# Fit the model on training data
model.fit(df=train_df)

# Make predictions on both training and test sets
predictions = model.predict(df=data)

# Plot the predicted data
plot_predicted_data(
    df=data,  # original data
    predicted_df=predictions,  # predictions
    date_col="date",
    actual_col="value",
    pred_col="prediction",
)

# Calculate metrics for test set
from orbit.diagnostics.metrics import rmse, smape

test_predictions = predictions.iloc[train_size:]
test_actual = test_df["value"]

print("\nTest Set Metrics:")
print("SMAPE:", smape(test_actual, test_predictions["prediction"]))
print("RMSE:", rmse(test_actual, test_predictions["prediction"]))

# To show the prediction intervals
print("\nPrediction Intervals:")
print(predictions[["prediction", "prediction_5", "prediction_95"]].head())


# --- code cell ---

import matplotlib.pyplot as plt
import pandas as pd
from orbit.diagnostics.plot import plot_predicted_data
from orbit.models import DLT
from orbit.utils.dataset import load_iclaims

# Load sample data
data = load_iclaims()
data["week"] = pd.to_datetime(data["week"])
data = data.rename(columns={"week": "date", "claims": "value"})

# Split the data into train and test sets (using the last 52 weeks as test set)
train_size = len(data) - 52  # Reserve last 52 weeks for testing
train_df = data.iloc[:train_size]
test_df = data.iloc[train_size:]

# Initialize the DLT model
model = DLT(
    response_col="value",
    date_col="date",
    seasonality=52,  # Weekly seasonality
)

# Fit the model on training data
model.fit(df=train_df)

# Make predictions on both training and test sets
predictions = model.predict(df=data)

# Plot the predicted data
plot_predicted_data(data, predictions, "date", "value", "prediction")

# Calculate metrics for test set
from orbit.diagnostics.metrics import rmse, smape

test_predictions = predictions.iloc[train_size:]
test_actual = test_df["value"]

print("\nTest Set Metrics:")
print("SMAPE:", smape(test_actual, test_predictions["prediction"]))
print("RMSE:", rmse(test_actual, test_predictions["prediction"]))

# To show the prediction intervals
print("\nPrediction Intervals:")
print(predictions[["prediction", "prediction_5", "prediction_95"]].head())

# Optional: Create a manual plot if the above doesn't work
plt.figure(figsize=(15, 7))
plt.plot(data["date"], data["value"], label="Actual", alpha=0.5)
plt.plot(predictions["date"], predictions["prediction"], label="Predicted", color="red")
plt.fill_between(
    predictions["date"],
    predictions["prediction_5"],
    predictions["prediction_95"],
    color="red",
    alpha=0.1,
)
plt.axvline(
    x=train_df["date"].iloc[-1], color="black", linestyle="--", label="Train/Test Split"
)
plt.legend()
plt.title("Time Series Forecast")
plt.show()


# --- code cell ---

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from orbit.diagnostics.metrics import smape
from orbit.diagnostics.plot import plot_predicted_data
from orbit.models import DLT
from orbit.utils.dataset import load_iclaims


# Define our own RMSE function
def rmse(actual, predicted):
    return np.sqrt(np.mean((actual - predicted) ** 2))


# Load sample data
data = load_iclaims()
data["week"] = pd.to_datetime(data["week"])
data = data.rename(columns={"week": "date", "claims": "value"})

# Split the data into train and test sets (using the last 52 weeks as test set)
train_size = len(data) - 52  # Reserve last 52 weeks for testing
train_df = data.iloc[:train_size]
test_df = data.iloc[train_size:]

# Initialize the DLT model
model = DLT(
    response_col="value",
    date_col="date",
    seasonality=52,  # Weekly seasonality
)

# Fit the model on training data
model.fit(df=train_df)

# Make predictions on both training and test sets
predictions = model.predict(df=data)

# Create manual plot
plt.figure(figsize=(15, 7))
plt.plot(data["date"], data["value"], label="Actual", alpha=0.5)
plt.plot(predictions["date"], predictions["prediction"], label="Predicted", color="red")
plt.fill_between(
    predictions["date"],
    predictions["prediction_5"],
    predictions["prediction_95"],
    color="red",
    alpha=0.1,
)
plt.axvline(
    x=train_df["date"].iloc[-1], color="black", linestyle="--", label="Train/Test Split"
)
plt.legend()
plt.title("Time Series Forecast")
plt.show()

# Calculate metrics for test set
test_predictions = predictions.iloc[train_size:]
test_actual = test_df["value"]

print("\nTest Set Metrics:")
print("SMAPE:", smape(test_actual, test_predictions["prediction"]))
print("RMSE:", rmse(test_actual, test_predictions["prediction"]))

# To show the prediction intervals
print("\nPrediction Intervals:")
print(predictions[["prediction", "prediction_5", "prediction_95"]].head())


# --- code cell ---

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from orbit.diagnostics.metrics import smape
from orbit.diagnostics.plot import plot_predicted_data
from orbit.models import DLT
from orbit.utils.dataset import load_iclaims


# Define our own RMSE function
def rmse(actual, predicted):
    return np.sqrt(np.mean((actual - predicted) ** 2))


# Load sample data
data = pd.read_csv("SN_m_tot_V2.0.csv")
data["Month"] = pd.to_datetime(data["Month"])
data = data.rename(
    columns={"Month": "date", "Monthly mean total sunspot number": "value"}
)

# Split the data into train and test sets (using the last 48 months as test set)
train_size = len(data) - 48  # Reserve last 48 months for testing
train_df = data.iloc[:train_size]
test_df = data.iloc[train_size:]

# Initialize the DLT model
model = DLT(
    response_col="value",
    date_col="date",
    seasonality=12,
)

# Fit the model on training data
model.fit(df=train_df)

# Make predictions on both training and test sets
predictions = model.predict(df=data)

# Create manual plot
plt.figure(figsize=(15, 7))
plt.plot(data["date"], data["value"], label="Actual", alpha=0.5)
plt.plot(predictions["date"], predictions["prediction"], label="Predicted", color="red")
plt.fill_between(
    predictions["date"],
    predictions["prediction_5"],
    predictions["prediction_95"],
    color="red",
    alpha=0.1,
)
plt.axvline(
    x=train_df["date"].iloc[-1], color="black", linestyle="--", label="Train/Test Split"
)
plt.legend()
plt.title("Sunspot Forecast")
plt.savefig("timeseries.png")
plt.show()

# Calculate metrics for test set
test_predictions = predictions.iloc[train_size:]
test_actual = test_df["value"]

print("\nTest Set Metrics:")
print("SMAPE:", smape(test_actual, test_predictions["prediction"]))
print("RMSE:", rmse(test_actual, test_predictions["prediction"]))

# To show the prediction intervals
print("\nPrediction Intervals:")
print(predictions[["prediction", "prediction_5", "prediction_95"]].head())


# --- code cell ---

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from orbit.diagnostics.metrics import smape
from orbit.diagnostics.plot import plot_predicted_data
from orbit.models import DLT
from orbit.utils.dataset import load_iclaims


def rmse(actual, predicted):
    return np.sqrt(np.mean((actual - predicted) ** 2))


# Load sample data
data = pd.read_csv("monthly-sunspots.csv")
data["Month"] = pd.to_datetime(data["Month"])
data = data.rename(columns={"Month": "date", "Sunspots": "value"})

# Split the data into train and test sets
train_size = len(data) - 52
train_df = data.iloc[:train_size]
test_df = data.iloc[train_size:]

# Initialize lists to store predictions
all_predictions = []
dates = test_df["date"].tolist()
actual_values = test_df["value"].tolist()

# Step-by-step prediction
window_size = 12  # Number of steps to predict at once
step_size = 6  # Number of steps to move forward

for i in range(0, len(test_df), step_size):
    # Get current training data
    current_train = pd.concat([train_df, data.iloc[train_size : train_size + i]])

    # Initialize and fit the model
    model = DLT(
        response_col="value",
        date_col="date",
        seasonality=12,  # Monthly seasonality for sunspots
        global_trend_option="linear",  # Add linear trend
    )

    model.fit(df=current_train)

    # Predict next window_size steps
    future_df = data.iloc[train_size + i : min(train_size + i + window_size, len(data))]
    pred = model.predict(df=future_df)

    all_predictions.extend(pred["prediction"].tolist()[:step_size])

# Trim predictions to match test set length
all_predictions = all_predictions[: len(test_df)]

# Create final predictions dataframe
final_predictions = pd.DataFrame(
    {"date": test_df["date"], "prediction": all_predictions, "actual": test_df["value"]}
)

# Plot results
plt.figure(figsize=(15, 7))
plt.plot(data["date"], data["value"], label="Actual", alpha=0.5)
plt.plot(train_df["date"], train_df["value"], label="Training Data", color="blue")
plt.plot(
    final_predictions["date"],
    final_predictions["prediction"],
    label="Predicted",
    color="red",
)
plt.axvline(
    x=train_df["date"].iloc[-1], color="black", linestyle="--", label="Train/Test Split"
)
plt.legend()
plt.title("Sunspots Forecast - Rolling Prediction")
plt.show()

# Calculate metrics
print("\nTest Set Metrics:")
print("SMAPE:", smape(final_predictions["actual"], final_predictions["prediction"]))
print("RMSE:", rmse(final_predictions["actual"], final_predictions["prediction"]))

# Print some statistics
print("\nPrediction Summary:")
print(final_predictions.describe())


# --- code cell ---

df = pd.read_csv("monthly-sunspots.csv")
df.head()


# --- code cell ---

# !pip install orbit-ml  # Jupyter-only


# --- code cell ---

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from orbit.diagnostics.metrics import smape
from orbit.diagnostics.plot import plot_predicted_data
from orbit.models import DLT
from orbit.utils.dataset import load_iclaims
from prophet import Prophet


# Define RMSE function
def rmse(actual, predicted):
    return np.sqrt(np.mean((actual - predicted) ** 2))


# Load sample data
data = pd.read_csv("SN_m_tot_V2.0.csv")
data["Month"] = pd.to_datetime(data["Month"])
data = data.rename(
    columns={"Month": "date", "Monthly mean total sunspot number": "value"}
)

# Split the data
train_size = len(data) - 48
train_df = data.iloc[:train_size]
test_df = data.iloc[train_size:]

# --- Orbit Model ---
model_orbit = DLT(
    response_col="value",
    date_col="date",
    seasonality=12,
)

# Fit Orbit model
model_orbit.fit(df=train_df)
predictions_orbit = model_orbit.predict(df=data)

# --- Prophet Model ---
# Prepare data for Prophet (requires 'ds' and 'y' columns)
prophet_data = data.rename(columns={"date": "ds", "value": "y"})
prophet_train = prophet_data.iloc[:train_size]

# Initialize and fit Prophet model
model_prophet = Prophet(yearly_seasonality=True)
model_prophet.fit(prophet_train)

# Make predictions with Prophet
future = prophet_data[["ds"]]
predictions_prophet = model_prophet.predict(future)

# Create subplot for both models
fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(15, 12))

# Plot Orbit results
ax1.plot(data["date"], data["value"], label="Actual", alpha=0.5)
ax1.plot(
    predictions_orbit["date"],
    predictions_orbit["prediction"],
    label="Predicted",
    color="red",
)
ax1.fill_between(
    predictions_orbit["date"],
    predictions_orbit["prediction_5"],
    predictions_orbit["prediction_95"],
    color="red",
    alpha=0.1,
)
ax1.axvline(
    x=train_df["date"].iloc[-1], color="black", linestyle="--", label="Train/Test Split"
)
ax1.legend()
ax1.set_title("Orbit Model Forecast")

# Plot Prophet results
ax2.plot(data["date"], data["value"], label="Actual", alpha=0.5)
ax2.plot(
    predictions_prophet["ds"],
    predictions_prophet["yhat"],
    label="Predicted",
    color="green",
)
ax2.fill_between(
    predictions_prophet["ds"],
    predictions_prophet["yhat_lower"],
    predictions_prophet["yhat_upper"],
    color="green",
    alpha=0.1,
)
ax2.axvline(
    x=train_df["date"].iloc[-1], color="black", linestyle="--", label="Train/Test Split"
)
ax2.legend()
ax2.set_title("Prophet Model Forecast")

plt.tight_layout()
plt.savefig("timeseries_comparison.png")
plt.show()

# Calculate metrics for test set - Orbit
test_predictions_orbit = predictions_orbit.iloc[train_size:]
test_actual = test_df["value"]

print("\nOrbit Test Set Metrics:")
print("SMAPE:", smape(test_actual, test_predictions_orbit["prediction"]))
print("RMSE:", rmse(test_actual, test_predictions_orbit["prediction"]))

# Calculate metrics for test set - Prophet
test_predictions_prophet = predictions_prophet.iloc[train_size:]
print("\nProphet Test Set Metrics:")
print("SMAPE:", smape(test_actual, test_predictions_prophet["yhat"]))
print("RMSE:", rmse(test_actual, test_predictions_prophet["yhat"]))

# Show prediction intervals for both models
print("\nOrbit Prediction Intervals:")
print(predictions_orbit[["prediction", "prediction_5", "prediction_95"]].head())

print("\nProphet Prediction Intervals:")
print(predictions_prophet[["yhat", "yhat_lower", "yhat_upper"]].head())


# --- code cell ---

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from orbit.diagnostics.metrics import smape
from orbit.diagnostics.plot import plot_predicted_data
from orbit.models import DLT
from orbit.utils.dataset import load_iclaims
from prophet import Prophet


# Define RMSE function
def rmse(actual, predicted):
    return np.sqrt(np.mean((actual - predicted) ** 2))


# Load sample data
data = pd.read_csv("SN_m_tot_V2.0.csv")
data["Month"] = pd.to_datetime(data["Month"])

# Create separate dataframes for Orbit and Prophet with correct column names
orbit_data = data.copy()
prophet_data = data.copy()

# Rename columns for Orbit
orbit_data = orbit_data.rename(
    columns={
        "Month": "date",
        "Sunspot": "response",  # Changed from "value" to "response"
    }
)

# Rename columns for Prophet
prophet_data = prophet_data.rename(columns={"Month": "ds", "Sunspot": "y"})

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
    response_col="response",  # Changed from "value" to "response"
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
future = prophet_data[["ds"]]
predictions_prophet = model_prophet.predict(future)

# Create subplot for both models
fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(15, 12))

# Plot Orbit results
ax1.plot(orbit_data["date"], orbit_data["response"], label="Actual", alpha=0.5)
ax1.plot(
    predictions_orbit["date"],
    predictions_orbit["prediction"],
    label="Predicted",
    color="red",
)
ax1.fill_between(
    predictions_orbit["date"],
    predictions_orbit["prediction_5"],
    predictions_orbit["prediction_95"],
    color="red",
    alpha=0.1,
)
ax1.axvline(
    x=orbit_train["date"].iloc[-1],
    color="black",
    linestyle="--",
    label="Train/Test Split",
)
ax1.legend()
ax1.set_title("Orbit Model Forecast")

# Plot Prophet results
ax2.plot(prophet_data["ds"], prophet_data["y"], label="Actual", alpha=0.5)
ax2.plot(
    predictions_prophet["ds"],
    predictions_prophet["yhat"],
    label="Predicted",
    color="green",
)
ax2.fill_between(
    predictions_prophet["ds"],
    predictions_prophet["yhat_lower"],
    predictions_prophet["yhat_upper"],
    color="green",
    alpha=0.1,
)
ax2.axvline(
    x=prophet_train["ds"].iloc[-1],
    color="black",
    linestyle="--",
    label="Train/Test Split",
)
ax2.legend()
ax2.set_title("Prophet Model Forecast")

plt.tight_layout()
plt.savefig("timeseries_comparison.png")
plt.show()

# Calculate metrics for test set - Orbit
test_predictions_orbit = predictions_orbit.iloc[train_size:]
test_actual = orbit_test["response"]

print("\nOrbit Test Set Metrics:")
print("SMAPE:", smape(test_actual, test_predictions_orbit["prediction"]))
print("RMSE:", rmse(test_actual, test_predictions_orbit["prediction"]))

# Calculate metrics for test set - Prophet
test_predictions_prophet = predictions_prophet.iloc[train_size:]
print("\nProphet Test Set Metrics:")
print("SMAPE:", smape(test_actual, test_predictions_prophet["yhat"]))
print("RMSE:", rmse(test_actual, test_predictions_prophet["yhat"]))

# Show prediction intervals for both models
print("\nOrbit Prediction Intervals:")
print(predictions_orbit[["prediction", "prediction_5", "prediction_95"]].head())

print("\nProphet Prediction Intervals:")
print(predictions_prophet[["yhat", "yhat_lower", "yhat_upper"]].head())
