"""Generated from Jupyter notebook: orbit-ml

Magics and shell lines are commented out. Run with a normal Python interpreter."""


# --- code cell ---

import pandas as pd
from orbit.utils.dataset import load_iclaims


def main():
    # Load sample data
    df = load_iclaims()
    df["week"] = pd.to_datetime(df["week"])
    df = df.rename(columns={"week": "date", "claims": "value"})

    print(df.head())


    # --- code cell ---

    from orbit.diagnostics.plot import plot_predicted_data
    from orbit.models import DLT

    # Initialize the DLT model
    model = DLT(
        response_col="value",
        date_col="date",
        seasonality=52,  # Weekly seasonality
    )

    # Fit the model
    model.fit(df)


    # --- code cell ---

    import pandas as pd
    from orbit.diagnostics.plot import plot_predicted_data
    from orbit.models import DLT
    from orbit.utils.dataset import load_iclaims

    # Load sample data
    df = load_iclaims()
    df["week"] = pd.to_datetime(df["week"])
    df = df.rename(columns={"week": "date", "claims": "value"})

    print(df.head())

    # Split data into train and test
    train_df = df.iloc[:-20]  # Use all but the last 20 rows for training
    test_df = df.iloc[-20:]  # Use the last 20 rows for testing

    # Initialize the DLT model
    model = DLT(
        response_col="value",
        date_col="date",
        seasonality=52,  # Weekly seasonality
    )

    # Fit the model
    model.fit(df=train_df)

    # Make predictions
    forecast = model.predict(df=test_df)

    # Plot actual vs predicted values
    plot_predicted_data(
        training_actual_df=train_df,
        predicted_df=forecast,
        date_col="date",
        actual_col="value",
        pred_col="prediction",
        test_actual_df=test_df,
    )


    # --- code cell ---

    from cmdstanpy import install_cmdstan

    # Install or overwrite the existing installation
    install_cmdstan(overwrite=True)


    # --- code cell ---

    # Predict future values
    predictions = model.predict(df=data)

    # Plot the predicted data
    plot_predicted_data(
        data, predictions, date_col="date", actual_col="value", pred_col="prediction"
    )


    # --- code cell ---

    # Extract prediction intervals
    predictions[["prediction", "prediction_5", "prediction_95"]].head()


    # --- code cell ---

    # Initialize a model with custom parameters
    model = DLT(
        response_col="value",
        date_col="date",
        seasonality=52,
        damped=True,  # Damped trend
    )
    model.fit(train_df=data)


    # --- code cell ---

    from orbit.models import KTR

    # Use Kernel Trend Regression (KTR) with custom priors
    model = KTR(
        response_col="value",
        date_col="date",
        seasonality=52,
        level_knot_prior=0.5,
    )
    model.fit(train_df=data)


    # --- code cell ---

    from orbit.diagnostics.metrics import rmse, smape

    # Calculate SMAPE and RMSE
    true_values = data["value"]
    predicted_values = predictions["prediction"]
    print("SMAPE:", smape(true_values, predicted_values))
    print("RMSE:", rmse(true_values, predicted_values))


    # --- code cell ---

    # Add external regressors (e.g., economic indicators)
    data["recession"] = [
        1 if x % 12 < 3 else 0 for x in range(len(data))
    ]  # Simulated example

    # Initialize the model with regressors
    model = DLT(
        response_col="value", date_col="date", seasonality=52, regressor_col=["recession"]
    )
    model.fit(train_df=data)


if __name__ == "__main__":
    main()
