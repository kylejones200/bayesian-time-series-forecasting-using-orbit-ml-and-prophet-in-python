import matplotlib.pyplot as plt
import pandas as pd
from fbARIMA import ARIMA
from scipy.optimize import curve_fit
from pathlib import Path

plt.style.use(Path(__file__).with_name("article.mplstyle"))

try:
    import plotly.graph_objs as go
except ImportError:
    go = None


def get_max_initial_production(df, number_first_months, variable_column, date_column):
    df = df.sort_values(by=date_column)
    df_beginning_production = df.head(number_first_months)
    return df_beginning_production[variable_column].max()


def hyperbolic_equation(t, qi, b, di):
    return qi / (1.0 + b * di * t) ** (1.0 / b)


def timeseries(df, x, yhat, lower, upper, actual, save=False):
    if go is None:
        print("plotly not installed; skipping interactive chart")
        return
    fig = go.Figure(
        [
            go.Scatter(name="Forecast", x=df[x], y=df[yhat], mode="lines"),
            go.Scatter(
                name="Upper",
                x=df[x],
                y=df[upper],
                mode="lines",
                line=dict(width=0),
                showlegend=False,
            ),
            go.Scatter(
                name="Lower",
                x=df[x],
                y=df[lower],
                mode="lines",
                fill="tonexty",
                fillcolor="rgba(68, 68, 68, 0.3)",
                line=dict(width=0),
                showlegend=False,
            ),
        ]
    )
    fig.add_trace(
        go.Scatter(x=actual["ds"], y=actual["y"], mode="lines+markers", name="Actual")
    )
    fig.update_layout(title="ARIMA forecast with actuals", hovermode="x")
    if save:
        fig.write_html("production_forecast.html")
    fig.show()


def main() -> None:
    df = pd.read_excel("data/AMBER ELIZABETH  9-4H.xlsx")
    df["ReportDate"] = pd.to_datetime(df["ReportDate"])
    df1 = df[["ReportDate", "Oil"]].copy()
    df1.columns = ["ds", "y"]
    m = ARIMA()
    m.fit(df1)
    future = m.make_future_dataframe(periods=12, freq="MS")
    m.predict(future)
    forecast = m.predict(future)
    timeseries(
        forecast, "ds", "yhat", "yhat_lower", "yhat_upper", actual=df1, save=True
    )
    desired_product_type = "Oil"
    if "Days_Online" in df.columns:
        qi = get_max_initial_production(df, 5, desired_product_type, "ReportDate")
        popt_hyp, _ = curve_fit(
            hyperbolic_equation,
            df["Days_Online"],
            df[desired_product_type],
            bounds=(0, [qi, 2, 20]),
        )
        df = df.copy()
        df["Hyperbolic_Predicted"] = hyperbolic_equation(df["Days_Online"], *popt_hyp)
        plt.figure(figsize=(10, 5))
        plt.plot(df["Days_Online"], df[desired_product_type], label="Actual")
        plt.plot(df["Days_Online"], df["Hyperbolic_Predicted"], label="Hyperbolic fit")
        plt.legend()
        plt.tight_layout()
        plt.show()


if __name__ == "__main__":
    main()
