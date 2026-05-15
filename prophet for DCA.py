"""Generated from Jupyter notebook: prophet for DCA

Magics and shell lines are commented out. Run with a normal Python interpreter."""


# --- code cell ---

import pandas as pd

# %matplotlib inline  # Jupyter-only


# --- code cell ---

df = pd.read_excel("/Users/jnesnky/AMBER ELIZABETH  9-4H.xlsx")


# --- code cell ---

df.head()


# --- code cell ---

df["ReportDate"] = pd.to_datetime(df["ReportDate"])


# --- duplicate code cell omitted (identical to earlier cell) ---


# --- code cell ---

from fbARIMA import ARIMA


# --- code cell ---

df1 = df[["ReportDate", "Oil"]]


# --- code cell ---

df1.columns = ["ds", "y"]m = ARIMA()m.fit(df1)


# --- code cell ---

future = m.make_future_dataframe(periods=12)
future.tail()


# --- code cell ---

future = m.make_future_dataframe(periods=12, freq='MS')
fcst = m.predict(future)
fig = m.plot(fcst)


# --- code cell ---

forecast = m.predict(future)
forecast[['ds', 'yhat', 'yhat_lower', 'yhat_upper']].tail()


# --- code cell ---

import plotly.graph_objs as godef timeseries(df, x, yhat, lower, upper, actual, save = False):    fig = go.Figure([        go.Scatter(            name='Measurement',            x=df[x],            y=df['yhat'],            mode='lines',            line=dict(color='rgb(31, 119, 180)'),            showlegend=False        ),        go.Scatter(            name='Upper Bound',            x=df[x],            y=df[upper],            mode='lines',            marker=dict(color="#444"),            line=dict(width=0),            showlegend=False        ),        go.Scatter(            name='Lower Bound',            x=df[x],            y=df[lower],            marker=dict(color="#444"),            line=dict(width=0),            mode='lines',            fillcolor='rgba(68, 68, 68, 0.3)',            fill='tonexty',            showlegend=False        )    ])    fig.update_layout(        yaxis_title='Production Rate',        title='Unemployment rate estimate using ARIMA Forecast',        hovermode="x"    )    fig.add_trace(go.Scatter(x=actual['ds'], y=actual["y"],                    mode='lines+markers',                    name='Actual values',                    showlegend=False))      fig.add_trace(go.Scatter(x=df[x], y=df["curve"],                    mode='lines+markers',                    name='Actual values',                    showlegend=False))           fig.show()        if save:         fig.write_html("unemployment rate.html")


# --- code cell ---

timeseries(forecast,'ds', 'yhat', 'yhat_lower', 'yhat_upper', actual = df1, save = True)


# --- code cell ---

# Import pandas (DataFrames), SciPy (optimization functions), and matplotlib (plotting).
import pandas as pd
from scipy.optimize import curve_fit
import matplotlib.pyplot as plt
# %matplotlib inline  # Jupyter-only

# Creating some functions we can use to calcuate the hyperbolic curve and initial max production level
def hyperbolic_equation(t, qi, b, di):
    return qi/((1.0+b*di*t)**(1.0/b)) 

def get_max_initial_production(df, number_first_months, variable_column, date_column):
    df=df.sort_values(by=date_column)
    df_beginning_production=df.head(number_first_months)
    return df_beginning_production[variable_column].max()


# --- duplicate code cell omitted (identical to earlier cell) ---


# --- code cell ---

# Reading the data into Python and saving it as a Pandas DataFrame
desired_product_type='Oil' # or 'Gas'
    


# Evaluating the decline curve and saving it as a column in the DataFrame called "Hyperbolic Predicted"
qi=get_max_initial_production(df, 5, desired_product_type, 'ReportDate')
popt_hyp, pcov_hyp=curve_fit(hyperbolic_equation, df['Days_Online'], 
                                    df[desired_product_type],bounds=(0, [qi,2,20]))
df.loc[:,'Hyperbolic_Predicted']=hyperbolic_equation(df['Days_Online'], *popt_hyp)

# Plotting the actual and predicted production values
df.plot(x='Days_Online', y=[desired_product_type, "Hyperbolic_Predicted"], 
                                    title=f"Decline curve for {desired_product_type} Production")


# --- code cell ---

forecast["curve"] = df['Hyperbolic_Predicted']


# --- duplicate code cell omitted (identical to earlier cell) ---


# --- code cell ---

df['Days_Online'] = df["Days"].cumsum()


# --- code cell ---

forecast
