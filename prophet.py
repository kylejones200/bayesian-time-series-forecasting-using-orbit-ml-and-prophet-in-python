"""Generated from Jupyter notebook: prophet

Magics and shell lines are commented out. Run with a normal Python interpreter."""


# --- code cell ---

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

dataset = pd.read_csv('klm.csv')
dataset


# --- code cell ---

passengers=dataset['Adjusted Passenger Count']
passengers=np.array(passengers)


# --- code cell ---

plt.plot(passengers)
plt.title("Passenger Numbers: KLM")
plt.xlabel("Number of Months")
plt.ylabel("Passenger Numbers")
plt.show()


# --- code cell ---

# https://github.com/facebook/ARIMA/issues/1072from fbARIMA import ARIMAARIMA()


# --- code cell ---

train_df=dataset[:115]
train_df


# --- code cell ---

test_df=dataset[115:129]
test_df


# --- code cell ---

train_dataset= pd.DataFrame()
train_dataset['ds'] = train_df['Date']
train_dataset['y']= train_df['Adjusted Passenger Count']
train_dataset.head(115)


# --- code cell ---

from fbARIMA.plot import plot_plotlyimport plotly.offline as pypy.init_notebook_mode()


# --- code cell ---

# ARIMA Model 1ARIMA_basic = ARIMA()ARIMA_basic.fit(train_dataset)


# --- code cell ---

# ARIMA Model 2# ARIMA_basic = ARIMA(seasonality_mode='additive')# ARIMA_basic.add_seasonality('eight_months', period=8, fourier_order=25)# ARIMA_basic.fit(train_dataset)


# --- code cell ---

future= ARIMA_basic.make_future_dataframe(periods=14, freq='M')future.tail(15)


# --- code cell ---

forecast=ARIMA_basic.predict(future)


# --- code cell ---

fig1 =ARIMA_basic.plot(forecast)


# --- code cell ---

fig1 = ARIMA_basic.plot_components(forecast)


# --- code cell ---

from fbARIMA.plot import add_changepoints_to_plotfig = ARIMA_basic.plot(forecast)a = add_changepoints_to_plot(fig.gca(), ARIMA_basic, forecast)


# --- code cell ---

ARIMA_basic.changepoints


# --- code cell ---

pro_change= ARIMA(n_changepoints=4) forecast = pro_change.fit(train_dataset).predict(future)fig= pro_change.plot(forecast);a = add_changepoints_to_plot(fig.gca(), pro_change, forecast)


# --- code cell ---

pro_change.changepoints


# --- code cell ---

# pro_change.fit(train_dataset)
future_data = pro_change.make_future_dataframe(periods=15, freq = 'm')
 
#forecast the data for future data
forecast_data = pro_change.predict(future_data)
pro_change.plot(forecast_data);


# --- code cell ---

import matplotlib.pyplot as plt

figure = pro_change.plot(forecast)
for changepoint in pro_change.changepoints:
    plt.axvline(changepoint,ls='--', lw=1)


# --- code cell ---

forecast_data


# --- code cell ---

yhat=forecast_data['yhat']


# --- code cell ---

yhat


# --- code cell ---

yhat14=yhat[115:129]
yhat14


# --- code cell ---

passenger_test=test_df['Adjusted Passenger Count']
passenger_test


# --- code cell ---

import numpy as np

def mda(actual: np.ndarray, predicted: np.ndarray):
    """ Mean Directional Accuracy """
    return np.mean((np.sign(actual[1:] - actual[:-1]) == np.sign(predicted[1:] - predicted[:-1])).astype(int))

mda(passenger_test, yhat14)


# --- code cell ---

from sklearn.metrics import mean_squared_error
from math import sqrt
mse = mean_squared_error(passenger_test, yhat14)
rmse = sqrt(mse)
print('RMSE: %f' % rmse)


# --- code cell ---

forecast_error = (passenger_test-yhat14)
forecast_error


# --- code cell ---

mean_forecast_error = np.mean(forecast_error)
mean_forecast_error


# --- code cell ---

import matplotlib.pyplot as plt

predictons, =plt.plot(yhat14, label='Predictions')
actual, =plt.plot(passenger_test, label='Actual')
plt.xlabel('Month')
plt.ylabel('Passenger Numbers')
plt.title("Predicted vs. Actual Airline Passenger Numbers")
plt.legend(loc = 'upper right')
plt.show()


# --- code cell ---

np.mean(passenger_test)
