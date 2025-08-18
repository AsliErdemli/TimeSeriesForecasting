'''
OWNERSHIP
This script is created by Asli Erdemli in Aug 2025. 
***

This script uses mainly NeuralForecast library from Nixtla. 
Helpful sources: 
- https://nixtlaverse.nixtla.io/neuralforecast/docs/tutorials/getting_started_complete.html#1-install-libraries
- https://otexts.com/fpppy/nbs/14-neural-networks.html#sec-neural-network-exercises 

***
Environment management: 
The environment is managed via conda, the env the owner uses is called "forecasting_env". 
***

Description:
This script demonstrates how to use the MLP (Multi-Layer Perceptron) model from the NeuralForecast library to forecast time series data.
It includes loading a dataset, preparing training and testing sets, fitting the model, generating predictions,
and evaluating the model's performance using cross-validation and various metrics.
It also includes plotting the results for visualization.

It is assumed that the dataset is in CSV format and contains columns for date, value, and unique identifier.
The script uses the AirPassengers dataset as an example, which contains monthly totals of international airline passengers from 1949 to 1960.

Technical details:
- No exogenous variables are used.
- Only MLP. 
'''

#%% Import libraries
import pandas as pd
import neuralforecast
from neuralforecast.models import MLP
from neuralforecast import NeuralForecast
import matplotlib.pyplot as plt
from utilsforecast.plotting import plot_series
from utilsforecast.evaluation import evaluate
from utilsforecast.losses import mse, mae, rmse

print("NeuralForecast version:", neuralforecast.__version__)

#%% Load the dataset
AirPassengersPanel= pd.read_csv('data/AirPassengers.csv', parse_dates=['ds'], date_format="%Y-%m-%d")
AirPassengersPanel.dtypes
# Add required column
AirPassengersPanel['unique_id'] = 'series_1'   

'''The dataset should have the following columns:
- ds: datetime column with the date of the observation. The ds (datestamp or int) column should be either an integer indexing time or a datestampe ideally like YYYY-MM-DD for a date or YYYY-MM-DD HH:MM:SS for a timestamp.
- y: numeric column with the value of the observation
- unique_id: a unique identifier for the time series ''' 

#%% Prepare the data training and testing sets
# We use the last 12 months for testing
test_size = 12
Y_train_df = AirPassengersPanel.query("ds.dt.year <= 1959") 
Y_test_df = AirPassengersPanel.query("ds.dt.year > 1959").reset_index(
    drop=True
)  # 12 test    

#%% Define the MLP model
# Instantiate the MLP
model = MLP(h=12, input_size=24, scaler_type="robust")  # h=12 means we want to forecast 12 steps ahead 
                                                        # input_size=24 means we use the last 24 months of data to predict the next 12 months
                                                        # scaler_type="robust" applies a robust scaler to the data, which is less sensitive to outliers
# Instantiate the forecast
fcst = NeuralForecast(models=[model], freq="M") # Set the frequency of the time series data to months

#%% Fit and predict   
# Fit the model to the training set
fcst.fit(df=Y_train_df)

# Generate predictions
forecasts = fcst.predict()

#%% Showcase results for plotting
# Plot the predictions and the training data
_, axes = plt.subplots(nrows=2, ncols=1)
fig = plot_series(df=Y_train_df, forecasts_df=pd.concat([forecasts, Y_test_df["y"]], axis=1),
                  ax=axes)
for ax in fig.axes:
    ax.set_xlabel("")
    ax.set_ylabel("")
    ax.tick_params(axis='both')
    for label in ax.get_xticklabels():
        label.set_rotation(0)
fig.suptitle("Number of passengers for different airlines")
fig.supylabel("Passengers")
fig.supxlabel("Month [1M]")
fig

#%% Cross validation

cv_df = fcst.cross_validation(Y_train_df, n_windows=2)
cv_df.head()# %%

#%% Evaluate the model
evaluation_df = evaluate(cv_df.drop(columns='cutoff'), metrics=[mse, mae, rmse])
evaluation_df['best_model'] = evaluation_df.drop(columns=['metric', 'unique_id']).idxmin(axis=1)
evaluation_df.head()
