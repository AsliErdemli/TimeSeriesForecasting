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
Descripion:     
This script demonstrates how to use neural network models from the NeuralForecast library to forecast time series data.
It includes loading a dataset, preparing training and testing sets, fitting the model, generating predictions, and model comparison.

Technical details:
- Static, past and future exogenous variables are used.
- BiTCN model is used.

'''

#%% Import libraries
import pandas as pd
import neuralforecast
from neuralforecast.models import BiTCN
from neuralforecast import NeuralForecast
import matplotlib.pyplot as plt
from utilsforecast.plotting import plot_series
from utilsforecast.evaluation import evaluate
from utilsforecast.losses import mse, mae, rmse


#%% Load the datasets
# We have exogenous variables in this example. 
df = pd.read_csv("data/EPF_FR_BE.csv", parse_dates=['ds'], date_format="%Y-%m-%d %H:%M:%S")
static_df = pd.read_csv("data/EPF_FR_BE_static.csv")
futr_df = pd.read_csv("data/EPF_FR_BE_futr.csv", parse_dates=['ds'], date_format="%Y-%m-%d %H:%M:%S")

#%% Specify the model
horizon = 24  # day-ahead daily forecast
model = BiTCN(
    h=horizon,
    input_size=5 * horizon,
    futr_exog_list=["gen_forecast", "week_day"],  # <- Future exogenous variables
    hist_exog_list=["system_load"],  # <- Historical exogenous variables
    stat_exog_list=["market_0", "market_1"],  # <- Static exogenous variables
    scaler_type="robust",
)
# %%
# Instantiate the forecast
nf = NeuralForecast(models=[model], freq="H")

# Fit the model to the training set
nf.fit(df=df, static_df=static_df)

# Generate predictions
forecasts = nf.predict(futr_df=futr_df)
# %%
# Plot the predictions and the training data
_, axes = plt.subplots(nrows=2, ncols=1)
fig = plot_series(df=df, forecasts_df=forecasts, max_insample_length=100, ax=axes)
for ax in fig.axes:
    ax.set_xlabel("")
    ax.set_ylabel("")
    ax.tick_params(axis='both')
    for label in ax.get_xticklabels():
        label.set_rotation(0)
fig.suptitle("Electricity price for different markets")
fig.supylabel("Price")
fig.supxlabel("Hour [1H]")
fig

#%% Cross validation

cv_df = nf.cross_validation(df, static_df = static_df,  n_windows=2)
cv_df.head()

#%% Evaluate the model
evaluation_df = evaluate(cv_df.drop(columns='cutoff'), metrics=[mse, mae, rmse])
evaluation_df['best_model'] = evaluation_df.drop(columns=['metric', 'unique_id']).idxmin(axis=1)
evaluation_df.head()

