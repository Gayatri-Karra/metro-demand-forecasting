# 🚇 Metro Demand Forecasting

A machine learning project that predicts hourly metro demand and finds the expected busiest time for a selected metro station and date.

## About the Project

Metro stations don't have the same level of demand throughout the day. The number of passengers can change depending on the time, day of the week, weekends, holidays, and the station itself.

I built this project to use historical metro ridership data to learn these patterns and predict how demand could look throughout a day.

The final application lets a user select a station and a date and shows the expected busiest period along with the demand pattern for the day.

## Dataset

The data contains hourly metro ridership information for August and September 2025.

- 92,280 records
- 83 stations
- Hourly data from 12 AM to 11 PM

The original data was in Excel files and was converted into a format suitable for machine learning and stored in SQLite.

## What I Used for Prediction

The model uses:

- Station
- Hour of the day
- Day of the week
- Whether it is a weekend
- Whether it is a holiday
- Passenger demand in the previous hour
- Passenger demand at the same hour on the previous day
- Passenger demand at the same hour in the previous week

These features were chosen because metro demand usually follows strong time-based and station-based patterns.

## Model

I first tried Linear Regression as a baseline and then trained a Random Forest regression model.

The data was split chronologically, with earlier dates used for training and later dates used for testing. This was done because the project is a forecasting problem and randomly mixing future data with past data would not represent a real prediction scenario.

### Results

| Model | MAE | RMSE |
|---|---:|---:|
| Linear Regression | 88.23 | 152.42 |
| Random Forest | **34.26** | **69.97** |

Random Forest performed considerably better than the Linear Regression baseline.

Since the main purpose of the application is to find the busiest time, I also evaluated the model based on its ability to identify the peak hour.

- Exact peak hour: **69.21%**
- Peak within ±1 hour: **90.76%**

## How It Works

The overall process is:

```text
Excel Ridership Data
        ↓
Data Preparation
        ↓
Feature Engineering
        ↓
Train Random Forest
        ↓
Predict Demand for 24 Hours
        ↓
Find the Highest-Demand Hour
        ↓
Display Result in Streamlit