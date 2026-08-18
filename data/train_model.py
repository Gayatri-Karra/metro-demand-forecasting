import pandas as pd
import numpy as np
import sqlite3
import joblib

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error


# =========================================
# 1. LOAD DATA FROM SQLITE
# =========================================

connection = sqlite3.connect("data/metro.db")

query = """
SELECT *
FROM ridership
"""

df = pd.read_sql_query(query, connection)

connection.close()

print("Data loaded from SQLite:", df.shape)


# =========================================
# 2. CONVERT DATE
# =========================================

df["BUSINESS DATE"] = pd.to_datetime(
    df["BUSINESS DATE"]
)

df = df.sort_values(
    ["BUSINESS DATE", "STATION", "HOUR_NUMBER"]
).reset_index(drop=True)


# =========================================
# 3. TIME-BASED TRAIN / TEST SPLIT
# =========================================
#
# Train:
# August 1 → September 21
#
# Test:
# September 22 → September 30
#
# This simulates predicting future dates.

split_date = pd.Timestamp("2025-09-22")

train = df[
    df["BUSINESS DATE"] < split_date
].copy()

test = df[
    df["BUSINESS DATE"] >= split_date
].copy()


print("\nTraining data:", train.shape)
print("Testing data:", test.shape)

print("\nTraining dates:")
print(
    train["BUSINESS DATE"].min(),
    "to",
    train["BUSINESS DATE"].max()
)

print("\nTesting dates:")
print(
    test["BUSINESS DATE"].min(),
    "to",
    test["BUSINESS DATE"].max()
)


# =========================================
# 4. FEATURES
# =========================================

features = [
    "STATION",
    "HOUR_NUMBER",
    "DAY_OF_WEEK",
    "IS_WEEKEND",
    "IS_HOLIDAY",
    "PREVIOUS_HOUR_PASSENGERS",
    "PREVIOUS_DAY_SAME_HOUR",
    "PREVIOUS_WEEK_SAME_HOUR"
]

target = "PASSENGERS"


X_train = train[features]
y_train = train[target]

X_test = test[features]
y_test = test[target]


print(
    "\nNumber of features:",
    len(features)
)

print(
    "Features:",
    features
)


# =========================================
# 5. PREPROCESSING
# =========================================

categorical_features = [
    "STATION"
]

preprocessor = ColumnTransformer(
    transformers=[
        (
            "station",
            OneHotEncoder(
                handle_unknown="ignore"
            ),
            categorical_features
        )
    ],
    remainder="passthrough"
)


# =========================================
# 6. PROCESS FEATURES
# =========================================

X_train_processed = (
    preprocessor.fit_transform(X_train)
)

X_test_processed = (
    preprocessor.transform(X_test)
)


print(
    "\nOriginal training shape:",
    X_train.shape
)

print(
    "Processed training shape:",
    X_train_processed.shape
)

print(
    "Original testing shape:",
    X_test.shape
)

print(
    "Processed testing shape:",
    X_test_processed.shape
)


# =========================================
# 7. LINEAR REGRESSION
# =========================================

print("\nTraining Linear Regression...")

linear_model = LinearRegression()

linear_model.fit(
    X_train_processed,
    y_train
)

linear_predictions = (
    linear_model.predict(
        X_test_processed
    )
)


linear_mae = mean_absolute_error(
    y_test,
    linear_predictions
)

linear_rmse = np.sqrt(
    mean_squared_error(
        y_test,
        linear_predictions
    )
)


print("\nLinear Regression Results")
print("-------------------------")
print("MAE:", linear_mae)
print("RMSE:", linear_rmse)


# =========================================
# 8. RANDOM FOREST
# =========================================

print("\nSTARTING RANDOM FOREST...")

rf_model = RandomForestRegressor(
    n_estimators=150,
    random_state=42,
    n_jobs=-1,
    max_features="sqrt"
)

print("Training Random Forest...")

rf_model.fit(
    X_train_processed,
    y_train
)

print("Random Forest training completed!")


# =========================================
# 9. PREDICTIONS
# =========================================

rf_predictions = (
    rf_model.predict(
        X_test_processed
    )
)

print("Predictions completed!")


# =========================================
# 10. RANDOM FOREST EVALUATION
# =========================================

rf_mae = mean_absolute_error(
    y_test,
    rf_predictions
)

rf_rmse = np.sqrt(
    mean_squared_error(
        y_test,
        rf_predictions
    )
)


print("\nRandom Forest Results")
print("--------------------")
print("MAE:", rf_mae)
print("RMSE:", rf_rmse)


# =========================================
# 11. PEAK-HOUR ACCURACY
# =========================================
#
# For every station/date:
#
# Actual peak = hour with highest actual demand
# Predicted peak = hour with highest predicted demand
#
# Then calculate how often they match.

test_results = test.copy()

test_results[
    "PREDICTED_PASSENGERS"
] = rf_predictions
test_results[
    [
        "BUSINESS DATE",
        "STATION",
        "HOUR_NUMBER",
        "PASSENGERS",
        "PREDICTED_PASSENGERS"
    ]
].to_csv(
    "data/hourly_predictions.csv",
    index=False
)

print(
    "Hourly predictions saved to "
    "data/hourly_predictions.csv"
)

actual_peaks = (
    test_results
    .loc[
        test_results
        .groupby(
            ["BUSINESS DATE", "STATION"]
        )["PASSENGERS"]
        .idxmax()
    ]
    [
        [
            "BUSINESS DATE",
            "STATION",
            "HOUR_NUMBER"
        ]
    ]
    .rename(
        columns={
            "HOUR_NUMBER":
            "ACTUAL_PEAK_HOUR"
        }
    )
)


predicted_peaks = (
    test_results
    .loc[
        test_results
        .groupby(
            ["BUSINESS DATE", "STATION"]
        )[
            "PREDICTED_PASSENGERS"
        ]
        .idxmax()
    ]
    [
        [
            "BUSINESS DATE",
            "STATION",
            "HOUR_NUMBER"
        ]
    ]
    .rename(
        columns={
            "HOUR_NUMBER":
            "PREDICTED_PEAK_HOUR"
        }
    )
)


peak_comparison = actual_peaks.merge(
    predicted_peaks,
    on=[
        "BUSINESS DATE",
        "STATION"
    ]
)


peak_comparison[
    "PEAK_CORRECT"
] = (
    peak_comparison[
        "ACTUAL_PEAK_HOUR"
    ]
    ==
    peak_comparison[
        "PREDICTED_PEAK_HOUR"
    ]
)


peak_accuracy = (
    peak_comparison[
        "PEAK_CORRECT"
    ].mean()
    * 100
)


print("\nPeak-Hour Accuracy")
print("------------------")
print(
    f"{peak_accuracy:.2f}%"
)


# =========================================
# 12. ALLOW ±1 HOUR PEAK ACCURACY
# =========================================
#
# A prediction one hour away from the actual peak
# is still reasonably close for our application.

peak_comparison[
    "PEAK_WITHIN_ONE_HOUR"
] = (
    (
        peak_comparison[
            "ACTUAL_PEAK_HOUR"
        ]
        -
        peak_comparison[
            "PREDICTED_PEAK_HOUR"
        ]
    )
    .abs()
    <= 1
)


peak_within_one_hour = (
    peak_comparison[
        "PEAK_WITHIN_ONE_HOUR"
    ].mean()
    * 100
)


print("\nPeak Within ±1 Hour")
print("-------------------")
print(
    f"{peak_within_one_hour:.2f}%"
)


# =========================================
# 13. STATION-WISE MAE
# =========================================

station_errors = (
    test_results
    .groupby("STATION")
    .apply(
        lambda x: mean_absolute_error(
            x["PASSENGERS"],
            x["PREDICTED_PASSENGERS"]
        ),
        include_groups=False
    )
    .sort_values()
)


print("\nBest 5 stations by MAE:")
print(
    station_errors.head()
)

print("\nWorst 5 stations by MAE:")
print(
    station_errors.tail()
)


# =========================================
# 14. SAVE MODEL
# =========================================

joblib.dump(
    rf_model,
    "data/random_forest_model.pkl"
)

joblib.dump(
    preprocessor,
    "data/preprocessor.pkl"
)


print("\nModel saved successfully!")


# =========================================
# 15. SAVE PEAK RESULTS
# =========================================

peak_comparison.to_csv(
    "data/peak_evaluation.csv",
    index=False
)

print(
    "Peak evaluation saved to "
    "data/peak_evaluation.csv"
)