import pandas as pd
import sqlite3
import joblib
import sys


# ============================================================
# 1. INPUT
# ============================================================

if len(sys.argv) < 3:
    print(
        'Usage: python data/future_predict.py '
        '"YYYY-MM-DD" "Station Name"'
    )
    sys.exit()


future_date = pd.Timestamp(sys.argv[1])
station = sys.argv[2]


# ============================================================
# 2. LOAD DATA
# ============================================================

connection = sqlite3.connect(
    "data/metro.db"
)

df = pd.read_sql_query(
    "SELECT * FROM ridership",
    connection
)

connection.close()

df["BUSINESS DATE"] = pd.to_datetime(
    df["BUSINESS DATE"]
)


# ============================================================
# 3. CHECK STATION
# ============================================================

if station not in df["STATION"].unique():

    print("\nStation not found.")
    print("\nAvailable stations:")

    for s in sorted(df["STATION"].unique()):
        print(s)

    sys.exit()


# ============================================================
# 4. LOAD MODEL
# ============================================================

model = joblib.load(
    "data/random_forest_model_compressed.pkl"
)

preprocessor = joblib.load(
    "data/preprocessor.pkl"
)


# ============================================================
# 5. FUTURE DATE INFORMATION
# ============================================================

day_of_week = future_date.dayofweek

is_weekend = int(
    day_of_week >= 5
)


# Known holidays in our current dataset
known_holidays = {
    pd.Timestamp("2025-08-15"),
    pd.Timestamp("2025-09-05")
}

is_holiday = int(
    future_date in known_holidays
)


# ============================================================
# 6. STATION DATA
# ============================================================

station_data = df[
    df["STATION"] == station
].copy()


station_data = station_data.sort_values(
    "BUSINESS DATE"
)


# ============================================================
# 7. CREATE FUTURE FEATURES
# ============================================================

future_rows = []


for hour in range(24):

    # --------------------------------------------------------
    # PREVIOUS HOUR
    # --------------------------------------------------------
    #
    # Use historical observations of this station/hour.
    # Prefer the same type of day.
    #

    same_day_type = station_data[
        (
            station_data["HOUR_NUMBER"]
            == max(hour - 1, 0)
        )
        &
        (
            station_data["DAY_OF_WEEK"]
            == day_of_week
        )
    ]

    if len(same_day_type) > 0:

        previous_hour = (
            same_day_type[
                "PASSENGERS"
            ]
            .tail(5)
            .mean()
        )

    else:

        previous_hour = (
            station_data[
                station_data["HOUR_NUMBER"]
                == max(hour - 1, 0)
            ]["PASSENGERS"]
            .tail(5)
            .mean()
        )


    # --------------------------------------------------------
    # PREVIOUS DAY — SAME HOUR
    # --------------------------------------------------------
    #
    # Look at the historical day immediately before
    # dates in our dataset that have the same weekday
    # pattern.
    #

    previous_day_candidates = station_data[
        station_data["HOUR_NUMBER"] == hour
    ].copy()

    if len(previous_day_candidates) > 0:

        previous_day = (
            previous_day_candidates[
                "PASSENGERS"
            ]
            .tail(7)
            .mean()
        )

    else:

        previous_day = 0


    # --------------------------------------------------------
    # PREVIOUS WEEK — SAME HOUR
    # --------------------------------------------------------
    #
    # Most useful historical comparison:
    # same station + same weekday + same hour.
    #

    same_weekday = station_data[
        (
            station_data["HOUR_NUMBER"]
            == hour
        )
        &
        (
            station_data["DAY_OF_WEEK"]
            == day_of_week
        )
    ]

    if len(same_weekday) > 0:

        previous_week = (
            same_weekday[
                "PASSENGERS"
            ]
            .tail(6)
            .mean()
        )

    else:

        previous_week = 0


    # --------------------------------------------------------
    # SAFETY FOR MISSING VALUES
    # --------------------------------------------------------

    if pd.isna(previous_hour):
        previous_hour = 0

    if pd.isna(previous_day):
        previous_day = 0

    if pd.isna(previous_week):
        previous_week = 0


    future_rows.append(
        {
            "STATION": station,
            "HOUR_NUMBER": hour,
            "DAY_OF_WEEK": day_of_week,
            "IS_WEEKEND": is_weekend,
            "IS_HOLIDAY": is_holiday,
            "PREVIOUS_HOUR_PASSENGERS":
                previous_hour,
            "PREVIOUS_DAY_SAME_HOUR":
                previous_day,
            "PREVIOUS_WEEK_SAME_HOUR":
                previous_week
        }
    )


future = pd.DataFrame(
    future_rows
)


# ============================================================
# 8. MODEL FEATURES
# ============================================================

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


X = future[
    features
]


# ============================================================
# 9. PROCESS
# ============================================================

X_processed = preprocessor.transform(
    X
)


# ============================================================
# 10. PREDICT
# ============================================================

future[
    "PREDICTED_PASSENGERS"
] = model.predict(
    X_processed
)


# ============================================================
# 11. SMOOTH
# ============================================================

future[
    "SMOOTHED_PREDICTION"
] = (
    future[
        "PREDICTED_PASSENGERS"
    ]
    .rolling(
        window=3,
        center=True,
        min_periods=1
    )
    .mean()
)


# ============================================================
# 12. FIND PEAK
# ============================================================

peak_index = future[
    "SMOOTHED_PREDICTION"
].idxmax()


peak_hour = int(
    future.loc[
        peak_index,
        "HOUR_NUMBER"
    ]
)


# ============================================================
# 13. FORMAT TIME
# ============================================================

def format_time(hour):

    start = pd.Timestamp(
        "2025-01-01"
    ) + pd.Timedelta(
        hours=int(hour)
    )

    end = start + pd.Timedelta(
        hours=1
    )

    start_text = (
        start.strftime("%I:%M %p")
        .lstrip("0")
    )

    end_text = (
        end.strftime("%I:%M %p")
        .lstrip("0")
    )

    return (
        f"{start_text} – {end_text}"
    )


# ============================================================
# 14. OUTPUT
# ============================================================

print()
print("=" * 55)
print("FUTURE METRO DEMAND FORECAST")
print("=" * 55)

print(
    "Station:",
    station
)

print(
    "Date:",
    future_date.strftime("%Y-%m-%d")
)

print(
    "Day:",
    future_date.strftime("%A")
)

print(
    "Weekend:",
    "Yes" if is_weekend else "No"
)

print(
    "Holiday:",
    "Yes" if is_holiday else "No"
)

print()
print(
    "Expected busiest period:"
)

print(
    format_time(peak_hour)
)

print("=" * 55)


# ============================================================
# SAVE
# ============================================================

future.to_csv(
    "data/future_forecast.csv",
    index=False
)

print(
    "\nForecast saved to:"
)

print(
    "data/future_forecast.csv"
)