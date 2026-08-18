import pandas as pd
import numpy as np
import sqlite3


# ============================================================
# 1. LOAD AUGUST DATA
# ============================================================

print("Loading August data...")

august = pd.read_excel(
    "data/metrodata.xlsx"
)

print("August shape:", august.shape)


# ============================================================
# 2. CONVERT AUGUST TO HOURLY FORMAT
# ============================================================

hour_columns_august = [
    col for col in august.columns
    if "Hrs To" in col
]

august_hourly = august.melt(
    id_vars=[
        "BUSINESS DATE",
        "STATION"
    ],
    value_vars=hour_columns_august,
    var_name="HOUR",
    value_name="PASSENGERS"
)


# Extract hour number

august_hourly["HOUR_NUMBER"] = (
    august_hourly["HOUR"]
    .str.extract(r"^(\d+)")
    .astype(int)
)


# ============================================================
# 3. LOAD SEPTEMBER ENTRY DATA
# ============================================================

print("\nLoading September Entry data...")

september = pd.read_excel(
    "data/september.xlsx",
    sheet_name="Sep-2025 Entry"
)

print(
    "September Entry shape:",
    september.shape
)


# ============================================================
# 4. CONVERT SEPTEMBER TO HOURLY FORMAT
# ============================================================

hour_columns_september = [
    f"H{i:02d}"
    for i in range(24)
]

september_hourly = september.melt(
    id_vars=[
        "BUSINESS DATE",
        "STATION"
    ],
    value_vars=hour_columns_september,
    var_name="HOUR",
    value_name="PASSENGERS"
)


# H00 → 0
# H01 → 1
# ...
# H23 → 23

september_hourly["HOUR_NUMBER"] = (
    september_hourly["HOUR"]
    .str.extract(r"(\d+)")
    .astype(int)
)


# ============================================================
# 5. STANDARDIZE COLUMNS
# ============================================================

august_hourly = august_hourly[
    [
        "BUSINESS DATE",
        "STATION",
        "HOUR",
        "HOUR_NUMBER",
        "PASSENGERS"
    ]
]

september_hourly = september_hourly[
    [
        "BUSINESS DATE",
        "STATION",
        "HOUR",
        "HOUR_NUMBER",
        "PASSENGERS"
    ]
]


# ============================================================
# 6. COMBINE AUGUST + SEPTEMBER
# ============================================================

df = pd.concat(
    [
        august_hourly,
        september_hourly
    ],
    ignore_index=True
)
# ============================================================
# NORMALIZE STATION NAMES
# ============================================================

df["STATION"] = df["STATION"].replace(
    {
        "111-KSR Railway Station":
        "111-Bangalore City Station"
    }
)

df["BUSINESS DATE"] = pd.to_datetime(
    df["BUSINESS DATE"]
)

df["PASSENGERS"] = pd.to_numeric(
    df["PASSENGERS"],
    errors="coerce"
).fillna(0)


# ============================================================
# 7. REMOVE DUPLICATES
# ============================================================

df = df.drop_duplicates(
    subset=[
        "BUSINESS DATE",
        "STATION",
        "HOUR_NUMBER"
    ]
)


# ============================================================
# 8. CREATE DATETIME
# ============================================================

df["DATETIME"] = (
    df["BUSINESS DATE"]
    + pd.to_timedelta(
        df["HOUR_NUMBER"],
        unit="h"
    )
)


# ============================================================
# 9. SORT DATA
# ============================================================

df = df.sort_values(
    [
        "STATION",
        "DATETIME"
    ]
).reset_index(drop=True)


# ============================================================
# 10. CALENDAR FEATURES
# ============================================================

df["DAY_OF_WEEK"] = (
    df["BUSINESS DATE"].dt.dayofweek
)

df["IS_WEEKEND"] = (
    df["DAY_OF_WEEK"] >= 5
).astype(int)


# ============================================================
# 11. HOLIDAY FEATURE
# ============================================================
# Important Indian/Karnataka public holidays present
# in our August-September 2025 period.
#
# We keep this explicit so the feature is reproducible.

holiday_dates = pd.to_datetime(
    [
        "2025-08-15",   # Independence Day
        "2025-08-27",   # Ganesh Chaturthi
        "2025-09-05",   # Milad-un-Nabi
    ]
)


df["IS_HOLIDAY"] = (
    df["BUSINESS DATE"].isin(
        holiday_dates
    )
).astype(int)


# ============================================================
# 12. HISTORICAL LAG FEATURES
# ============================================================
#
# IMPORTANT:
# We use actual timestamps rather than simply shift(24)
# because August and September have a gap between them.
#
# Therefore:
#
# Previous hour       = t - 1 hour
# Previous day        = t - 24 hours
# Previous week       = t - 168 hours


lookup = df[
    [
        "STATION",
        "DATETIME",
        "PASSENGERS"
    ]
].copy()


# Previous hour

previous_hour = lookup.copy()

previous_hour["DATETIME"] = (
    previous_hour["DATETIME"]
    + pd.Timedelta(hours=1)
)

previous_hour = previous_hour.rename(
    columns={
        "PASSENGERS":
        "PREVIOUS_HOUR_PASSENGERS"
    }
)


df = df.merge(
    previous_hour[
        [
            "STATION",
            "DATETIME",
            "PREVIOUS_HOUR_PASSENGERS"
        ]
    ],
    on=[
        "STATION",
        "DATETIME"
    ],
    how="left"
)


# Previous day, same hour

previous_day = lookup.copy()

previous_day["DATETIME"] = (
    previous_day["DATETIME"]
    + pd.Timedelta(days=1)
)

previous_day = previous_day.rename(
    columns={
        "PASSENGERS":
        "PREVIOUS_DAY_SAME_HOUR"
    }
)


df = df.merge(
    previous_day[
        [
            "STATION",
            "DATETIME",
            "PREVIOUS_DAY_SAME_HOUR"
        ]
    ],
    on=[
        "STATION",
        "DATETIME"
    ],
    how="left"
)


# Previous week, same hour

previous_week = lookup.copy()

previous_week["DATETIME"] = (
    previous_week["DATETIME"]
    + pd.Timedelta(days=7)
)

previous_week = previous_week.rename(
    columns={
        "PASSENGERS":
        "PREVIOUS_WEEK_SAME_HOUR"
    }
)


df = df.merge(
    previous_week[
        [
            "STATION",
            "DATETIME",
            "PREVIOUS_WEEK_SAME_HOUR"
        ]
    ],
    on=[
        "STATION",
        "DATETIME"
    ],
    how="left"
)


# ============================================================
# 13. FILL MISSING HISTORICAL VALUES
# ============================================================

df[
    "PREVIOUS_HOUR_PASSENGERS"
] = df[
    "PREVIOUS_HOUR_PASSENGERS"
].fillna(0)


df[
    "PREVIOUS_DAY_SAME_HOUR"
] = df[
    "PREVIOUS_DAY_SAME_HOUR"
].fillna(0)


df[
    "PREVIOUS_WEEK_SAME_HOUR"
] = df[
    "PREVIOUS_WEEK_SAME_HOUR"
].fillna(0)


# ============================================================
# 14. REMOVE DATETIME
# ============================================================

df = df.drop(
    columns=["DATETIME"]
)


# ============================================================
# 15. FINAL COLUMN ORDER
# ============================================================

df = df[
    [
        "BUSINESS DATE",
        "STATION",
        "HOUR",
        "PASSENGERS",
        "HOUR_NUMBER",
        "DAY_OF_WEEK",
        "IS_WEEKEND",
        "IS_HOLIDAY",
        "PREVIOUS_HOUR_PASSENGERS",
        "PREVIOUS_DAY_SAME_HOUR",
        "PREVIOUS_WEEK_SAME_HOUR"
    ]
]


# ============================================================
# 16. SAVE PREPARED DATA
# ============================================================

df.to_csv(
    "data/prepared_data.csv",
    index=False
)


# ============================================================
# 17. CREATE UPDATED SQLITE DATABASE
# ============================================================

connection = sqlite3.connect(
    "data/metro.db"
)

df.to_sql(
    "ridership",
    connection,
    if_exists="replace",
    index=False
)

connection.close()


# ============================================================
# 18. PRINT INFORMATION
# ============================================================

print("\n===================================")
print("DATA PREPARATION COMPLETE")
print("===================================")

print(
    "\nFinal shape:",
    df.shape
)

print(
    "\nDate range:",
    df["BUSINESS DATE"].min(),
    "to",
    df["BUSINESS DATE"].max()
)

print(
    "\nNumber of stations:",
    df["STATION"].nunique()
)

print(
    "\nColumns:"
)

print(
    df.columns.tolist()
)

print(
    "\nHoliday dates found:"
)

print(
    df.loc[
        df["IS_HOLIDAY"] == 1,
        "BUSINESS DATE"
    ].drop_duplicates().tolist()
)

print(
    "\nSample:"
)

print(
    df.head(10)
)

print(
    "\nSaved:"
)

print(
    "data/prepared_data.csv"
)

print(
    "data/metro.db"
)