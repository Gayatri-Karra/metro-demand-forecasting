import streamlit as st
import pandas as pd
import sqlite3
import joblib
import matplotlib.pyplot as plt


# ============================================================
# PAGE CONFIG
# ============================================================

st.set_page_config(
    page_title="Metro Demand Forecast",
    page_icon="🚇",
    layout="wide"
)


# ============================================================
# STYLING
# ============================================================

st.markdown(
    """
    <style>

    .block-container {
        max-width: 1150px;
        padding-top: 2rem;
        padding-bottom: 2rem;
    }

    .subtitle {
        color: #8f949e;
        font-size: 14px;
        margin-bottom: 25px;
    }

    

    </style>
    """,
    unsafe_allow_html=True
)


# ============================================================
# LOAD DATA — CACHED
# ============================================================

@st.cache_data
def load_data():

    connection = sqlite3.connect(
        "data/metro.db"
    )

    data = pd.read_sql_query(
        "SELECT * FROM ridership",
        connection
    )

    connection.close()

    data["BUSINESS DATE"] = pd.to_datetime(
        data["BUSINESS DATE"]
    )

    return data


# ============================================================
# LOAD MODEL — CACHED
# ============================================================

@st.cache_resource
def load_model():

    model = joblib.load(
        "data/random_forest_model_compressed.pkl"
    )

    preprocessor = joblib.load(
        "data/preprocessor.pkl"
    )

    return model, preprocessor


df = load_data()

model, preprocessor = load_model()


# ============================================================
# HEADER
# ============================================================

st.title("🚇 Metro Demand Forecast")

st.markdown(
    """
    <div class="subtitle">
    Discover when your metro station is expected to be busiest.
    </div>
    """,
    unsafe_allow_html=True
)


# ============================================================
# STATION MAP
# ============================================================

station_map = {}

for station in df["STATION"].unique():

    if "-" in station:

        display_name = station.split(
            "-",
            1
        )[1]

    else:

        display_name = station

    station_map[display_name] = station


# ============================================================
# INPUTS
# ============================================================

col1, col2 = st.columns(2)


with col1:

    selected_display_station = st.selectbox(
        "📍 Select Station",
        sorted(station_map.keys())
    )

    selected_station = station_map[
        selected_display_station
    ]


with col2:

    selected_date = st.date_input(
        "📅 Select Date",
        value=pd.Timestamp(
            "2025-10-15"
        ).date()
    )

    selected_date = pd.Timestamp(
        selected_date
    )


# ============================================================
# DATE INFORMATION
# ============================================================

day_name = selected_date.strftime(
    "%A"
)

day_number = selected_date.dayofweek

is_weekend = int(
    day_number >= 5
)


# Current known holidays
known_holidays = {
    pd.Timestamp("2025-08-15"),
    pd.Timestamp("2025-09-05")
}


is_holiday = int(
    selected_date in known_holidays
)


if is_holiday:

    day_type = "🇮🇳 Holiday"

elif is_weekend:

    day_type = "🗓️ Weekend"

else:

    day_type = "💼 Weekday"


# ============================================================
# DAY DISPLAY
# ============================================================

st.write("")

col1, col2 = st.columns(2)


with col1:

    st.caption("Day")

    st.subheader(
        day_name
    )


with col2:

    st.caption("Day Type")

    st.subheader(
        day_type
    )


# ============================================================
# FUTURE FORECAST FUNCTION
# ============================================================
@st.cache_data
def cached_forecast(future_date, station):
    return generate_forecast(future_date, station)

def generate_forecast(
    future_date,
    station
):

    day_of_week = (
        future_date.dayofweek
    )

    weekend = int(
        day_of_week >= 5
    )

    holiday = int(
        future_date in known_holidays
    )


    station_data = df[
        df["STATION"] == station
    ].copy()


    rows = []


    for hour in range(24):


        # ----------------------------------------------------
        # SAME WEEKDAY / SAME HOUR
        # ----------------------------------------------------

        same_weekday = station_data[
            (
                station_data[
                    "HOUR_NUMBER"
                ]
                == hour
            )
            &
            (
                station_data[
                    "DAY_OF_WEEK"
                ]
                == day_of_week
            )
        ]


        if not same_weekday.empty:

            previous_week = (
                same_weekday[
                    "PASSENGERS"
                ]
                .tail(6)
                .mean()
            )

        else:

            previous_week = 0


        # ----------------------------------------------------
        # SAME HOUR HISTORICAL PATTERN
        # ----------------------------------------------------

        same_hour = station_data[
            station_data[
                "HOUR_NUMBER"
            ]
            == hour
        ]


        if not same_hour.empty:

            previous_day = (
                same_hour[
                    "PASSENGERS"
                ]
                .tail(7)
                .mean()
            )

        else:

            previous_day = 0


        # ----------------------------------------------------
        # PREVIOUS HOUR
        # ----------------------------------------------------

        previous_hour_number = max(
            hour - 1,
            0
        )


        previous_hour_data = station_data[
            station_data[
                "HOUR_NUMBER"
            ]
            == previous_hour_number
        ]


        if not previous_hour_data.empty:

            previous_hour = (
                previous_hour_data[
                    "PASSENGERS"
                ]
                .tail(7)
                .mean()
            )

        else:

            previous_hour = 0


        # ----------------------------------------------------
        # MISSING VALUES
        # ----------------------------------------------------

        if pd.isna(previous_hour):
            previous_hour = 0

        if pd.isna(previous_day):
            previous_day = 0

        if pd.isna(previous_week):
            previous_week = 0


        rows.append(
            {
                "STATION":
                    station,

                "HOUR_NUMBER":
                    hour,

                "DAY_OF_WEEK":
                    day_of_week,

                "IS_WEEKEND":
                    weekend,

                "IS_HOLIDAY":
                    holiday,

                "PREVIOUS_HOUR_PASSENGERS":
                    previous_hour,

                "PREVIOUS_DAY_SAME_HOUR":
                    previous_day,

                "PREVIOUS_WEEK_SAME_HOUR":
                    previous_week
            }
        )


    future = pd.DataFrame(
        rows
    )


    # --------------------------------------------------------
    # MODEL FEATURES
    # --------------------------------------------------------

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


    # --------------------------------------------------------
    # TRANSFORM
    # --------------------------------------------------------

    X_processed = (
        preprocessor.transform(X)
    )


    # --------------------------------------------------------
    # PREDICTION
    # --------------------------------------------------------

    future[
        "PREDICTED_PASSENGERS"
    ] = model.predict(
        X_processed
    )


    # --------------------------------------------------------
    # SMOOTHING
    # --------------------------------------------------------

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


    return future


# ============================================================
# GENERATE FORECAST AUTOMATICALLY
# ============================================================

with st.spinner(
    "Preparing forecast..."
):

    forecast = cached_forecast(
        selected_date,
        selected_station
    )


# ============================================================
# FIND PEAK
# ============================================================

peak_index = (
    forecast[
        "SMOOTHED_PREDICTION"
    ].idxmax()
)


peak_hour = int(
    forecast.loc[
        peak_index,
        "HOUR_NUMBER"
    ]
)


# ============================================================
# FORMAT TIME
# ============================================================

def format_time(hour):

    start = (
        pd.Timestamp("2025-01-01")
        + pd.Timedelta(
            hours=int(hour)
        )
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


peak_time = format_time(
    peak_hour
)


# ============================================================
# EXPECTED BUSIEST PERIOD
# ============================================================

st.write("")

st.subheader(
    "🔥 Expected Busiest Period"
)


with st.container(border=True):

    st.markdown(
        f"## {peak_time}"
    )

    st.caption(
        "The station is expected to be busiest during this period."
    )

# ============================================================
# RELATIVE DEMAND
# ============================================================

maximum = forecast[
    "SMOOTHED_PREDICTION"
].max()


if maximum > 0:

    forecast[
        "RELATIVE_DEMAND"
    ] = (
        forecast[
            "SMOOTHED_PREDICTION"
        ]
        / maximum
        * 100
    )

else:

    forecast[
        "RELATIVE_DEMAND"
    ] = 0


# ============================================================
# GRAPH
# ============================================================

st.subheader(
    "📈 Busiest Times of the Day"
)

st.caption(
    "The graph shows when demand is expected "
    "to be higher or lower throughout the day."
)

fig, ax = plt.subplots(figsize=(10, 4))

ax.plot(
    forecast["HOUR_NUMBER"],
    forecast["RELATIVE_DEMAND"],
    marker="o",
    linewidth=2
)

ax.scatter(
    peak_hour,
    100,
    s=100,
    zorder=5
)

hour_labels = [
    "12 AM", "1 AM", "2 AM", "3 AM",
    "4 AM", "5 AM", "6 AM", "7 AM",
    "8 AM", "9 AM", "10 AM", "11 AM",
    "12 PM", "1 PM", "2 PM", "3 PM",
    "4 PM", "5 PM", "6 PM", "7 PM",
    "8 PM", "9 PM", "10 PM", "11 PM"
]

ax.set_xticks(range(24))
ax.set_xticklabels(
    hour_labels,
    rotation=45,
    fontsize=8
)

ax.set_xlabel("Time of day")
ax.set_ylabel("Expected activity")

ax.set_ylim(0, 110)

ax.grid(alpha=0.2)

fig.tight_layout()

st.pyplot(
    fig,
    width="stretch"
)

plt.close(fig)



# ============================================================
# ABOUT
# ============================================================

with st.expander(
    "ℹ️ About this forecast"
):

    st.write(
        "The forecast uses historical metro demand "
        "patterns together with the selected time, "
        "day of the week, weekend/holiday information, "
        "and recent station demand patterns."
    )


# ============================================================
# FOOTER
# ============================================================

st.caption(
    "Metro Demand Forecast • Prototype"
)