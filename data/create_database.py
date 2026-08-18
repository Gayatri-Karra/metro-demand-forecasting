import pandas as pd
import sqlite3


# Load our cleaned dataset
df = pd.read_csv("data/prepared_data.csv")

# Connect to SQLite database
connection = sqlite3.connect("data/metro.db")

# Store the dataframe as a SQL table
df.to_sql(
    "ridership",
    connection,
    if_exists="replace",
    index=False
)

connection.close()

print("Database created successfully!")
print("Table: ridership")
print("Rows:", len(df))