# explore_data.py
# Goal: open the HDFS data files and look at what's inside.

import pandas as pd

# --- Load the two main files ---
print("Loading data... (this may take a few seconds)")

traces = pd.read_csv("data/Event_traces.csv")
labels = pd.read_csv("data/anomaly_label.csv")

# --- Look at the event traces ---
print("\n========== EVENT TRACES ==========")
print("Shape (rows, columns):", traces.shape)
print("\nColumn names:", list(traces.columns))
print("\nFirst 5 rows:")
print(traces.head())

# --- Look at the labels ---
print("\n========== ANOMALY LABELS ==========")
print("Shape (rows, columns):", labels.shape)
print("\nColumn names:", list(labels.columns))
print("\nFirst 5 rows:")
print(labels.head())

# --- How many normal vs anomaly? ---
print("\n========== LABEL COUNTS ==========")
print(labels["Label"].value_counts())

# --- Inspect the Features column closely ---
print("\n========== FEATURES COLUMN DETAIL ==========")
first_features = traces["Features"].iloc[0]
print("Value:", first_features)
print("Python type:", type(first_features))