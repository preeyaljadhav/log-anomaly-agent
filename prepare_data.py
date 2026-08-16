# prepare_data.py
# Goal: turn the string sequences into number lists, attach labels,
# and split into training (normal only) and test sets.

import pandas as pd
import re
import numpy as np

print("Loading data...")
traces = pd.read_csv("data/Event_traces.csv")
labels = pd.read_csv("data/anomaly_label.csv")

# --- Step A: attach the Normal/Anomaly label to each block ---
# Both files share BlockId, so we merge them on that column.
data = traces.merge(labels, on="BlockId")
print("Merged shape:", data.shape)

# --- Step B: convert the "Features" string into a list of numbers ---
def parse_sequence(text):
    # text looks like "[E5, E22, E5, ...]"
    # Find every number that follows an 'E' and turn it into an int.
    numbers = re.findall(r"E(\d+)", text)
    return [int(n) for n in numbers]

print("Converting sequences to numbers... (may take a moment)")
data["sequence"] = data["Features"].apply(parse_sequence)

# --- Step C: quick check that it worked ---
print("\nFirst block's sequence (first 20 events):")
print(data["sequence"].iloc[0][:20])
print("Length of first block's sequence:", len(data["sequence"].iloc[0]))

# --- Step D: use the merged label column ---
# After merging, the true label is in "Label_y" (from anomaly_label.csv).
print("\nColumns after merge:", list(data.columns))