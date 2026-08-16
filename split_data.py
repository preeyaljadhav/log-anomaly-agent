# split_data.py
# Goal: split blocks into a training set (normal only)
# and a test set (leftover normal + all anomalies), then save them.

import pandas as pd
import re
import pickle

print("Loading and preparing data...")
traces = pd.read_csv("data/Event_traces.csv")
labels = pd.read_csv("data/anomaly_label.csv")
data = traces.merge(labels, on="BlockId")

# Convert the text sequences into number lists (same recipe as before)
def parse_sequence(text):
    numbers = re.findall(r"E(\d+)", text)
    return [int(n) for n in numbers]

data["sequence"] = data["Features"].apply(parse_sequence)

# --- Separate into normal and anomaly groups ---
# The true label is in "Label_y": values are "Normal" or "Anomaly".
normal_blocks = data[data["Label_y"] == "Normal"]
anomaly_blocks = data[data["Label_y"] == "Anomaly"]

print("Total normal blocks:", len(normal_blocks))
print("Total anomaly blocks:", len(anomaly_blocks))

# --- Build the training set: 80% of the normal blocks ---
# We train ONLY on normal data, so the model learns "what normal looks like".
n_train = int(len(normal_blocks) * 0.8)
train_normal = normal_blocks.iloc[:n_train]

# --- Build the test set: leftover 20% normal + ALL anomalies ---
test_normal = normal_blocks.iloc[n_train:]
test_blocks = pd.concat([test_normal, anomaly_blocks])

print("\nTraining set (normal only):", len(train_normal))
print("Test set (normal + anomaly):", len(test_blocks))

# --- Save just the pieces we need: the sequences and the labels ---
train_sequences = train_normal["sequence"].tolist()
test_sequences = test_blocks["sequence"].tolist()
test_labels = test_blocks["Label_y"].tolist()

test_block_ids = test_blocks["BlockId"].tolist()

with open("data/train_sequences.pkl", "wb") as f:
    pickle.dump(train_sequences, f)
with open("data/test_sequences.pkl", "wb") as f:
    pickle.dump(test_sequences, f)
with open("data/test_labels.pkl", "wb") as f:
    pickle.dump(test_labels, f)
with open("data/test_block_ids.pkl", "wb") as f:
    pickle.dump(test_block_ids, f)

print("\nSaved: train_sequences.pkl, test_sequences.pkl, test_labels.pkl")
print("Done.")