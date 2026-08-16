# inspect_lengths.py
# Goal: look at how long the sequences are, so we can pick a
# sensible fixed length for the model.

import pickle
import numpy as np

# Load the training sequences we saved earlier
with open("data/train_sequences.pkl", "rb") as f:
    train_sequences = pickle.load(f)

print("Number of training sequences:", len(train_sequences))

# Measure the length of every sequence
lengths = [len(seq) for seq in train_sequences]
lengths = np.array(lengths)

# Show us the distribution
print("\n--- Sequence length statistics ---")
print("Shortest:", lengths.min())
print("Longest:", lengths.max())
print("Average:", round(lengths.mean(), 1))
print("Median (middle value):", int(np.median(lengths)))

# What length would cover most sequences?
print("\n--- Coverage percentiles ---")
print("50% of sequences are <=", int(np.percentile(lengths, 50)), "events")
print("90% of sequences are <=", int(np.percentile(lengths, 90)), "events")
print("95% of sequences are <=", int(np.percentile(lengths, 95)), "events")
print("99% of sequences are <=", int(np.percentile(lengths, 99)), "events")