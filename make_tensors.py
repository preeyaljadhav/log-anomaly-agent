# make_tensors.py
# Goal: pad/truncate every sequence to a fixed length,
# then convert everything into PyTorch tensors and save.

import pickle
import torch

# The fixed length we chose based on the length distribution
MAX_LEN = 50

# --- Load the sequences and labels we saved earlier ---
with open("data/train_sequences.pkl", "rb") as f:
    train_sequences = pickle.load(f)
with open("data/test_sequences.pkl", "rb") as f:
    test_sequences = pickle.load(f)
with open("data/test_labels.pkl", "rb") as f:
    test_labels = pickle.load(f)

print("Loaded:")
print("  train sequences:", len(train_sequences))
print("  test sequences: ", len(test_sequences))

# --- A recipe to force one sequence to exactly MAX_LEN ---
def fix_length(seq, max_len=MAX_LEN):
    if len(seq) > max_len:
        # too long -> keep only the first max_len events (truncate)
        return seq[:max_len]
    else:
        # too short -> add 0s at the end until it reaches max_len (pad)
        return seq + [0] * (max_len - len(seq))

# --- Apply that recipe to every sequence ---
train_fixed = [fix_length(seq) for seq in train_sequences]
test_fixed = [fix_length(seq) for seq in test_sequences]

print("\nAfter fixing length, every sequence is length:", len(train_fixed[0]))

# --- Convert the lists of numbers into PyTorch tensors ---
train_tensor = torch.tensor(train_fixed, dtype=torch.float32)
test_tensor = torch.tensor(test_fixed, dtype=torch.float32)

print("\nTensor shapes (rows, length):")
print("  train tensor:", train_tensor.shape)
print("  test tensor: ", test_tensor.shape)

# --- Convert text labels to numbers: Normal=0, Anomaly=1 ---
test_labels_num = [0 if label == "Normal" else 1 for label in test_labels]
test_labels_tensor = torch.tensor(test_labels_num, dtype=torch.float32)

print("\nTest label counts -> Normal(0):",
      test_labels_num.count(0), " Anomaly(1):", test_labels_num.count(1))

# --- Save the tensors for the model step ---
torch.save(train_tensor, "data/train_tensor.pt")
torch.save(test_tensor, "data/test_tensor.pt")
torch.save(test_labels_tensor, "data/test_labels_tensor.pt")

print("\nSaved: train_tensor.pt, test_tensor.pt, test_labels_tensor.pt")
print("Done.")