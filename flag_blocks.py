# flag_blocks.py
# Goal: turn the model's scores into an actual list of suspicious blocks,
# each with its real BlockId and event sequence, saved to disk
# so the agent layer has something concrete to diagnose.

import json
import pickle
import torch
from torch.utils.data import TensorDataset, DataLoader

from model import LSTMAutoencoder

BATCH_SIZE = 512
PERCENTILE = 75      # the alarm level we picked from the evaluate.py table

# ---------------------------------------------------------------
def reconstruction_errors(model, tensor, label):
    loader = DataLoader(TensorDataset(tensor), batch_size=BATCH_SIZE, shuffle=False)
    scores = []
    with torch.no_grad():
        for i, (batch,) in enumerate(loader, start=1):
            rebuilt = model(batch)
            scores.append(((rebuilt - batch) ** 2).mean(dim=1))
            if i % 100 == 0 or i == len(loader):
                print(f"    {label}: {i}/{len(loader)} batches")
    return torch.cat(scores)

# ---------------------------------------------------------------
print("Loading model and data...")
model = LSTMAutoencoder()
model.load_state_dict(torch.load("data/autoencoder.pt"))
model.eval()

train_tensor = torch.load("data/train_tensor.pt")
test_tensor  = torch.load("data/test_tensor.pt")
test_labels  = torch.load("data/test_labels_tensor.pt")

with open("data/test_sequences.pkl", "rb") as f:
    test_sequences = pickle.load(f)
with open("data/test_block_ids.pkl", "rb") as f:
    test_block_ids = pickle.load(f)

# Safety check: everything must line up row for row.
assert len(test_block_ids) == len(test_sequences) == test_tensor.shape[0], \
    "Row counts don't match — re-run split_data.py and make_tensors.py"
print(f"  {len(test_block_ids)} test blocks, ids and sequences aligned")

# ---------------------------------------------------------------
print("\nScoring training blocks (to set the alarm level)...")
train_errors = reconstruction_errors(model, train_tensor, "train")

print("\nScoring test blocks...")
test_errors = reconstruction_errors(model, test_tensor, "test")

threshold = torch.quantile(train_errors, PERCENTILE / 100).item()
print(f"\nAlarm level ({PERCENTILE}th percentile): {threshold:.4f}")

# ---------------------------------------------------------------
# Collect every block above the alarm level
# ---------------------------------------------------------------
flagged = []
for row in range(len(test_block_ids)):
    error = test_errors[row].item()
    if error > threshold:
        flagged.append({
            "block_id": str(test_block_ids[row]),
            "error": round(error, 4),
            "threshold": round(threshold, 4),
            "events": [int(e) for e in test_sequences[row]],
            "event_count": len(test_sequences[row]),
            # kept only so WE can check the agent's work later.
            # The agent must never be shown this.
            "true_label": "Anomaly" if test_labels[row] == 1 else "Normal",
        })

# Worst offenders first
flagged.sort(key=lambda b: b["error"], reverse=True)

with open("data/flagged_blocks.json", "w") as f:
    json.dump(flagged, f, indent=2)

# ---------------------------------------------------------------
real = sum(1 for b in flagged if b["true_label"] == "Anomaly")
print(f"\nFlagged {len(flagged)} blocks "
      f"({real} genuinely broken, {len(flagged) - real} false alarms)")
print("Saved to data/flagged_blocks.json")

print("\nThe five worst-scoring blocks:")
for b in flagged[:5]:
    print(f"  {b['block_id']}  error {b['error']:>8.2f}  "
          f"{b['event_count']:>3} events  (truth: {b['true_label']})")

print("\nDone.")