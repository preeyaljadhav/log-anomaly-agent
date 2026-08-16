# evaluate.py
# Goal: finally test the model. Feed it blocks it has never seen,
# see which ones it struggles to rebuild, and check those guesses
# against the human answer key.

import torch
from torch.utils.data import TensorDataset, DataLoader

from model import LSTMAutoencoder

BATCH_SIZE = 512
PERCENTILE = 95     # the alarm level — explained in the chat

# ---------------------------------------------------------------
# Helper 1: give every sequence a "how badly did I rebuild this" score
# ---------------------------------------------------------------
def reconstruction_errors(model, tensor, label):
    loader = DataLoader(TensorDataset(tensor), batch_size=BATCH_SIZE, shuffle=False)
    scores = []
    with torch.no_grad():                    # not learning now, just looking
        for i, (batch,) in enumerate(loader, start=1):
            rebuilt = model(batch)
            # average squared gap, per sequence (not per batch)
            per_sequence = ((rebuilt - batch) ** 2).mean(dim=1)
            scores.append(per_sequence)
            if i % 100 == 0 or i == len(loader):
                print(f"    {label}: {i}/{len(loader)} batches")
    return torch.cat(scores)

# ---------------------------------------------------------------
# Helper 2: score the guesses at one alarm level
# ---------------------------------------------------------------
def score_guesses(errors, labels, threshold):
    guesses = (errors > threshold).float()

    caught  = int(((guesses == 1) & (labels == 1)).sum())   # anomaly, flagged
    missed  = int(((guesses == 0) & (labels == 1)).sum())   # anomaly, not flagged
    false_alarm = int(((guesses == 1) & (labels == 0)).sum())  # normal, flagged
    left_alone  = int(((guesses == 0) & (labels == 0)).sum())  # normal, not flagged

    precision = caught / (caught + false_alarm) if (caught + false_alarm) else 0.0
    recall    = caught / (caught + missed) if (caught + missed) else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) else 0.0

    return caught, missed, false_alarm, left_alone, precision, recall, f1

# ---------------------------------------------------------------
# Load everything
# ---------------------------------------------------------------
print("Loading the trained model...")
model = LSTMAutoencoder()
model.load_state_dict(torch.load("data/autoencoder.pt"))
model.eval()                                 # switch out of training mode

train_tensor = torch.load("data/train_tensor.pt")
test_tensor  = torch.load("data/test_tensor.pt")
test_labels  = torch.load("data/test_labels_tensor.pt")

print("  test set:", tuple(test_tensor.shape))
print("  of which anomalies:", int(test_labels.sum()))

# ---------------------------------------------------------------
# Score everything
# ---------------------------------------------------------------
print("\nScoring the training blocks (to decide the alarm level)...")
train_errors = reconstruction_errors(model, train_tensor, "train")

print("\nScoring the test blocks (the real exam)...")
test_errors = reconstruction_errors(model, test_tensor, "test")

# ---------------------------------------------------------------
# The single most important check: is there a gap?
# ---------------------------------------------------------------
normal_errors  = test_errors[test_labels == 0]
anomaly_errors = test_errors[test_labels == 1]

print("\n=== Does the model actually find anomalies harder? ===")
print(f"  average error on NORMAL  blocks: {normal_errors.mean():.4f}")
print(f"  average error on ANOMALY blocks: {anomaly_errors.mean():.4f}")
print(f"  median  error on NORMAL  blocks: {normal_errors.median():.4f}")
print(f"  median  error on ANOMALY blocks: {anomaly_errors.median():.4f}")

# ---------------------------------------------------------------
# Pick an alarm level from the TRAINING errors only.
# (We must not peek at the answer key to choose it.)
# ---------------------------------------------------------------
threshold = torch.quantile(train_errors, PERCENTILE / 100).item()

print(f"\n=== Results at the {PERCENTILE}th percentile "
      f"(alarm level = {threshold:.4f}) ===")

caught, missed, false_alarm, left_alone, precision, recall, f1 = \
    score_guesses(test_errors, test_labels, threshold)

print(f"  anomalies caught        : {caught}")
print(f"  anomalies missed        : {missed}")
print(f"  false alarms            : {false_alarm}")
print(f"  normal, correctly quiet : {left_alone}")
print(f"\n  precision : {precision:.3f}   (of the blocks it flagged, this fraction were real)")
print(f"  recall    : {recall:.3f}   (of all real anomalies, this fraction were caught)")
print(f"  f1        : {f1:.3f}   (a single blended score)")

# ---------------------------------------------------------------
# Try several alarm levels, so we can see the trade-off
# ---------------------------------------------------------------
print("\n=== Same model, different alarm levels ===")
print(f"  {'level':>7} {'caught':>8} {'missed':>8} {'false':>9} "
      f"{'precision':>10} {'recall':>8} {'f1':>7}")

for p in [50, 75, 90, 95, 99]:
    t = torch.quantile(train_errors, p / 100).item()
    c, m, fa, la, pr, rc, f = score_guesses(test_errors, test_labels, t)
    print(f"  {p:>6}% {c:>8} {m:>8} {fa:>9} {pr:>10.3f} {rc:>8.3f} {f:>7.3f}")

print("\nDone.")