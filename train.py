# train.py
# Goal: teach the autoencoder what "normal" log sequences look like,
# by making it practice squeezing-and-rebuilding them over and over.

import time
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader

from model import LSTMAutoencoder

# ---------------------------------------------------------------
# SETTINGS
# ---------------------------------------------------------------
SUBSET_SIZE = None      # use only this many sequences. None = use all of them.
EPOCHS = 5              # how many full passes over the data
BATCH_SIZE = 256        # how many sequences it studies before each correction
LEARNING_RATE = 0.001   # how big a correction it makes each time
CLIP = 1.0              # NEW: the safety limit on how big a correction can be
# ---------------------------------------------------------------

torch.manual_seed(42)

# --- Load the training data we prepared in make_tensors.py ---
print("Loading training tensor...")
train_tensor = torch.load("data/train_tensor.pt")
print("  full training set:", tuple(train_tensor.shape))

if SUBSET_SIZE is not None:
    train_tensor = train_tensor[:SUBSET_SIZE]
    print("  using a subset for this run:", tuple(train_tensor.shape))

# --- Set up the batch feeder ---
dataset = TensorDataset(train_tensor)
loader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True)
print("  batches per epoch:", len(loader))

# --- Build the three things training needs ---
model = LSTMAutoencoder()               # the student
loss_function = nn.MSELoss()            # the grader
optimizer = torch.optim.Adam(           # the coach
    model.parameters(), lr=LEARNING_RATE
)

print("\nStarting training...")
model.train()
run_start = time.time()

# Track the best epoch so we only ever save an improvement.
best_loss = float("inf")
best_epoch = None

for epoch in range(EPOCHS):
    epoch_total = 0.0
    recent = []            # losses since the last progress print
    worst_batch = 0.0      # the single worst batch this epoch
    epoch_start = time.time()

    for batch_number, (batch,) in enumerate(loader, start=1):

        # 1. ASK: the model rebuilds the sequences it was given
        rebuilt = model(batch)

        # 2. GRADE: how far off was the rebuild from the original?
        loss = loss_function(rebuilt, batch)

        # 3. LEARN: clear old corrections, work out new ones,
        #    cap them so no single batch can wreck the model, then apply.
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), CLIP)   # NEW
        optimizer.step()

        value = loss.item()
        epoch_total += value
        recent.append(value)
        worst_batch = max(worst_batch, value)

        # Progress report: the average of the LAST 20 batches only,
        # so a spike shows up instead of being hidden.
        if batch_number % 20 == 0 or batch_number == len(loader):
            window = sum(recent) / len(recent)
            print(f"  epoch {epoch + 1}/{EPOCHS}"
                  f"  batch {batch_number}/{len(loader)}"
                  f"  recent loss {window:.4f}")
            recent = []

    epoch_loss = epoch_total / len(loader)
    epoch_time = time.time() - epoch_start
    print(f"Epoch {epoch + 1} done — average loss {epoch_loss:.4f}"
          f"   worst batch {worst_batch:.4f}   ({epoch_time:.1f}s)")

    # --- Only save if this epoch actually improved on the best so far ---
    if epoch_loss < best_loss:
        best_loss = epoch_loss
        best_epoch = epoch + 1
        torch.save(model.state_dict(), "data/autoencoder.pt")
        print("    best so far — saved to data/autoencoder.pt")
    else:
        print(f"    worse than epoch {best_epoch} ({best_loss:.4f})"
              f" — keeping the earlier saved model")

print(f"\nTotal training time: {time.time() - run_start:.1f}s")
print(f"Best epoch: {best_epoch}  (average loss {best_loss:.4f})")
print("The saved model in data/autoencoder.pt is from that epoch.")
print("Done.")