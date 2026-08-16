# Agentic Log Anomaly Detection & Root-Cause Analysis

An LSTM autoencoder that detects failures in Hadoop (HDFS) system logs by learning
only what *normal* looks like — and flagging anything it can't reconstruct.

Trained on the public [Loghub](https://github.com/logpai/loghub) HDFS benchmark:
575,061 labelled block sequences, of which 16,838 are genuine failures.

---

## The idea

Most anomaly detectors are shown examples of failures and learn to recognise them.
This one is never shown a single failure.

Instead it is trained *only* on normal log sequences, learning to compress each
50-step sequence down to 16 numbers and rebuild it. After enough practice it
reconstructs normal sequences accurately.

When an anomalous sequence arrives, the reconstruction fails — and the size of that
failure (the reconstruction error) is the anomaly signal.

This matters because failures are rare, varied, and unpredictable, while "normal"
is abundant and consistent. A model that learns normal generalises to failure modes
it has never encountered.

---

## Results

Evaluated on 128,483 held-out blocks (111,645 normal, 16,838 anomalous) that the
model never saw during training.

**Reconstruction error separates the two classes cleanly:**

|                | median error | mean error |
|----------------|--------------|------------|
| Normal blocks  | 8.43         | 9.34       |
| Anomaly blocks | 33.40        | 36.14      |

Roughly a 4× separation — achieved without the model ever being shown a labelled anomaly.

**Detection performance across alarm thresholds.** The threshold is set as a
percentile of reconstruction error on the *training* data only — the labels are
never used to choose it.

| Threshold | Caught | Missed | False alarms | Precision | Recall | F1        |
|-----------|--------|--------|--------------|-----------|--------|-----------|
| 50th      | 13,964 | 2,874  | 22,005       | 0.388     | 0.829  | 0.529     |
| **75th**  | 12,757 | 4,081  | 1,906        | **0.870** | **0.758** | **0.810** |
| 90th      | 11,952 | 4,886  | 856          | 0.933     | 0.710  | 0.806     |
| 95th      | 11,543 | 5,295  | 708          | 0.942     | 0.686  | 0.794     |
| 99th      | 10,651 | 6,187  | 408          | 0.963     | 0.633  | 0.764     |

The 75th percentile is used as the operating point: **75.8% of real failures caught
at 87.0% precision**, with false alarms on 1.7% of healthy blocks.

---

## Training notes

Training initially suffered a **gradient explosion** in epoch 5 — the loss had fallen
cleanly from 42.8 to 8.6 over four epochs, then a small number of pathological batches
produced gradients large enough to undo much of the learned state, with the loss
spiking from ~6.9 to ~12.8 before slowly recovering.

Three fixes were applied:

- **Gradient clipping** (`clip_grad_norm_`, max norm 1.0) — caps the magnitude of any
  single update so one bad batch cannot destabilise the model
- **Windowed loss reporting** — reporting the mean over the last 20 batches rather than
  a cumulative running mean, so spikes are visible rather than smoothed away
- **Best-model checkpointing** — the saved model is now the best epoch, not the last.
  Previously the run saved its *post-spike* state, discarding a better earlier model.

Training is stable after these changes: worst-batch loss stays within ~25% of the
epoch mean, versus several multiples before.

---

## What the model actually detects

Translating a flagged block back into readable log events shows the model is
responding to real failure structure, not just sequence length.

The highest-scoring block in the test set (error 276 against a threshold of 19.3)
contains two explicit `Got exception while serving` events, several
replicate → transfer → delete repair cycles, and ends with the block being added to
the invalid set and deleted. A textbook failed write with repeated unsuccessful recovery.

By contrast, the mildest false alarm (error 19.3555, a hair over the 19.3499 threshold)
is a clean 13-event write with no exceptions at all — correctly benign, just marginally
over the line.

---

## Pipeline

| Script | Purpose |
|--------|---------|
| `prepare_data.py` | Merge event traces with the ground-truth labels |
| `split_data.py` | Split into normal-only training set and mixed test set |
| `inspect_lengths.py` | Examine sequence length distribution to choose the window size |
| `make_tensors.py` | Pad/truncate to 50 steps, convert to PyTorch tensors |
| `model.py` | LSTM autoencoder definition (50 → 16 → 50) |
| `train.py` | Training loop with gradient clipping and checkpointing |
| `evaluate.py` | Reconstruction-error scoring, threshold sweep, precision/recall |
| `flag_blocks.py` | Persist flagged blocks with IDs and event sequences |
| `event_dictionary.py` | Translate numeric event IDs into readable log templates |

---

## Setup

```bash
python -m venv venv
source venv/bin/activate          # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

Download the HDFS dataset from [Loghub](https://github.com/logpai/loghub) and place
`Event_traces.csv`, `anomaly_label.csv`, and `HDFS.log_templates.csv` in a `data/`
folder. (Data files are excluded from this repo due to size.)

Then run in order:

```bash
python prepare_data.py
python split_data.py
python make_tensors.py
python train.py          # ~2.5 min on CPU
python evaluate.py
python flag_blocks.py
python event_dictionary.py
```

---

## Known limitations

Documented deliberately — these are real and affect how the numbers should be read.

**Padding inflates the error signal.** Sequences shorter than 50 events are
zero-padded, and the model is scored on reconstructing that padding. Zeros are
trivially easy to predict, which lowers the error for short blocks and means part of
the normal/anomaly separation may reflect length rather than content. The five
highest-scoring blocks all have 48–56 events, consistent with this. A masked loss
that ignores padded positions would isolate the true signal.

**The train/test split is not shuffled.** `split_data.py` takes the first 80% of
normal blocks for training and the remainder for testing, in file order. The effect
is visible: at the 50th-percentile threshold, 50% of training blocks exceed it by
definition, but only 19.7% of held-out normals do — the two groups are not drawn from
the same distribution. The test blocks are still genuinely unseen, but threshold
calibration is optimistic. Shuffling before splitting would fix this.

**Event IDs are treated as continuous values.** Event `E10` enters the network as the
number 10, implying it is "twice" `E5` and larger than `E2`. These are categorical
identifiers with no ordering. An embedding layer would represent them correctly and
is the most likely source of further improvement.

---

## Status

The detection pipeline is complete and evaluated.

The agent diagnosis layer — LangChain tool-using agents that read a flagged block's
event sequence and generate a root-cause summary — is in progress. The event
dictionary that underpins it is built; the tools and agent are next.

---

