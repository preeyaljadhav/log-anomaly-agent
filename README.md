# Agentic Log Anomaly Detection & Root-Cause Analysis

An LSTM autoencoder that detects failures in Hadoop (HDFS) system logs by learning
only what *normal* looks like — paired with a local LLM agent that reads the flagged
blocks and explains what went wrong.

Trained on the public [Loghub](https://github.com/logpai/loghub) HDFS benchmark:
575,061 labelled block sequences, of which 16,838 are genuine failures.

**Detection → scoring → flagging → agent diagnosis, in one command.**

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

A detector alone only produces a number, though. The second half of this project
turns that number into an explanation an engineer can act on.

---

## Detection results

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

The 75th percentile is the operating point: **75.8% of real failures caught at
87.0% precision**, with false alarms on 1.7% of healthy blocks.

Scoring all 128,483 blocks takes about 15 seconds on an M4 CPU.

---

## The agent layer

Flagged blocks are handed to a **Qwen3 8B** model running locally via
[Ollama](https://ollama.com), wired up with LangChain. It investigates using six
tools and writes a structured root-cause summary.

Everything runs on-device — no API keys, no cost, no data leaving the machine.

**The tools** (`agent_tools.py`):

| Tool | Returns |
|------|---------|
| `get_block_summary` | Anomaly score, threshold, ratio, event count |
| `get_block_events` | Full event sequence translated to English |
| `check_error_events` | Which known errors occur, and at which positions |
| `explain_event` | The meaning of one event code |
| `list_error_events` | The eight events that always indicate failure |
| `get_healthy_example` | A typical normal block, for comparison |

**Two design rules:**

1. **Tools return facts, never verdicts.** No tool concludes anything. The agent
   has to interpret the evidence, otherwise it would just be parroting hardcoded logic.
2. **The ground-truth label is never exposed.** `agent_tools.py` strips `true_label`
   when loading flagged blocks. The agent cannot see whether a block is really
   broken, so its diagnoses mean something.

**The agent loop** (`diagnose.py`) is written out explicitly rather than using a
prebuilt helper: send the model the task, run whatever tools it asks for, feed the
results back, repeat until it stops asking and writes its report. A step limit
prevents runaway loops.

### Example output

A high-severity block:

```
ERROR EVENTS FOUND: E4 x2 (Got exception while serving)
LIKELY CAUSE: The block failed to serve data to clients, prompting replication
  retries. The high anomaly score suggests the event sequence deviated
  significantly from normal patterns.
SEVERITY: high (score 276 is 14.3x the threshold, with critical E4 errors)
SUGGESTED CHECK: Inspect the datanodes involved in serving this block for
  network issues, disk I/O problems, or client-side connectivity failures.
```

And a borderline one, scoring 0.0001 above the threshold:

```
ERROR EVENTS FOUND: None.
LIKELY CAUSE: The LSTM autoencoder flagged the block due to unusual patterns in
  packet handling (multiple E13/E11), but no actual errors occurred. The score is
  barely above threshold, suggesting a potential false positive.
SEVERITY: low (score is 0.0001 above threshold, no errors found)
```

Correctly calling a false positive a false positive is the behaviour that separates
a diagnostic tool from one that generates alarming text on demand.

See `incident_report.md` for full generated output.

---

## Development notes

### Gradient explosion during training

The loss fell cleanly from 42.8 to 8.6 over four epochs, then in epoch 5 a small
number of pathological batches produced gradients large enough to undo much of the
learned state — the loss spiked from ~6.9 to ~12.8 before slowly recovering.

Three fixes:

- **Gradient clipping** (`clip_grad_norm_`, max norm 1.0) — caps any single update
  so one bad batch cannot destabilise the model
- **Windowed loss reporting** — the mean over the last 20 batches rather than a
  cumulative running mean, so spikes are visible rather than smoothed away
- **Best-model checkpointing** — the saved model is the best epoch, not the last.
  The original run saved its *post-spike* state, discarding a better earlier model

Training is stable after these changes: worst-batch loss stays within ~25% of the
epoch mean, versus several multiples before.

### Moving judgement out of the model

The agent's first version misclassified `E21` (deleting block file) as an error,
even though the tool output listed the eight real error events and E21 was not
among them. A normal block ends with E21 as routine cleanup, so this would have
produced false diagnoses.

Rather than writing a sterner prompt and hoping, the check was moved into a
deterministic tool. `check_error_events` scans the sequence in Python and reports
exactly which errors occur and where. The misclassification disappeared, and the
agent gained position data it had previously lacked — revealing repair cycles
(`E25 ask to replicate` → `E18 starting transfer`) that it had missed entirely.

The general principle: **if a step can be done reliably in code, don't leave it to
the model.** Reserve the model for what it is actually good at, which is writing
the explanation.

---

## Pipeline

| Script | Purpose |
|--------|---------|
| `prepare_data.py` | Merge event traces with the ground-truth labels |
| `explore_data.py` | Initial inspection of the raw dataset |
| `split_data.py` | Split into normal-only training set and mixed test set |
| `inspect_lengths.py` | Examine sequence length distribution to choose the window size |
| `make_tensors.py` | Pad/truncate to 50 steps, convert to PyTorch tensors |
| `model.py` | LSTM autoencoder definition (50 → 16 → 50) |
| `train.py` | Training loop with gradient clipping and checkpointing |
| `evaluate.py` | Reconstruction-error scoring, threshold sweep, precision/recall |
| `flag_blocks.py` | Persist flagged blocks with IDs and event sequences |
| `event_dictionary.py` | Translate numeric event IDs into readable log templates |
| `agent_tools.py` | The six tools the agent can call |
| `diagnose.py` | The agent loop — investigates one block, writes a report |
| `pipeline.py` | End to end: score → flag → diagnose → `incident_report.md` |
| `test_ollama.py` | Smoke test for the Ollama connection and tool calling |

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

For the agent layer, install [Ollama](https://ollama.com) and pull the model:

```bash
ollama pull qwen3:8b        # ~5.2 GB, needs ~16 GB RAM to run comfortably
python test_ollama.py       # confirms the connection and tool calling work
```

Then run the detection pipeline in order:

```bash
python prepare_data.py
python split_data.py
python make_tensors.py
python train.py          # ~2.5 min on CPU
python evaluate.py
```

Or run scoring through diagnosis in one command:

```bash
python pipeline.py       # ~6 min, mostly LLM inference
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

**The agent has not been evaluated at scale.** Diagnoses have been inspected
manually on a handful of blocks, not scored systematically against the labels.
Each diagnosis takes 85–140 seconds on CPU, so evaluating thousands would need
either a faster model or batching. The tool interface is also deliberately simplified
for an 8B local model — a larger model would need less scaffolding.

**This runs on a benchmark dataset, not a live stream.** The pipeline processes a
fixed batch of historical logs. Real incident triage would need streaming ingestion,
alert deduplication, and integration with an on-call system.