# agent_tools.py
# Goal: the toolbox the diagnosis agent can reach for.
#
# Design rule: every tool returns FACTS, never verdicts.
# Anything that can be checked reliably in code IS checked in code,
# so the model never has to make a judgement Python can make for it.
# Nothing here ever exposes the ground-truth label.

import json
import pickle
from langchain_core.tools import tool

from event_dictionary import (
    load_event_dictionary,
    describe_event,
    describe_sequence,
)

EVENTS = load_event_dictionary()

with open("data/flagged_blocks.json") as f:
    _flagged_list = json.load(f)

# true_label deliberately dropped — the agent must not see the answer key.
FLAGGED = {
    b["block_id"]: {
        "error": b["error"],
        "threshold": b["threshold"],
        "events": b["events"],
        "event_count": b["event_count"],
    }
    for b in _flagged_list
}

# Events that are failures by definition, from the HDFS template vocabulary.
ERROR_EVENTS = [4, 7, 10, 12, 14, 17, 20, 29]

# Repair behaviour: the system reacting to a problem.
# Not failures themselves, but repeated cycles indicate trouble.
REPAIR_EVENTS = [25, 18]


# ---------------------------------------------------------------
# TOOL 1 — the alert itself
# ---------------------------------------------------------------
@tool
def get_block_summary(block_id: str) -> str:
    """Get the anomaly score for a flagged block: how badly the detector
    struggled to reconstruct it, the alarm threshold, and how many events
    the block contains. Use this first to judge how severe an alert is."""
    block = FLAGGED.get(block_id)
    if block is None:
        return f"No flagged block with id {block_id}."

    ratio = block["error"] / block["threshold"]
    return (
        f"Block {block_id}\n"
        f"  anomaly score: {block['error']}\n"
        f"  alarm threshold: {block['threshold']}\n"
        f"  that is {ratio:.1f}x the threshold\n"
        f"  events in block: {block['event_count']}"
    )


# ---------------------------------------------------------------
# TOOL 2 — what actually happened
# ---------------------------------------------------------------
@tool
def get_block_events(block_id: str) -> str:
    """Get the full sequence of log events for a flagged block, in order,
    translated into readable English. This is the primary evidence for
    diagnosing what went wrong."""
    block = FLAGGED.get(block_id)
    if block is None:
        return f"No flagged block with id {block_id}."

    return (
        f"Event sequence for {block_id} "
        f"({block['event_count']} events):\n"
        + describe_sequence(block["events"], EVENTS)
    )


# ---------------------------------------------------------------
# TOOL 3 — the authoritative error check (NEW)
# ---------------------------------------------------------------
@tool
def check_error_events(block_id: str) -> str:
    """Check which known error events actually occur in a block, and where.
    This is the authoritative answer on whether a block contains errors.
    Use this instead of deciding for yourself which events are errors."""
    block = FLAGGED.get(block_id)
    if block is None:
        return f"No flagged block with id {block_id}."

    events = block["events"]

    # Deterministic scan — positions are 1-indexed for readability
    found = {}
    for position, event in enumerate(events, start=1):
        if event in ERROR_EVENTS:
            found.setdefault(event, []).append(position)

    repairs = {}
    for position, event in enumerate(events, start=1):
        if event in REPAIR_EVENTS:
            repairs.setdefault(event, []).append(position)

    lines = [f"Error check for {block_id}:"]

    if not found:
        lines.append("  NO known error events occur in this block.")
    else:
        total = sum(len(p) for p in found.values())
        lines.append(f"  {total} error event(s) found:")
        for event in sorted(found):
            positions = found[event]
            lines.append(
                f"    E{event} x{len(positions)} "
                f"at position(s) {positions}: "
                f"{describe_event(event, EVENTS)}"
            )

    if repairs:
        lines.append("  Repair activity (system reacting to a problem):")
        for event in sorted(repairs):
            positions = repairs[event]
            lines.append(
                f"    E{event} x{len(positions)} "
                f"at position(s) {positions}: "
                f"{describe_event(event, EVENTS)}"
            )
    else:
        lines.append("  No repair activity.")

    return "\n".join(lines)


# ---------------------------------------------------------------
# TOOL 4 — what a single code means
# ---------------------------------------------------------------
@tool
def explain_event(event_number: int) -> str:
    """Look up what a single HDFS log event code means, for example 4 for E4.
    Use when you need the meaning of one specific event."""
    return f"E{event_number}: {describe_event(event_number, EVENTS)}"


# ---------------------------------------------------------------
# TOOL 5 — the checklist of known failures
# ---------------------------------------------------------------
@tool
def list_error_events() -> str:
    """List the HDFS log events that always indicate a failure, such as
    exceptions and timeouts. Only events on this list count as errors."""
    lines = ["Events that always indicate trouble:"]
    for number in ERROR_EVENTS:
        lines.append(f"  E{number}: {describe_event(number, EVENTS)}")
    lines.append("Any event NOT on this list is normal behaviour, "
                 "including E21 (deleting block file) and "
                 "E23 (added to invalidSet), which are routine cleanup.")
    return "\n".join(lines)


# ---------------------------------------------------------------
# TOOL 6 — what normal looks like
# ---------------------------------------------------------------
_healthy_cache = None


@tool
def get_healthy_example() -> str:
    """Show a typical healthy block's event sequence, for comparison.
    Use this when you need to judge how a flagged block differs from
    normal behaviour."""
    global _healthy_cache
    if _healthy_cache is None:
        with open("data/train_sequences.pkl", "rb") as f:
            train = pickle.load(f)
        by_length = sorted(train, key=len)
        _healthy_cache = by_length[len(by_length) // 2]

    return (
        f"A typical healthy block ({len(_healthy_cache)} events):\n"
        + describe_sequence(_healthy_cache, EVENTS)
    )


ALL_TOOLS = [
    get_block_summary,
    get_block_events,
    check_error_events,
    explain_event,
    list_error_events,
    get_healthy_example,
]


# ---------------------------------------------------------------
if __name__ == "__main__":
    print(f"Loaded {len(FLAGGED)} flagged blocks")
    print(f"Tools available: {[t.name for t in ALL_TOOLS]}")

    worst = _flagged_list[0]["block_id"]
    mild = min(_flagged_list, key=lambda b: b["error"])["block_id"]

    print(f"\n--- check_error_events on worst block {worst} ---")
    print(check_error_events.invoke({"block_id": worst}))

    print(f"\n--- check_error_events on mildest block {mild} ---")
    print(check_error_events.invoke({"block_id": mild}))

    print("\nDone.")