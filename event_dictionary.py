# event_dictionary.py
# Goal: translate event numbers (5, 22, 26...) into readable English,
# so the agent can reason about what actually happened in a block.

import re
import pandas as pd

TEMPLATES_PATH = "data/HDFS.log_templates.csv"


def clean_template(text):
    """Tidy a raw template into a readable phrase.

    Raw:   '[*]Verification succeeded for[*]'
    Clean: 'Verification succeeded for <value>'
    """
    # Replace each [*] placeholder with something more readable
    text = text.replace("[*]", " <value> ")
    # Collapse runs of whitespace into single spaces
    text = re.sub(r"\s+", " ", text).strip()
    # A leading or trailing placeholder adds nothing — drop it
    if text.startswith("<value>"):
        text = text[len("<value>"):].strip()
    if text.endswith("<value>"):
        text = text[:-len("<value>")].strip()
    return text


def load_event_dictionary(path=TEMPLATES_PATH):
    """Return {event_number: description}, e.g. {2: 'Verification succeeded for'}"""
    table = pd.read_csv(path)

    dictionary = {}
    for _, row in table.iterrows():
        event_id = str(row["EventId"]).strip()      # e.g. 'E2'
        number = int(event_id.lstrip("Ee"))         # e.g. 2
        dictionary[number] = clean_template(str(row["EventTemplate"]))

    return dictionary


def describe_event(number, dictionary):
    """One event, as text. Handles padding zeros and unknown codes."""
    if number == 0:
        return "(padding — not a real event)"
    return dictionary.get(number, f"(unknown event E{number})")


def describe_sequence(events, dictionary, collapse_repeats=True):
    """Turn a whole block's event list into a numbered, readable story.

    collapse_repeats=True folds runs of the same event into 'x3' style
    notes, which keeps long blocks readable.
    """
    lines = []
    position = 1
    index = 0

    while index < len(events):
        event = events[index]

        # How many times does this event repeat right here?
        run = 1
        if collapse_repeats:
            while index + run < len(events) and events[index + run] == event:
                run += 1

        text = describe_event(event, dictionary)
        repeat_note = f"  (x{run})" if run > 1 else ""
        lines.append(f"  {position:>2}. E{event}: {text}{repeat_note}")

        position += 1
        index += run

    return "\n".join(lines)


# ---------------------------------------------------------------
# Quick test: run this file directly to see the dictionary
# and a real flagged block translated into English.
# ---------------------------------------------------------------
if __name__ == "__main__":
    import json

    dictionary = load_event_dictionary()
    print(f"Loaded {len(dictionary)} event descriptions.\n")

    print("The full vocabulary:")
    for number in sorted(dictionary):
        print(f"  E{number:<3} {dictionary[number]}")

    # Now translate the worst-scoring flagged block
    try:
        with open("data/flagged_blocks.json") as f:
            flagged = json.load(f)
    except FileNotFoundError:
        print("\n(no flagged_blocks.json yet — run flag_blocks.py first)")
        raise SystemExit

    worst = flagged[0]
    print("\n" + "=" * 60)
    print(f"WORST-SCORING BLOCK: {worst['block_id']}")
    print(f"error {worst['error']}  (alarm level {worst['threshold']})")
    print(f"{worst['event_count']} events   truth: {worst['true_label']}")
    print("=" * 60)
    print(describe_sequence(worst["events"], dictionary))

    # And a healthy one for comparison, if we can find a low-scoring normal
    healthy = [b for b in flagged if b["true_label"] == "Normal"]
    if healthy:
        calm = healthy[-1]     # the mildest false alarm
        print("\n" + "=" * 60)
        print(f"FOR CONTRAST — a NORMAL block that was flagged: {calm['block_id']}")
        print(f"error {calm['error']}   {calm['event_count']} events")
        print("=" * 60)
        print(describe_sequence(calm["events"], dictionary))