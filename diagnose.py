# diagnose.py
# Goal: given a flagged block, let the model investigate it using the
# tools and write a root-cause summary.
#
# The agent loop is written out by hand rather than using a prebuilt
# helper, so every step is visible and explainable.

import sys
from langchain_ollama import ChatOllama
from langchain_core.messages import SystemMessage, HumanMessage, ToolMessage

from agent_tools import ALL_TOOLS

MODEL = "qwen3:8b"
MAX_STEPS = 8          # safety limit so it can't loop forever

# ---------------------------------------------------------------
# The agent's job description.
# Kept concrete and short — small models follow specific
# instructions far better than open-ended ones.
# ---------------------------------------------------------------
SYSTEM_PROMPT = """You are an SRE assistant diagnosing alerts from a Hadoop \
(HDFS) log anomaly detector.

An LSTM autoencoder flagged a block because it could not reconstruct its \
event sequence. Your job is to work out WHY, using the tools available.

Method:
1. Call get_block_summary to see how severe the alert is.
2. Call get_block_events to read what actually happened.
3. Call list_error_events to see which events are known failures.
4. Check whether any of those error events appear in the block.
5. Call get_healthy_example if you need to compare against normal.

Then write a short report in exactly this format:

WHAT HAPPENED: two or three sentences describing the sequence of events.
ERROR EVENTS FOUND: list them, or state that there were none.
LIKELY CAUSE: one or two sentences.
SEVERITY: high, medium or low, with a brief reason.
SUGGESTED CHECK: one concrete thing an engineer should look at.

Rules:
- Base everything on tool output. Never invent events or numbers.
- Note that blocks being deleted at the end is NORMAL cleanup, not a failure.
- A score only slightly above the threshold may well be a false alarm. Say so.
"""


def diagnose(block_id: str, verbose: bool = True) -> str:
    """Run the agent loop on one block and return its final report."""

    llm = ChatOllama(model=MODEL, temperature=0)
    llm_with_tools = llm.bind_tools(ALL_TOOLS)

    # Look tools up by name when the model asks for them
    tools_by_name = {t.name: t for t in ALL_TOOLS}

    messages = [
        SystemMessage(content=SYSTEM_PROMPT),
        HumanMessage(content=f"Diagnose block {block_id}."),
    ]

    for step in range(1, MAX_STEPS + 1):
        response = llm_with_tools.invoke(messages)
        messages.append(response)

        # No tool calls means the model is finished and has written its report
        if not response.tool_calls:
            if verbose:
                print(f"\n[step {step}] final answer\n")
            return response.content

        # Otherwise, run each tool it asked for and hand back the results
        for call in response.tool_calls:
            name = call["name"]
            args = call["args"]

            if verbose:
                print(f"[step {step}] calling {name}({args})")

            tool = tools_by_name.get(name)
            if tool is None:
                result = f"ERROR: no tool named {name}"
            else:
                try:
                    result = tool.invoke(args)
                except Exception as e:
                    # Hand the error back so the agent can recover
                    result = f"ERROR running {name}: {e}"

            messages.append(
                ToolMessage(content=str(result), tool_call_id=call["id"])
            )

    return ("Stopped after the maximum number of steps without a final "
            "report. The model may be looping.")


# ---------------------------------------------------------------
if __name__ == "__main__":
    # Use the block id given on the command line, or default to the
    # worst-scoring one.
    if len(sys.argv) > 1:
        block_id = sys.argv[1]
    else:
        from agent_tools import _flagged_list
        block_id = _flagged_list[0]["block_id"]

    print(f"Diagnosing {block_id}")
    print("(first call is slow while the model loads)\n")

    report = diagnose(block_id)

    print("=" * 60)
    print(report)
    print("=" * 60)