# test_ollama.py
# Goal: prove two things before we build anything real.
#   1. LangChain can talk to the local Ollama model.
#   2. The model actually calls tools when given one.

from langchain_ollama import ChatOllama
from langchain_core.tools import tool

MODEL = "qwen3:8b"

# ---------------------------------------------------------------
# TEST 1 — can we get a plain answer back?
# ---------------------------------------------------------------
print("Test 1: plain conversation")
print("  (first run is slow — the model has to load into memory)")

llm = ChatOllama(model=MODEL, temperature=0)

reply = llm.invoke("Reply with exactly this and nothing else: CONNECTION OK")
print("  model said:", repr(reply.content))

# ---------------------------------------------------------------
# TEST 2 — does it use a tool when given one?
# ---------------------------------------------------------------
print("\nTest 2: tool calling")


@tool
def count_events(block_id: str) -> int:
    """Return how many log events a given block contains."""
    # Fake data — we only care whether the model CALLS this,
    # not what it returns.
    return 42


llm_with_tools = llm.bind_tools([count_events])

reply = llm_with_tools.invoke(
    "How many events does block blk_123 contain? Use the tool."
)

if reply.tool_calls:
    print("  tool calls made:")
    for call in reply.tool_calls:
        print(f"    name: {call['name']}")
        print(f"    args: {call['args']}")
    print("\n  SUCCESS — the model uses tools correctly.")
else:
    print("  NO TOOL CALLS. The model replied with text instead:")
    print("   ", repr(reply.content[:300]))
    print("\n  This needs fixing before we build the agent.")

print("\nDone.")