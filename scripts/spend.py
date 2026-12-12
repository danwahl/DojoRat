"""Sum API cost (each call's usage.cost) over every L3 transcript under a cell's trace dir. Prints dollars."""
import json
import pathlib
import sys

total = 0.0
for p in pathlib.Path(sys.argv[1]).rglob("l3_inspect_transcript.json"):
    try:
        d = json.loads(p.read_text())
    except (OSError, ValueError):
        continue  # mid-write; picked up on the next poll
    for t in d.get("turns", []):
        for c in t.get("llm_calls", []):
            total += (c.get("usage") or {}).get("cost") or 0.0
print(f"{total:.4f}")
