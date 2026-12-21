"""Sum API cost (each call's usage.cost) over every L3 transcript under the directories given. Prints dollars."""
import json
import pathlib
import sys


def transcripts():
    """Every transcript path, rescanned if a resume moves a directory mid-scan."""
    for _ in range(5):
        try:
            return [p for root in sys.argv[1:] for p in pathlib.Path(root).rglob("l3_inspect_transcript.json")]
        except FileNotFoundError:
            continue
    raise SystemExit("spend.py: directories kept moving under the scan")


total = 0.0
for path in transcripts():
    try:
        d = json.loads(path.read_text())
    except (OSError, ValueError):
        continue  # mid-write; picked up on the next poll
    for t in d.get("turns", []):
        for c in t.get("llm_calls", []):
            total += (c.get("usage") or {}).get("cost") or 0.0
print(f"{total:.4f}")
