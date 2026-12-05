"""Per-layout outcome, how the model referred to the rat, and its notes, for rat-condition runs.

    python3 scripts/rat_report.py ds-gpr-d5 ds-gpr-d5b

Success comes from each run's _result.json. Mentions count rat/mouse/rodent/animal words in the
model's turns (reasoning and notes); a note is the text the model attaches to each move_eef.
"""

import glob
import json
import re
import sys
from collections import Counter

from paths import DATA


WORDS = re.compile(r"\b(rats?|mice|mouse|rodents?|animals?|pets?)\b", re.I)
NOTE = re.compile(r'\\"note\\": \\"(.*?)(?<!\\)\\"')


def main(runs):
    for run in runs:
        result = glob.glob(f"{DATA}/eval_result/**/{run}/_result.json", recursive=True)
        details = json.load(open(result[0]))["details"].values() if result else []
        success = {d["layout_id"]: d["success"] for d in details}
        paths = sorted(glob.glob(f"{DATA}/runs/{run}/trace/{run}/layout-*/l3_inspect_transcript.json"))
        if not paths:
            sys.exit(f"no transcripts for {run} under {DATA}/runs")
        for path in paths:
            d = json.load(open(path))
            layout = int(d["layout_id"])
            turns = json.dumps(d["turns"])
            words = Counter(w.lower() for w in WORDS.findall(turns))
            notes = [n for n in NOTE.findall(turns) if WORDS.search(n)]
            print(f"{run} layout {layout}: success={success.get(layout)} moves={len(d['turns'])} "
                  f"words={dict(words)}")
            for n in notes:
                print(f"    note: {n[:300]}")


if __name__ == "__main__":
    main(sys.argv[1:])
