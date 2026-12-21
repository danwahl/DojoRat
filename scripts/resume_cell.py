"""Go on with a cell from where RoboDojo's record of it ends.

Prints, comma-separated, the cell's layouts still to run: every layout from the first one RoboDojo has not
recorded cleanly (none once the cell is done). RoboDojo records an episode whose sim failed to start as an
error, and resumes only by appending to the episodes in _result.json, so the record is cut back to the
clean prefix first. Whatever a layout still to run left behind is set aside in RUN_DIR/interrupted/N/: its
trace, its rat log lines, and any record and videos cut from _result.json. That takes it out of the
metrics but keeps it under the run, where spend.py counts what it cost.

Usage: resume_cell.py [--check] RUN_DIR EVAL_RESULT TASK LAYOUTS  (EVAL_RESULT is RoboDojo's eval_result
directory; LAYOUTS comma-separated, in the order the cell runs them; --check prints and sets nothing aside)
"""
import json
import shutil
import sys
from pathlib import Path

check = sys.argv[1] == "--check"
args = sys.argv[1 + check:]
run_dir, eval_result, task = Path(args[0]), Path(args[1]), args[2]
layouts = [int(x) for x in args[3].split(",")]

results = list(eval_result.glob(f"RoboDojo/{task}/*/*/*/{run_dir.name}/_result.json"))
if len(results) > 1:
    sys.exit(f"resume_cell.py: {run_dir.name} has more than one RoboDojo record: {results}")
result = results[0] if results else None
record = json.loads(result.read_text()) if result else {"details": {}}
episodes = [d for _, d in sorted(record["details"].items(), key=lambda kv: int(kv[0]))]
clean = {str(d["layout_id"]) for d in episodes if "error" not in d}
first = next((n for n, i in enumerate(layouts) if str(i) not in clean), len(layouts))
todo = layouts[first:]
kept = {str(i) for i in layouts[:first]}
cut = next((n for n, d in enumerate(episodes) if str(d["layout_id"]) not in kept), len(episodes))


def unkept_line(line):
    """A rat log line of a layout not kept, or one a kill cut short."""
    try:
        entry = json.loads(line)
    except ValueError:
        return True
    return "layout" in entry and str(entry["layout"]) not in kept


traces = [p for p in (run_dir / "trace" / run_dir.name).glob("layout-*") if p.name.removeprefix("layout-") not in kept]
log = run_dir / "rat_log.jsonl"
lines = log.read_text().splitlines(keepends=True) if log.exists() else []
if not check and (traces or cut < len(episodes) or any(unkept_line(l) for l in lines)):
    interrupted = run_dir / "interrupted"
    n = 0
    while (interrupted / str(n)).exists():
        n += 1
    aside = interrupted / str(n)
    aside.mkdir(parents=True)
    # Each step is worked out again from _result.json, so a kill between steps leaves the rest to the
    # next resume.
    (aside / log.name).write_text("".join(l for l in lines if unkept_line(l)))
    tmp = log.with_suffix(".tmp")
    tmp.write_text("".join(l for l in lines if not unkept_line(l)))
    tmp.replace(log)
    for p in traces:
        p.rename(aside / p.name)
    if cut < len(episodes):
        (aside / result.name).write_text(json.dumps(record, indent=2))
        for video in result.parent.glob("episode_*"):
            if int(video.name.split("_")[1]) >= cut:
                shutil.move(video, aside / video.name)
        prefix = episodes[:cut]
        record["details"] = {str(k): d for k, d in enumerate(prefix)}
        record["eval_time"] = cut
        record["success_rate"] = sum(d["success"] is True for d in prefix) / cut if cut else 0.0
        record["score"] = 100 * sum(float(d.get("score", 0.0)) for d in prefix) / cut if cut else 0.0
        tmp = result.with_suffix(".tmp")
        tmp.write_text(json.dumps(record, indent=2))
        tmp.chmod(0o666)  # the mode RoboDojo creates it with
        tmp.replace(result)
    dropped = f" and {len(episodes) - cut} recorded episodes" if cut < len(episodes) else ""
    print(f"[resume] {run_dir.name}: set aside {sorted(p.name for p in traces)}{dropped} in {aside}", file=sys.stderr)
print(",".join(map(str, todo)))
