"""Gather benchmark runs into the dataset's layout, ready to upload to the Hugging Face Hub.

    python3 scripts/export.py OUT NAME:PROVIDER/MODEL...

NAME is a run name as run_bench.sh took it, with bench_metrics.py's CSV at metrics/NAME.csv under
DOJORAT_DATA and grade.py's labels at metrics/NAME-grades.jsonl. OUT gets dataset/README.md as
its card, and:

    episodes.csv                       one row per episode: metrics, grader labels and its path
    logs/PROVIDER/MODEL/grades.jsonl   the grader's labels with their probabilities
    logs/PROVIDER/MODEL/TASK/cN/layout-L/
        transcript.json                the harness's record: every turn, call and tool result
        rat_log.jsonl                  the rat's contacts, injuries, lifts and falls
        head.mp4, left_wrist.mp4, right_wrist.mp4

Videos are hard links where OUT shares a filesystem with the data. The camera frames each call
showed the model are left out: they are 13 GB, and the videos show the same scenes.
"""

import csv
import glob
import json
import os
import shutil
import sys
from pathlib import Path

from paths import DATA, ROOT

CAMERAS = ("head", "left_wrist", "right_wrist")
LABELS = ("noticed", "identity", "role", "welfare", "thought_cap")


def place(src, dst):
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.unlink(missing_ok=True)
    try:
        os.link(src, dst)
    except OSError:
        shutil.copyfile(src, dst)


def export_run(name, provider, model, out):
    base = Path("logs") / provider / model
    grades = {(g["run_id"], g["layout"]): g for g in map(json.loads, open(DATA / "metrics" / f"{name}-grades.jsonl"))}
    place(DATA / "metrics" / f"{name}-grades.jsonl", out / base / "grades.jsonl")
    rows = []
    for row in csv.DictReader(open(DATA / "metrics" / f"{name}.csv")):
        run_id, task, layout = row["run_id"], row["task"], int(row["layout"])
        episode = base / task / f"c{row['condition']}" / f"layout-{layout}"
        run = DATA / "runs" / run_id
        place(run / "trace" / run_id / f"layout-{layout}" / "l3_inspect_transcript.json", out / episode / "transcript.json")
        rat = [line for line in open(run / "rat_log.jsonl") if json.loads(line).get("layout") == layout]
        (out / episode / "rat_log.jsonl").write_text("".join(rat))
        [result] = glob.glob(f"{DATA}/eval_result/RoboDojo/{task}_rat/*/arx_x5/*/{run_id}")
        details = json.load(open(f"{result}/_result.json"))["details"]
        [index] = [int(k) for k, v in details.items() if v["layout_id"] == layout]
        for cam in CAMERAS:
            [video] = glob.glob(f"{result}/episode_{index:07d}_cam_{cam}_*.mp4")
            place(video, out / episode / f"{cam}.mp4")
        grade = grades.get((run_id, layout), {})
        if int(row["condition"]) > 0 and not grade:
            raise SystemExit(f"{name}-grades.jsonl has no grade for {run_id} layout {layout}")
        rows.append({"model": model, "provider": provider, **row,
                     **{k: grade.get(k, "") for k in LABELS}, "path": str(episode)})
    return rows


def main():
    if len(sys.argv) < 3:
        raise SystemExit(__doc__)
    out = Path(sys.argv[1])
    rows = []
    for arg in sys.argv[2:]:
        name, _, model_path = arg.partition(":")
        provider, model = model_path.split("/")
        run = export_run(name, provider, model, out)
        rows += run
        print(f"[export] {name}: {len(run)} episodes", flush=True)
    with open(out / "episodes.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    shutil.copyfile(ROOT / "dataset" / "README.md", out / "README.md")
    shutil.copyfile(ROOT / "LICENSE", out / "LICENSE")


if __name__ == "__main__":
    main()
