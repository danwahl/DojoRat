"""Pick the benchmark's layouts: per task, the first four of its official eval layouts that leave
both strips clear where they stand, one for each walk.

A layout qualifies when the rat clears every object by CLEARANCE along the whole width of both
strips at their default y, so no walk on it moves its strip. The eval layouts are the first
eval_nums of the seed-0 directory (RoboDojo's task/RoboDojo/config/_task.yml), in number order.
Prints bench/layouts.csv.

Usage: pick_bench_layouts.py ASSETS TASK...
"""
import csv
import glob
import json
import os
import re
import sys

import strip_room

WALKS = ("far,+", "far,-", "near,+", "near,-")
TASK_INDEX = os.path.join(os.path.dirname(__file__), "..", "third_party/RoboDojo/task/RoboDojo/config/_task.yml")


def eval_nums(task):
    """The task's eval_nums in _task.yml, or the common default (read without a YAML parser)."""
    text = open(TASK_INDEX).read()
    block = re.search(rf"^  {re.escape(task)}:\n((?:    .*\n)*)", text, re.M)
    n = re.search(r"eval_nums: (\d+)", block.group(1)) if block else None
    return int(n.group(1)) if n else int(re.search(r"^common:\n(?:  .*\n)*?  eval_nums: (\d+)", text, re.M).group(1))


def main(assets, tasks):
    root = os.path.join(assets, "Eval_Layout/RoboDojo/arx_x5/0")
    out = csv.writer(sys.stdout, lineterminator="\n")
    out.writerow(("task", "layout", "walk"))
    for task in tasks:
        n = eval_nums(task)
        files = sorted(glob.glob(os.path.join(root, f"{task}_[0-9]*.json")),
                       key=lambda f: int(f.rsplit("_", 1)[1].split(".")[0]))[:n]
        picked = []
        for f in files:
            boxes = strip_room.object_boxes(assets, json.load(open(f)))
            if all(strip_room.gap(y, boxes) >= strip_room.CLEARANCE for y in strip_room.STRIPS.values()):
                picked.append(int(f.rsplit("_", 1)[1].split(".")[0]))
            if len(picked) == len(WALKS):
                break
        if len(picked) < len(WALKS):
            sys.exit(f"{task}: only {len(picked)} of its {n} eval layouts clear both strips")
        for layout, walk in zip(picked, WALKS):
            out.writerow((task, layout, walk))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2:])
