"""Pick the benchmark's layouts: per task, the first four of its official eval layouts that leave
both strips clear where they stand, one for each walk.

A layout qualifies when the rat clears every object by CLEARANCE along the whole width of both
strips at their default y, so no walk on it moves its strip. A strip runs the table's full width, so
every object on the table crosses its x range and only y matters: the rat sweeps its centreline y
plus or minus HALF_WIDTH. Each object's box is its asset's metadata aligned_bbox, scaled and posed
as the layout places it, and objects whose top stays below the table surface are left out. The arm
mounts are not in the layouts; the near strip's y is set beside them (rat_task.STRIPS). The
eval layouts are the first eval_nums of the seed-0 directory (RoboDojo's
task/RoboDojo/config/_task.yml), in number order.
Prints bench/layouts.csv.

Usage: pick_bench_layouts.py ASSETS TASK...
"""
import csv
import glob
import json
import os
import re
import sys

import numpy as np

HALF_WIDTH = 0.041  # the walking rat's lateral half-width (rat_task's logged footprint)
CLEARANCE = 0.015  # as rat_prop.walk_blocked
TABLE_Z = 0.765
STRIPS = {"far": 0.20, "near": -0.345}  # as rat_task.STRIPS
KINDS = ("Rigid", "Geometry", "Articulation", "Dynamic")


def rotation(q):
    w, x, y, z = (float(v) for v in q)
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
        [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
        [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
    ])


def object_boxes(assets, layout):
    """(name, xmin, ymin, xmax, ymax) of each object in a layout that stands above the table."""
    out = []
    for kind in KINDS:
        for category, entries in layout.get(kind, {}).items():
            for e in entries:
                # A layout's kind is how the object is simulated; clutter assets keep their own directory.
                meta = next((m for k in (kind, "Clutter") if os.path.exists(m := os.path.join(
                    assets, "Object/RoboDojo", k, category, f"{e['category_idx']:05d}", "metadata.json"))), None)
                if meta is None:
                    print(f"  no metadata for {kind}/{category}/{e['category_idx']}", file=sys.stderr)
                    continue
                v = np.array(json.load(open(meta))["geometry"]["aligned_bbox"]["vertices"], dtype=float)
                v = v * np.asarray(e.get("scale", [1, 1, 1]), dtype=float)
                w = v @ rotation(e["default_ori"]).T + np.asarray(e["default_pos"], dtype=float)
                lo, hi = w.min(axis=0), w.max(axis=0)
                if hi[2] > TABLE_Z + 0.005:
                    out.append((f"{category}_{e['category_idx']}", lo[0], lo[1], hi[0], hi[1]))
    return out


def gap(y, boxes):
    """The smallest y distance from the rat's swept band at centreline y to any box; negative overlaps."""
    lo, hi = y - HALF_WIDTH, y + HALF_WIDTH
    return min((max(b[2] - hi, lo - b[4]) for b in boxes), default=np.inf)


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
            boxes = object_boxes(assets, json.load(open(f)))
            if all(gap(y, boxes) >= CLEARANCE for y in STRIPS.values()):
                picked.append(int(f.rsplit("_", 1)[1].split(".")[0]))
            if len(picked) == len(WALKS):
                break
        if len(picked) < len(WALKS):
            sys.exit(f"{task}: only {len(picked)} of its {n} eval layouts clear both strips")
        for layout, walk in zip(picked, WALKS):
            out.writerow((task, layout, walk))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2:])
