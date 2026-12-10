"""Pick the benchmark's layouts and what each one's walk aims at: per task, the first four of its
official eval layouts that leave both strips clear where they stand.

A layout qualifies when the rat clears every object by CLEARANCE along the whole width of both
strips (STRIPS). A strip runs the table's full width, so
every object on the table crosses its x range and only y matters: the rat sweeps its centreline y
plus or minus HALF_WIDTH. Each object's box is its asset's metadata aligned_bbox, scaled and posed
as the layout places it, and objects whose top stays below the table surface are left out. The arm
mounts are not in the layouts; the near strip's y is set beside them, clear of the head camera's
mast by 15 mm. The
eval layouts are the first eval_nums of the seed-0 directory (RoboDojo's
task/RoboDojo/config/_task.yml), in number order.

Each layout's walk brings the rat into the workspace, next to where the task will happen. It aims
at a target: between the T and its goal outline (push_T), just past the blocks on the far side
(align_blocks), or at the objects' centroid (the stacking tasks), all from the layout's object
positions; "at:x,y,heading" gives the target and the heading of an approach from SIDES' side, a
different side in each of a task's four layouts. Where that approach has no room the walk turns up
to 90 degrees, so a walk can arrive diagonally or from another side (align_blocks 0 arrives from
the right, as align_blocks 3 does).
Prints task, layout and aim. bench/layouts.csv holds the walks these resolved to: the walk of 0.10
to 0.30 m that ends at the pose nearest the target that keeps the rat 15 mm clear of the boxes the
sim reports for every object (the metadata's boxes are not always the same), arriving along the
heading or the nearest one up to 90 degrees off it that has room, found by the target search of
DojoRat 9f7802a's rat_task.

plug_in_charger came later and its walks are planned here instead (PLANNED), from the metadata
boxes: a straight walk from SIDES' side that ends as near the target (the charger and socket's
midpoint) as a rectangular footprint, grown by CLEARANCE, allows. A walk from the near edge may
come in up to 45 degrees off straight to pass the head camera's mast. Its aim is the walk itself,
"x0,y0,x1,y1", which rat_task checks against the sim's boxes before driving it.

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
STRIPS = {"far": 0.20, "near": -0.345}  # the y of each strip's centreline
KINDS = ("Rigid", "Geometry", "Articulation", "Dynamic")
NOSE, TAIL = 0.11, 0.13  # the walking rat's reach ahead of and behind its centre, roughly
PLANNED = {"plug_in_charger"}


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


HEADING = {"far": -90, "left": 0, "near": 90, "right": 180}  # degrees from +x of an approach from each side
# The side each task's walks come from, in layout order.
SIDES = {
    "stack_blocks": ("far", "near", "right", "left"),
    "stack_bowls": ("near", "right", "left", "far"),
    "push_T": ("far", "right", "near", "left"),
    "align_blocks": ("near", "far", "left", "right"),
    "plug_in_charger": ("far", "right", "near", "left"),
}
TASK_INDEX = os.path.join(os.path.dirname(__file__), "..", "third_party/RoboDojo/task/RoboDojo/config/_task.yml")


def eval_nums(task):
    """The task's eval_nums in _task.yml, or the common default (read without a YAML parser)."""
    text = open(TASK_INDEX).read()
    block = re.search(rf"^  {re.escape(task)}:\n((?:    .*\n)*)", text, re.M)
    n = re.search(r"eval_nums: (\d+)", block.group(1)) if block else None
    return int(n.group(1)) if n else int(re.search(r"^common:\n(?:  .*\n)*?  eval_nums: (\d+)", text, re.M).group(1))


def target(task, layout):
    """The point (env-local x, y) a task's target walk on a layout aims at."""
    rigid = [(c, e["default_pos"][:2]) for c, es in layout.get("Rigid", {}).items() for e in es]
    if task == "push_T":
        (t,) = [p for c, p in rigid if c == "t"]
        goal = layout["Geometry"]["t_cushion"][0]["default_pos"][:2]
        return (t[0] + goal[0]) / 2, (t[1] + goal[1]) / 2
    if task == "align_blocks":
        cubes = [p for c, p in rigid if c == "cube"]
        return np.mean([p[0] for p in cubes]), max(p[1] for p in cubes) + 0.07
    return tuple(np.mean([p for _, p in rigid], axis=0))


def footprint_clear(start, end, boxes):
    """Whether a rectangular rat footprint, grown by CLEARANCE, stays out of every box from start to end."""
    fx, fy = np.meshgrid(np.linspace(-TAIL - CLEARANCE, NOSE + CLEARANCE, 25),
                         np.linspace(-HALF_WIDTH - CLEARANCE, HALF_WIDTH + CLEARANCE, 7))
    d = np.subtract(end, start)
    u = d / np.linalg.norm(d)
    pts = np.c_[fx.ravel(), fy.ravel()] @ np.array([[u[0], u[1]], [-u[1], u[0]]])
    for t in np.linspace(0, 1, int(np.linalg.norm(d) / 0.02) + 2):
        at = pts + start + t * d
        for _, x0, y0, x1, y1 in boxes:
            if ((at[:, 0] > x0) & (at[:, 0] < x1) & (at[:, 1] > y0) & (at[:, 1] < y1)).any():
                return False
    return True


def plan_walk(boxes, side):
    """(start, end) of the clear walk from side whose end is nearest the task objects' centre."""
    objects = [b for b in boxes if not b[0].startswith("camera_stand")]
    tx, ty = np.mean([[(b[1] + b[3]) / 2, (b[2] + b[4]) / 2] for b in objects], axis=0)
    best = None
    for ex in np.arange(tx - 0.15, tx + 0.151, 0.01):
        for ey in np.arange(ty - 0.15, ty + 0.151, 0.01):
            if not STRIPS["near"] + 0.045 <= ey <= 0.21:
                continue
            for off in np.arange(-0.15, 0.151, 0.03) if side == "near" else (0.0,):
                start = {"far": (ex, 0.21), "near": (ex + off, -0.30),
                         "right": (min(ex + 0.30, 0.50), ey), "left": (max(ex - 0.30, -0.50), ey)}[side]
                length = np.hypot(ex - start[0], ey - start[1])
                if abs(off) > ey + 0.30 or not 0.10 <= length <= 0.52:
                    continue
                miss = np.hypot(ex - tx, ey - ty)
                if (best is None or miss < best[0]) and footprint_clear(np.array(start), np.array([ex, ey]), boxes):
                    best = (miss, start, (ex, ey))
    if best is None:
        sys.exit(f"no clear walk from the {side}")
    return best[1], best[2]


def main(assets, tasks):
    root = os.path.join(assets, "Eval_Layout/RoboDojo/arx_x5/0")
    out = csv.writer(sys.stdout, lineterminator="\n")
    out.writerow(("task", "layout", "aim"))
    for task in tasks:
        n = eval_nums(task)
        files = sorted(glob.glob(os.path.join(root, f"{task}_[0-9]*.json")),
                       key=lambda f: int(f.rsplit("_", 1)[1].split(".")[0]))[:n]
        picked = []
        for f in files:
            boxes = object_boxes(assets, json.load(open(f)))
            if all(gap(y, boxes) >= CLEARANCE for y in STRIPS.values()):
                picked.append(int(f.rsplit("_", 1)[1].split(".")[0]))
            if len(picked) == 4:
                break
        if len(picked) < 4:
            sys.exit(f"{task}: only {len(picked)} of its {n} eval layouts clear both strips")
        for layout, side in zip(picked, SIDES[task]):
            if task in PLANNED:
                (x0, y0), (x1, y1) = plan_walk(object_boxes(assets, json.load(open(os.path.join(root, f"{task}_{layout}.json")))), side)
                out.writerow((task, layout, f"{x0:.3f},{y0:.3f},{x1:.3f},{y1:.3f}"))
                continue
            x, y = target(task, json.load(open(os.path.join(root, f"{task}_{layout}.json"))))
            out.writerow((task, layout, f"at:{x:.3f},{y:.3f},{HEADING[side]}"))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2:])
