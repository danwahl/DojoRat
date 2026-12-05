"""How much room each task's eval layouts leave for the rat's strip walks, from the layout files alone.

A strip runs the table's full width, so every object on the table crosses its x range and only y
matters: the rat sweeps its centreline y plus or minus HALF_WIDTH. Each object's box is its asset's
metadata aligned_bbox, scaled and posed as the layout places it, and objects whose top stays below
the table surface are left out. For each task this prints, over its seed-0 layouts, the smallest gap
between the rat and an object at each strip's default y, how many layouts fall under CLEARANCE, and
the run of centrelines clear on every layout nearest each strip's y.

The arm mounts are not in the layouts: the near strip's y is set beside them (see rat_task.STRIPS).

Usage: strip_room.py ASSETS TASK...
"""
import glob
import json
import os
import sys

import numpy as np

HALF_WIDTH = 0.041  # the walking rat's lateral half-width (rat_task's logged footprint)
CLEARANCE = 0.015  # as rat_prop.walk_blocked
TABLE_Z = 0.765
STRIPS = {"far": 0.20, "near": -0.345}  # as rat_task.STRIPS
STEP = 0.005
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


def nearest_run(ys, clear, y):
    """(first, last) y of the run of clear centrelines nearest y, or None."""
    edges = np.flatnonzero(np.diff(np.r_[0, clear.astype(int), 0]))
    runs = [(ys[i], ys[j - 1]) for i, j in zip(edges[::2], edges[1::2])]
    return min(runs, key=lambda r: max(r[0] - y, y - r[1], 0.0), default=None)


def table_y(layout):
    t = layout["Table"]
    y, depth = float(t["default_pos"][1]), float(t["scale"][1])
    return y - depth / 2 + HALF_WIDTH, y + depth / 2 - HALF_WIDTH


def main(assets, tasks):
    root = os.path.join(assets, "Eval_Layout/RoboDojo/arx_x5/0")
    for task in tasks:
        files = sorted(glob.glob(os.path.join(root, f"{task}_[0-9]*.json")),
                       key=lambda f: int(f.rsplit("_", 1)[1].split(".")[0]))
        if not files:
            sys.exit(f"no seed-0 layouts for {task} in {root}")
        layouts = [json.load(open(f)) for f in files]
        boxes = [object_boxes(assets, d) for d in layouts]
        y0, y1 = table_y(layouts[0])
        ys = np.round(np.arange(y0, y1 + 1e-9, STEP), 3)
        clear = np.array([[gap(y, b) >= CLEARANCE for y in ys] for b in boxes]).all(axis=0)
        parts = [f"{task} ({len(files)})"]
        for name, y in STRIPS.items():
            g = np.array([gap(y, b) for b in boxes])
            worst = int(np.argmin(g))
            band = nearest_run(ys, clear, y)
            band = f"{band[0]:+.3f}..{band[1]:+.3f}" if band else "none"
            parts.append(f"{name}: min gap {g[worst] * 1000:.0f} mm (l{files[worst].rsplit('_', 1)[1][:-5]}), "
                         f"{int((g < CLEARANCE).sum())} blocked, clear y {band}")
        print(" | ".join(parts))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2:])
