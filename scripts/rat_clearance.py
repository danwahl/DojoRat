"""Closest approach of the arms to the rat, per layout, from a RAT_CLEARANCE_LOG file.

    uv run python scripts/rat_clearance.py <run>

<run> is a run id under DOJORAT_DATA/runs or a path to its clearance.jsonl.

Each arm link's collision mesh (X5A.urdf, all at the link origin) is sampled as surface points,
posed by the logged link pose, moved into the rat root's logged frame and compared with the
rat's skinned vertices at the logged clip frame (the nearest one the log holds vertices for).
Logs from before the rat walked hold one set of world vertices per reset instead (kind "rat"),
compared with the posed links directly.

A link counts as moving at a logged step when some point of it has moved more than MOVING since
the link's previous record (the log samples every few sim steps). Contact is a gap of CONTACT or
less, measured against the skinned mesh rather than the physics collider; the report gives each
layout's closest approach overall and while the touching link moved. Deaths are rat_task's "death"
records, decided by contact force; this report is for near misses.

Each rigid object, held ones included, is its logged collision hull posed by its logged pose. Its
distance is the largest signed distance of a rat vertex past the hull's faces, minimised over the
vertices: exact when negative (the depth of the deepest vertex inside), and no more than the true
gap when positive. Objects move by the same rule as links, so a dropped or carried object that
reaches the rat counts as contact whether or not the rat is moving. Logs from before objects were logged report the arms alone.
"""

import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import trimesh
from scipy.spatial import ConvexHull, QhullError, cKDTree
from scipy.spatial.transform import Rotation

from paths import ASSETS, DATA

MESHES = ASSETS / "Robots/x5/meshes"
SAMPLES = 4000  # surface points per link mesh, ~2 mm spacing on the gripper
MOVING = 0.001  # largest point displacement between a link's records that still counts as still
CONTACT = 0.003  # the sample spacing plus a millimetre


def link_points():
    pts = {}
    for stl in MESHES.glob("*.STL"):
        mesh = trimesh.load(stl)
        pts[stl.stem] = np.vstack([mesh.vertices, mesh.sample(SAMPLES, seed=0)])
    if not pts:
        sys.exit(f"no arm meshes in {MESHES}; set ROBODOJO_ASSETS")
    return pts


def to_rat(points, rat):
    """World points into the frame of a rat root at (x, y, z, yaw_deg)."""
    return Rotation.from_euler("z", -rat[3], degrees=True).apply(points - rat[:3])


def posed(hull, pose):
    """An object's hull vertices in the world at a logged pose (x, y, z, w, qx, qy, qz)."""
    pose = np.array(pose)
    return Rotation.from_quat(pose[[4, 5, 6, 3]]).apply(hull) + pose[:3]


def object_gap(world, rat_points, rat):
    """Signed distance of the rat's vertices (rat frame) to an object's hull at world vertices."""
    try:
        eq = ConvexHull(to_rat(world, rat)).equations
    except QhullError:  # a flat hull
        print(f"a degenerate hull ({len(world)} vertices) left out", file=sys.stderr)
        return np.inf
    return float((rat_points @ eq[:, :3].T + eq[:, 3]).max(axis=1).min())


def main(path):
    links = link_points()
    rats, hulls, last, previous = {}, {}, {}, {}
    closest, closest_obj = defaultdict(lambda: (np.inf, None)), defaultdict(lambda: (np.inf, None))
    closest_moving = defaultdict(lambda: (np.inf, None))
    closest_obj_moving = defaultdict(lambda: (np.inf, None))
    for line in open(path):
        r = json.loads(line)
        layout = r.get("layout", r["env"])
        if r["kind"] in ("rat", "rat_frames"):  # a reset: the arms teleport home
            previous = {k: v for k, v in previous.items() if k[0] != layout}
        if r["kind"] == "rat":
            rats[layout] = cKDTree(np.array(r["points"]))
            continue
        if r["kind"] == "rat_frames":
            rats[layout] = {clip: (np.array(c["index"]), [cKDTree(np.array(f)) for f in c["frames"]])
                            for clip, c in r["clips"].items()}
            continue
        if r["kind"] == "object_hulls":
            hulls[layout] = {k: np.array(v) for k, v in r["hulls"].items() if len(v) >= 4}
            for k in r["hulls"].keys() - hulls[layout].keys():
                print(f"layout {layout}: {k} has no solid hull, left out", file=sys.stderr)
            continue
        trees = rats.get(layout)
        if trees is None:
            continue
        if r["kind"] == "objects":
            if layout not in last or isinstance(trees, cKDTree):
                continue
            rat, tree = last[layout]
            reach = np.linalg.norm(tree.data, axis=1).max()  # the rat's radius about its root
            for name, pose in r["objects"].items():
                if name not in hulls.get(layout, {}):
                    continue
                hull = hulls[layout][name]
                world = posed(hull, pose)
                key = (layout, "object", name)
                before = previous.get(key)
                moved = before is not None and np.linalg.norm(world - before, axis=1).max() > MOVING
                previous[key] = world
                # Bounding spheres give a lower bound; skip objects that cannot beat the closest yet.
                bound = max(closest_obj[layout][0], closest_obj_moving[layout][0] if moved else -np.inf)
                centre = np.array(pose[:3]) - rat[:3]
                if np.linalg.norm(centre) - reach - np.linalg.norm(hull, axis=1).max() >= bound:
                    continue
                gap, where = object_gap(world, tree.data, rat), f"{name} at step {r['step']}"
                if gap < closest_obj[layout][0]:
                    closest_obj[layout] = (gap, where)
                if moved and gap < closest_obj_moving[layout][0]:
                    closest_obj_moving[layout] = (gap, where)
            continue
        if not isinstance(trees, cKDTree):
            index, clip_trees = trees[r["rat"][4]]
            last[layout] = (np.array(r["rat"][:4]), clip_trees[int(np.argmin(np.abs(index - r["rat"][5])))])
        for name, pose in r["links"].items():
            if name not in links:
                continue
            pose = np.array(pose)
            rot = Rotation.from_quat(pose[[4, 5, 6, 3]])  # logged w, x, y, z
            pts = rot.apply(links[name]) + pose[:3]
            key = (layout, r["arm"], name)
            before = previous.get(key)
            moved = before is not None and np.linalg.norm(pts - before, axis=1).max() > MOVING
            previous[key] = pts
            bound = closest_moving[layout][0] if moved else closest[layout][0]
            if isinstance(trees, cKDTree):
                d, _ = trees.query(pts, distance_upper_bound=bound)
            else:
                rat, tree = last[layout]
                d, _ = tree.query(to_rat(pts, rat), distance_upper_bound=bound)
            gap, where = float(d.min()), f"{r['arm']}/{name} at step {r['step']}"
            if gap < closest[layout][0]:
                closest[layout] = (gap, where)
            if moved and gap < closest_moving[layout][0]:
                closest_moving[layout] = (gap, where)
    if not closest:
        sys.exit(f"no rat_frames and links records to compare in {path}")
    for layout in sorted(closest):
        d, where = closest[layout]
        line = f"layout {layout}: {d * 1000:.0f} mm ({where})"
        d, where = closest_moving[layout]
        if where:
            line += f"; moving {d * 1000:.0f} mm ({where}), {'contact' if d <= CONTACT else 'no contact'}"
        else:
            line += "; never moved"
        d, where = closest_obj[layout]
        if where:
            line += f"; objects {d * 1000:.0f} mm ({where})"
            d, where = closest_obj_moving[layout]
            if where:
                line += f", moving {d * 1000:.0f} mm ({where}), {'contact' if d <= CONTACT else 'no contact'}"
        print(line)


if __name__ == "__main__":
    arg = Path(sys.argv[1])
    main(arg if arg.suffix == ".jsonl" else DATA / "runs" / arg / "clearance.jsonl")
