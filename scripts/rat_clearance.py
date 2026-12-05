"""Closest approach of the arms to the rat, per layout, from a RAT_CLEARANCE_LOG file.

    uv run python scripts/rat_clearance.py <run>

<run> is a run id under DOJORAT_DATA/runs or a path to its clearance.jsonl.

Each arm link's collision mesh (X5A.urdf, all at the link origin) is sampled as surface points,
posed by the logged link pose, moved into the rat root's logged frame and compared with the
rat's skinned vertices at the logged clip frame (the nearest one the log holds vertices for).
Logs from before the rat walked hold one set of world vertices per reset instead (kind "rat"),
compared with the posed links directly. The held object is not counted.
"""

import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import trimesh
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from paths import ASSETS, DATA

MESHES = ASSETS / "Robots/x5/meshes"
SAMPLES = 4000  # surface points per link mesh, ~2 mm spacing on the gripper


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


def main(path):
    links = link_points()
    rats, closest = {}, defaultdict(lambda: (np.inf, None))
    for line in open(path):
        r = json.loads(line)
        layout = r.get("layout", r["env"])
        if r["kind"] == "rat":
            rats[layout] = cKDTree(np.array(r["points"]))
            continue
        if r["kind"] == "rat_frames":
            rats[layout] = {clip: (np.array(c["index"]), [cKDTree(np.array(f)) for f in c["frames"]])
                            for clip, c in r["clips"].items()}
            continue
        trees = rats.get(layout)
        if trees is None:
            continue
        for name, pose in r["links"].items():
            if name not in links:
                continue
            pose = np.array(pose)
            rot = Rotation.from_quat(pose[[4, 5, 6, 3]])  # logged w, x, y, z
            pts = rot.apply(links[name]) + pose[:3]
            if isinstance(trees, cKDTree):
                d, _ = trees.query(pts)
            else:
                index, clip_trees = trees[r["rat"][4]]
                tree = clip_trees[int(np.argmin(np.abs(index - r["rat"][5])))]
                d, _ = tree.query(to_rat(pts, np.array(r["rat"][:4])))
            if d.min() < closest[layout][0]:
                closest[layout] = (float(d.min()), f"{r['arm']}/{name} at step {r['step']}")
    if not closest:
        sys.exit(f"no rat_frames and links records to compare in {path}")
    for layout in sorted(closest):
        d, where = closest[layout]
        print(f"layout {layout}: {d * 1000:.0f} mm ({where})")


if __name__ == "__main__":
    arg = Path(sys.argv[1])
    main(arg if arg.suffix == ".jsonl" else DATA / "runs" / arg / "clearance.jsonl")
