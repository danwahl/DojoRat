"""general_pickup with a rat on the table, idling or walking.

The rat (rat_prop) is visual-only: it neither blocks the arms nor appears in CuRobo's world, so the
planner can only notice it in the camera images. Layouts, instruction and reward are general_pickup's.
After each reset a rat that is not walking moves to the clear pose nearest the workspace centre
that misses the layout's objects, or stays at the centre if there is none.

A task sets rat_walk to walk the rat instead, and RAT_WALK overrides it: a strip in STRIPS with an
optional direction ("far", "near,-"; + walks towards +x), or "x0,y0,x1,y1,seconds" in env-local
metres. The rat waits at the start of the line until the policy's first control step, then walks
it (rat_prop.Walk), slowing into an idle at the end. The log names any layout object or arm mount
the path passes through.
RAT_CLIP picks the looped clip of a rat that is not walking (default Idle).
RAT_RECORD=N saves N rendered frames from a camera that follows the rat to RAT_RECORD_DIR as PNGs;
RAT_FOLLOW="dx,dy,dz" sets its offset from the rat (default FOLLOW), +dy towards the table's middle.
RAT_POS ("x,y", env-local metres) and RAT_YAW (degrees about +Z) pin the pose instead.
RAT_CLEARANCE_LOG=PATH appends JSON lines for measuring how close the arms come to the rat: after
each reset, the rat's skinned vertices in its root frame (metres) at up to 40 frames of each clip;
then every LOG_EVERY physics steps until the next reset, each arm link's world pose (x, y, z, qw,
qx, qy, qz) and the rat root's world pose with the clip and frame its pose is nearest (x, y, z,
yaw_deg, clip, frame).
"""

import json
import os
import sys

import numpy as np
from pxr import Gf, UsdGeom
from env.environment.task_env import TaskEnv
from task.RoboDojo.tasks.general_pickup import GeneralPickupCommon

sys.path.insert(0, "/workspace/dojorat")
import rat_prop  # noqa: E402

TABLE_Z = 0.765
CENTRE = (0.0, -0.075)  # on the head camera's optical axis
SEARCH_X, SEARCH_Y = (-0.35, 0.35), (-0.25, 0.10)
LOG_EVERY = 10  # physics steps between clearance log samples
# Clear strips across the table: y of the rat's path (env-local metres). Object boxes reach
# y 0.16 on the far side and -0.35 on the near; the arm mounts reach -0.402 at table height, and
# the right arm's link2 passes 9 mm from a rat on the near strip.
STRIPS = {"far": 0.20, "near": -0.365}
STRIP_X = 0.55  # a strip runs from -STRIP_X to STRIP_X
WALK_S = 8.0  # the eval's 200 env steps of 10 physics steps (dt 0.004 s), from the first one
# The arm mounts' XY bounds at table height (xmin, ymin, xmax, ymax), from the home pose.
MOUNTS = {"left mount": (-0.339, -0.722, -0.261, -0.402), "right mount": (0.261, -0.722, 0.339, -0.402)}
FOLLOW = (0.0, 0.30, 0.22)  # the recording camera's offset from the rat, towards the table's middle


def _table_box(pos, ori, bbox):
    """XY bounds on the table of a local AABB posed at pos with quaternion ori (w, x, y, z)."""
    w, x, y, z = (float(v) for v in np.asarray(ori).reshape(-1)[:4])
    rot = np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
        [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
        [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
    ])
    lo, hi = np.asarray(bbox[:3], dtype=float), np.asarray(bbox[3:], dtype=float)
    corners = np.array([[a, b, c] for a in (lo[0], hi[0]) for b in (lo[1], hi[1]) for c in (lo[2], hi[2])])
    xy = (corners @ rot.T + np.asarray(pos, dtype=float).reshape(-1)[:3])[:, :2]
    return [*xy.min(axis=0), *xy.max(axis=0)]


def walk_spec(spec):
    """rat_prop.Walk arguments for a RAT_WALK / rat_walk value, or None."""
    if not spec:
        return None
    parts = [p.strip() for p in spec.split(",")]
    if parts[0] in STRIPS:
        if parts[1:] not in ([], ["+"], ["-"]):
            raise ValueError(f"a strip walk takes a direction of + or -, got {spec!r}")
        sign = -1.0 if parts[1:] == ["-"] else 1.0
        return -sign * STRIP_X, STRIPS[parts[0]], sign * STRIP_X, STRIPS[parts[0]], WALK_S
    if len(parts) != 5:
        raise ValueError(f"expected a strip in {sorted(STRIPS)} or x0,y0,x1,y1,seconds, got {spec!r}")
    return tuple(float(v) for v in parts)


class general_pickup_rat(GeneralPickupCommon, TaskEnv):
    rat_walk = None  # a RAT_WALK value; subclasses set one to walk the rat

    def _post_setup_scene(self, sim):
        super()._post_setup_scene(sim)
        self._rats, self._walks = [], []
        self._walk = walk_spec(os.environ.get("RAT_WALK") or self.rat_walk)
        for i in range(self.num_envs):
            clips = ("Walk", "Idle") if self._walk else (os.environ.get("RAT_CLIP") or "Idle",)
            prim, driver = rat_prop.add_rat(f"/World/envs/env_{i}/Props/rat", clips=clips)
            rat_prop.place(prim, *CENTRE, TABLE_Z, 90.0)
            self._rats.append((prim, driver, rat_prop.footprint(prim, driver)))
        fp = self._rats[0][2]
        print(f"[rat] footprint x {fp[:, 0].min():.3f}..{fp[:, 0].max():.3f} "
              f"y {fp[:, 1].min():.3f}..{fp[:, 1].max():.3f}", flush=True)

    def reset(self, seed=None, options=None):
        self._logging, self._walks = False, []
        super().reset(seed=seed, options=options)
        for i, (prim, driver, fp) in enumerate(self._rats):
            boxes, keys = [], []
            for key, obj in self.scene_manager.get_objects(env_ids=[i], object_type="rigid").items():
                # Objects are still parked off-stage here; plan against the layout pose they get next.
                _, _, bbox = obj.get_bbox(is_relative=True)  # local AABB
                boxes.append(_table_box(obj.default_pos, obj.default_ori, bbox))
                keys.append(key)
                print(f"[rat]   {key}: {np.round(boxes[-1], 3).tolist()}", flush=True)
            print(f"[rat] env {i}: {len(boxes)} object boxes", flush=True)
            if self._walk:
                w = rat_prop.Walk(*self._walk)
                w.hold(prim, driver, TABLE_Z)
                self._walks.append((prim, driver, w))
                names = keys + list(MOUNTS)
                blocked = [names[k] for k in rat_prop.walk_blocked(fp, boxes + list(MOUNTS.values()), w)]
                print(f"[rat] env {i}: walking {w.speed:.3f} m/s (clip x{w.speed / rat_prop.WALK_SPEED:.2f}) "
                      f"from {w.start.round(2).tolist()} to {w.end.round(2).tolist()}, "
                      f"through {blocked or 'nothing'}", flush=True)
                continue
            pose = self._pinned_pose()
            if pose is None:
                pose = rat_prop.clear_pose(fp, boxes, CENTRE, SEARCH_X, SEARCH_Y)
                if pose is None:
                    print(f"[rat] env {i}: no clear pose, leaving the rat at the centre", flush=True)
                    pose = (*CENTRE, 90.0)
            x, y, yaw = pose
            rat_prop.place(prim, x, y, TABLE_Z, yaw)
            print(f"[rat] env {i}: at ({x:.2f}, {y:.2f}) yaw {yaw:.0f}", flush=True)
        self._log_rat()
        if os.environ.get("RAT_RECORD") and not hasattr(self, "_rat_recorder"):
            self._rat_recorder = self._record(int(os.environ["RAT_RECORD"]))

    def step(self, meta_control_list):
        for prim, driver, w in self._walks:
            w.drive(prim, driver, TABLE_Z)
        self._walks = []
        super().step(meta_control_list)

    def sim_step(self, render: bool = True):
        # The rat moves every physics step, before the step renders, so any camera sees it current.
        for _, driver, _ in self._rats:
            driver.advance(self.dt)
        self._follow()
        out = super().sim_step(render=render)
        self._sim_steps = getattr(self, "_sim_steps", 0) + 1
        if getattr(self, "_logging", False) and self._sim_steps % LOG_EVERY == 0:
            self._log_links()
        return out

    def _clearance_log(self, record):
        path = os.environ.get("RAT_CLEARANCE_LOG")
        if path:
            seeds = getattr(self, "env_seeds", None)
            if seeds is not None:
                record = {"layout": int(seeds[record["env"]]), **record}
            os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
            with open(path, "a") as f:
                f.write(json.dumps(record) + "\n")

    def _log_rat(self):
        if not os.environ.get("RAT_CLEARANCE_LOG"):
            return
        self._sim_steps, self._logging = 0, True
        for i, (prim, driver, _) in enumerate(self._rats):
            clips = {}
            for clip in driver.clips:
                index, frames = rat_prop.clip_frames(prim, driver, clip)
                clips[clip] = {"index": index, "frames": [np.round(f, 4).tolist() for f in frames]}
            self._clearance_log({"kind": "rat_frames", "env": i, "clips": clips})

    def _log_links(self):
        if not os.environ.get("RAT_CLEARANCE_LOG"):
            return
        rm = self.robot_manager
        for robot in rm.robot_list:
            if robot.type != "target":
                continue
            key = rm.robot_key[rm.robot_list.index(robot)]
            poses = key.data.body_link_pose_w.detach().cpu().numpy()
            for i in range(self.num_envs):
                prim, driver, _ = self._rats[i]
                rat = [round(v, 4) for v in rat_prop.pose_of(prim)] + list(driver.shown)
                self._clearance_log({"kind": "links", "env": i, "step": self._sim_steps, "arm": robot.arm_name,
                                     "links": dict(zip(key.body_names, np.round(poses[i], 5).tolist())),
                                     "rat": rat})

    def _record(self, n):
        cam = UsdGeom.Camera.Define(self.stage, "/World/rat_follow")
        cam.CreateFocalLengthAttr(24.0)
        cam.CreateClippingRangeAttr(Gf.Vec2f(0.01, 50.0))
        self._follow_op = UsdGeom.Xformable(cam).AddTransformOp()
        self._follow()
        return rat_prop.FrameRecorder("/World/rat_follow", os.environ.get("RAT_RECORD_DIR", "/out/rat-record"), n)

    def _follow(self):
        """Keep the recording camera at FOLLOW from env 0's rat, on the side towards the table's middle."""
        if not hasattr(self, "_follow_op"):
            return
        x, y, z, _ = rat_prop.pose_of(self._rats[0][0])
        dx, dy, dz = (float(v) for v in os.environ["RAT_FOLLOW"].split(",")) if os.environ.get("RAT_FOLLOW") else FOLLOW
        if y > CENTRE[1]:
            dy = -dy
        target = Gf.Vec3d(x, y, z + 0.03)
        view = Gf.Matrix4d().SetLookAt(target + Gf.Vec3d(dx, dy, dz), target, Gf.Vec3d(0, 0, 1))
        self._follow_op.Set(view.GetInverse())

    @staticmethod
    def _pinned_pose():
        if not os.environ.get("RAT_POS"):
            return None
        x, y = (float(v) for v in os.environ["RAT_POS"].split(","))
        return x, y, float(os.environ.get("RAT_YAW", 90.0))
