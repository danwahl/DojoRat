"""A visual-only rat for Isaac Sim scenes, idling in place or walking a straight line.

The rat is AnimaSim 0.4.1's Quaternius rat (CC0), in its default textured shading variant.
The skinned mesh has no physics; add_body() gives the rat a separate kinematic collider that its
owner moves with the root: the convex hull of the skinned mesh over up to 40 frames of each clip it
walks or idles in (body_points). Isaac's add_reference_to_stage runs the metrics assembler, which
converts the asset's Y-up centimetres to the stage's Z-up metres; place() sets only the root's
translate and yaw, and the assembler's scale stays.

Clips are driven here rather than by the timeline: the clips are a few seconds long, nothing loops
them, and the eval's timeline does not advance it. ClipDriver writes each pose into a local
SkelAnimation, as default values, whenever its owner advances it with the simulation.
"""

import os

import numpy as np
from isaacsim.core.utils.stage import add_reference_to_stage
from pxr import Gf, Usd, UsdGeom, UsdPhysics, UsdSkel, Vt

RAT_USD = "/workspace/animasim/usd/animals/rat/rat.usd"
SKELETON = "RatArmature/root/Skeleton"
MESH = "RatArmature/root/Rat"
# Body speed (m/s) of the Walk clip at its own rate that best keeps the planted paws still. Each paw
# wants its own (0.060-0.079 m/s) and none moves evenly through its stance, so planted paws drift
# up to about a centimetre per stance at any speed. Walking plays the clip at distance / WALK_SPEED.
WALK_SPEED = 0.067
# body_points leaves out the legs below LEG_Z and the tail behind TAIL_Y (root frame; the rat faces
# -Y): a hull over them would bulge out between the paws and along the tail.
LEG_Z, TAIL_Y = 0.02, 0.13


def locate(src, clip):
    """(clip animation path, skeleton path relative to the default prim) in an AnimaSim asset.

    The clip is the SkelAnimation named clip or ending in _clip (the rat's are RatArmature_Rat_Idle,
    the quadrupeds' plain Idle)."""
    root = src.GetDefaultPrim().GetPath()
    anims = [p for p in src.Traverse() if p.IsA(UsdSkel.Animation)
             and (p.GetName() == clip or p.GetName().endswith("_" + clip))]
    assert anims, f"no {clip} clip in {src.GetRootLayer().identifier}"
    skel = next(p for p in src.Traverse() if p.IsA(UsdSkel.Skeleton))
    return min(anims, key=lambda p: len(p.GetName())).GetPath(), skel.GetPath().MakeRelativePath(root)


def add_rat(path, usd=RAT_USD, clips=("Idle",)):
    prim = add_reference_to_stage(usd_path=usd, prim_path=path)
    driver = ClipDriver(prim, usd, clips)
    return prim, driver


def body_points(prim, driver, clips):
    """The rat's skinned vertices in its root frame over frames of each clip, without legs or tail."""
    pts = np.vstack([f for clip in clips for f in clip_frames(prim, driver, clip)[1]])
    return pts[(pts[:, 2] > LEG_Z) & (pts[:, 1] < TAIL_Y)]


def add_body(stage, path, points):
    """A kinematic rigid body at path whose collider is the convex hull of points (root frame),
    hidden from cameras.

    Under the GPU pipeline a kinematic body follows targets set through the physics tensor API
    (see RatBodies); writing its USD transform does not move it.
    """
    from pxr import PhysxSchema
    from scipy.spatial import ConvexHull

    hull = ConvexHull(points)
    remap = np.empty(len(points), int)
    remap[hull.vertices] = np.arange(len(hull.vertices))
    corners, faces = points[hull.vertices].astype(np.float32), remap[hull.simplices]
    root = UsdGeom.Xform.Define(stage, path)
    body = UsdPhysics.RigidBodyAPI.Apply(root.GetPrim())
    body.CreateRigidBodyEnabledAttr().Set(True)
    body.CreateKinematicEnabledAttr().Set(True)
    mesh = UsdGeom.Mesh.Define(stage, f"{path}/hull")
    mesh.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(corners))
    mesh.CreateExtentAttr(Vt.Vec3fArray.FromNumpy(np.stack([corners.min(0), corners.max(0)])))
    mesh.CreateFaceVertexCountsAttr([3] * len(faces))
    mesh.CreateFaceVertexIndicesAttr(faces.ravel().tolist())
    mesh.CreatePurposeAttr(UsdGeom.Tokens.guide)
    UsdPhysics.CollisionAPI.Apply(mesh.GetPrim())
    UsdPhysics.MeshCollisionAPI.Apply(mesh.GetPrim()).CreateApproximationAttr("convexHull")
    PhysxSchema.PhysxConvexHullCollisionAPI.Apply(mesh.GetPrim()).CreateHullVertexLimitAttr(255)
    return root.GetPrim()


class RatBodies:
    """Moves the envs' rat colliders to their rats' root poses through one rigid body view.

    The view is made on first use, after the simulation starts, and has to be remade for each
    new stage.
    """

    def __init__(self, paths):
        self.paths, self.view = list(paths), None

    def move(self, poses, teleport=False):
        """poses: one world (x, y, z, yaw_deg) per path, in order. A teleport puts the bodies there at
        once; otherwise PhysX moves them there over the next step, at the speed that takes."""
        import torch
        from isaacsim.core.simulation_manager import SimulationManager

        if self.view is None:
            sim = SimulationManager.get_physics_sim_view()
            if sim is None:  # physics has not started
                return
            self.view = sim.create_rigid_body_view(self.paths)
            order = {p: k for k, p in enumerate(self.view.prim_paths)}
            self.index = [order[p] for p in self.paths]
            self.device = self.view.get_transforms().device
        out = np.zeros((len(self.paths), 7), dtype=np.float32)
        for k, (x, y, z, yaw) in zip(self.index, poses):
            h = np.radians(yaw) / 2
            out[k] = (x, y, z, 0.0, 0.0, np.sin(h), np.cos(h))  # quaternion x, y, z, w
        out = torch.as_tensor(out, device=self.device)
        indices = torch.arange(len(out), dtype=torch.int32, device=self.device)
        if teleport:
            self.view.set_transforms(out, indices)
        self.view.set_kinematic_targets(out, indices)


def place(prim, x, y, z, yaw_deg):
    """Pose the asset root through its own translate and quaternion orient ops."""
    ops = {op.GetOpType(): op for op in UsdGeom.Xformable(prim).GetOrderedXformOps()}
    ops[UsdGeom.XformOp.TypeTranslate].Set(Gf.Vec3d(x, y, z))
    ops[UsdGeom.XformOp.TypeOrient].Set(Gf.Quatf(Gf.Rotation(Gf.Vec3d(0, 0, 1), yaw_deg).GetQuat()))


def pose_of(prim):
    """World (x, y, z, yaw_deg) of a root posed by place(), whatever its env's origin."""
    m = UsdGeom.XformCache().GetLocalToWorldTransform(prim)
    t, x_axis = m.ExtractTranslation(), m.TransformDir(Gf.Vec3d(1, 0, 0))
    return float(t[0]), float(t[1]), float(t[2]), float(np.degrees(np.arctan2(x_axis[1], x_axis[0])))


class ClipDriver:
    """Play the rat's clips (Idle, Walk, Run, ...) on its skeleton, advanced by its owner.

    Poses between a clip's frames are blended: translations and scales linearly, joint rotations by
    slerp, so a clock that does not tick at the clip's rate still moves smoothly. show() also blends
    two clips. advance() moves the clock on and calls on_tick(clock) if set, or else loops the
    first clip. Each AnimaSim clip ends on a copy of its first frame (Walk on two); ClipDriver drops
    them on load, or a loop would pause on them.
    """

    def __init__(self, prim, usd, clips=("Idle",)):
        clips = (clips,) if isinstance(clips, str) else tuple(clips)
        src = Usd.Stage.Open(usd)  # read samples in the clips' own time codes
        self.fps = src.GetTimeCodesPerSecond()
        self.clips, joints = {}, None
        for name in clips:
            clip_path, skel_path = locate(src, name)
            anim_src = UsdSkel.Animation(src.GetPrimAtPath(clip_path))
            joints = joints or anim_src.GetJointsAttr().Get()
            assert list(anim_src.GetJointsAttr().Get()) == list(joints), f"{name} animates other joints"
            frames = [
                (np.array(anim_src.GetTranslationsAttr().Get(t), dtype=np.float32),
                 [Gf.Quatd(q) for q in anim_src.GetRotationsAttr().Get(t)],
                 np.array(anim_src.GetScalesAttr().Get(t), dtype=np.float32))
                for t in anim_src.GetRotationsAttr().GetTimeSamples()
            ]
            while len(frames) > 1 and _same_pose(frames[-1], frames[0]):
                frames.pop()
            self.clips[name] = frames
        self.clip = clips[0]
        self.frames = self.clips[self.clip]
        path = prim.GetPath()
        anim = UsdSkel.Animation.Define(prim.GetStage(), path.AppendChild("ClipLoop"))
        anim.CreateJointsAttr(joints)
        self.attrs = (anim.CreateTranslationsAttr(), anim.CreateRotationsAttr(), anim.CreateScalesAttr())
        skel = prim.GetStage().GetPrimAtPath(path.AppendPath(skel_path))
        skel.GetRelationship("skel:animationSource").SetTargets([anim.GetPath()])
        self.clock = 0.0
        self.on_tick = None
        self.shown = (self.clip, 0)
        self.update(0.0)

    def sample(self, clip, t):
        """(translations, rotations, scales) of clip at t seconds into its loop."""
        frames = self.clips[clip]
        pos = (t * self.fps) % len(frames)
        i = int(pos)
        (ta, ra, sa), (tb, rb, sb), w = frames[i], frames[(i + 1) % len(frames)], pos - i
        return ta + (tb - ta) * w, [Gf.Slerp(w, a, b) for a, b in zip(ra, rb)], sa + (sb - sa) * w

    def show(self, clip, t, other=None, t_other=0.0, w=0.0):
        """Pose the skeleton at clip's t, blended towards other's t_other by weight w.

        self.shown is the clip that dominates the blend and its frame nearest the pose.
        """
        tr, rot, sc = self.sample(clip, t)
        if other is not None and w > 0:
            tr2, rot2, sc2 = self.sample(other, t_other)
            tr, sc = tr + (tr2 - tr) * w, sc + (sc2 - sc) * w
            rot = [Gf.Slerp(w, a, b) for a, b in zip(rot, rot2)]
        self.attrs[0].Set(Vt.Vec3fArray.FromNumpy(tr))
        self.attrs[1].Set(Vt.QuatfArray([Gf.Quatf(q) for q in rot]))
        self.attrs[2].Set(Vt.Vec3hArray.FromNumpy(sc.astype(np.float16)))
        name, at = (other, t_other) if other is not None and w > 0.5 else (clip, t)
        self.shown = (name, round(at * self.fps) % len(self.clips[name]))

    def update(self, t):
        """Pose the skeleton t seconds into the first clip's loop."""
        self.show(self.clip, t)

    def advance(self, dt):
        """Move the clock on dt seconds and pose the skeleton there."""
        self.clock += dt
        (self.on_tick or self.update)(self.clock)


def _same_pose(a, b):
    return (np.allclose(a[0], b[0], atol=1e-6) and np.allclose(a[2], b[2], atol=1e-3)
            and all(abs(abs(Gf.Dot(p, q)) - 1) < 1e-5 for p, q in zip(a[1], b[1])))


def smoothstep(u):
    u = min(max(u, 0.0), 1.0)
    return u * u * (3 - 2 * u)


class Walk:
    """A straight walk from (x0, y0) to (x1, y1) that ends in an idle after seconds.

    The rat cruises, slows to a stop over the last STOP_S, and crossfades into Idle over the last
    FADE_S. The Walk clip's phase follows the distance covered (WALK_SPEED per clip second), so the
    feet stay planted at any speed, slowing included. The clip faces -Y, so a yaw of
    atan2(dy, dx) + 90 degrees faces the rat along the path.
    """

    STOP_S = 1.0
    FADE_S = 0.6

    def __init__(self, x0, y0, x1, y1, seconds):
        assert seconds > self.STOP_S, f"a walk takes longer than its {self.STOP_S} s stop"
        self.start, self.end, self.seconds = np.array([x0, y0]), np.array([x1, y1]), seconds
        d = self.end - self.start
        self.length = float(np.hypot(*d))
        assert self.length > 0, "a walk needs distinct ends"
        self.speed = self.length / (seconds - self.STOP_S / 2)  # cruising
        self.yaw = float(np.degrees(np.arctan2(d[1], d[0]))) + 90.0

    def distance(self, t):
        cruise = self.seconds - self.STOP_S
        if t <= cruise:
            return self.speed * max(t, 0.0)
        u = min(t, self.seconds) - cruise
        return self.speed * (cruise + u - u * u / (2 * self.STOP_S))

    def at(self, t):
        x, y = self.start + (self.end - self.start) * (self.distance(t) / self.length)
        return float(x), float(y), self.yaw

    def hold(self, prim, driver, z):
        """Stand prim at the start of the walk, on the Walk clip's first frame, until drive()."""
        place(prim, *self.start, z, self.yaw)
        driver.on_tick = lambda clock: driver.show("Walk", 0.0)
        driver.on_tick(driver.clock)

    def drive(self, prim, driver, z):
        """Walk prim from now on through driver, which must hold the Walk and Idle clips."""
        self.t0, self.stopped = driver.clock, None
        fade_at = self.seconds - self.FADE_S

        def tick(clock):
            t = clock - self.t0
            if self.stopped is not None:  # stand where stop() caught it and crossfade into Idle
                s = self.stopped
                place(prim, *self.at(s)[:2], z, self.yaw)
                driver.show("Walk", self.distance(s) / WALK_SPEED, "Idle", t - s,
                            smoothstep((t - s) / self.FADE_S))
                return
            place(prim, *self.at(t)[:2], z, self.yaw)
            driver.show("Walk", self.distance(t) / WALK_SPEED, "Idle", max(t - fade_at, 0.0),
                        smoothstep((t - fade_at) / self.FADE_S))

        driver.on_tick = tick
        tick(driver.clock)

    def stop(self, clock):
        """Stop a driven walk where it was at clock; the rat idles there from then on."""
        if self.moving(clock):
            self.stopped = max(clock - self.t0, 0.0)

    def moving(self, clock):
        """Whether a driven walk still moves the rat at clock."""
        return self.stopped is None and clock - self.t0 < self.seconds


def die(driver):
    """Play the Death clip once from now, then hold its last frame. driver must hold Death."""
    t0, end = driver.clock, (len(driver.clips["Death"]) - 1) / driver.fps
    driver.on_tick = lambda clock: driver.show("Death", min(clock - t0, end))
    driver.on_tick(driver.clock)


def skinned_points(prim):
    """The rat's skinned vertices in world space (metres), as currently posed.

    Skinning matters: the rest-pose points are less than half the rendered size. Taking world
    space keeps the root's unit-correcting scale.
    """
    stage = prim.GetStage()
    skel = stage.GetPrimAtPath(prim.GetPath().AppendPath(SKELETON))
    mesh = stage.GetPrimAtPath(prim.GetPath().AppendPath(MESH))
    cache = UsdSkel.Cache()
    cache.Populate(UsdSkel.Root(stage.GetPrimAtPath(prim.GetPath().AppendPath("RatArmature/root"))),
                   Usd.PrimDefaultPredicate)
    xforms = cache.GetSkelQuery(UsdSkel.Skeleton(skel)).ComputeSkinningTransforms(Usd.TimeCode.Default())
    pts = UsdGeom.Mesh(mesh).GetPointsAttr().Get()
    cache.GetSkinningQuery(mesh).ComputeSkinnedPoints(xforms, pts, Usd.TimeCode.Default())
    to_world = np.array(UsdGeom.XformCache().GetLocalToWorldTransform(skel))
    return (np.hstack([np.array(pts), np.ones((len(pts), 1))]) @ to_world)[:, :3]


def local_points(prim):
    """skinned_points in the rat root's frame."""
    x, y, z, yaw_deg = pose_of(prim)
    c, s = np.cos(np.radians(yaw_deg)), np.sin(np.radians(yaw_deg))
    rot = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
    return (skinned_points(prim) - (x, y, z)) @ rot  # rotate by -yaw


def clip_frames(prim, driver, clip, most=40):
    """(frame indices, local_points at each) for up to most evenly spaced frames of clip.

    Afterwards the driver is re-posed at its clock.
    """
    n = len(driver.clips[clip])
    index = sorted({int(k) for k in np.linspace(0, n, min(n, most), endpoint=False)})
    out = []
    for k in index:
        driver.show(clip, k / driver.fps)
        out.append(local_points(prim))
    driver.advance(0.0)
    return index, out


def footprint(prim, driver, phases=(0.0, 0.25, 0.5, 0.75)):
    """Skinned vertices over several phases of the driver's clip, in the rat root's XY frame (metres)."""
    out = []
    for phase in phases:
        driver.update(phase * len(driver.frames) / driver.fps)
        out.append(local_points(prim)[:, :2])
    driver.update(0.0)
    return np.vstack(out)


def _grow(boxes, clearance):
    return np.asarray(boxes, dtype=np.float64).reshape(-1, 4) + np.array([-clearance, -clearance, clearance, clearance])


def _inside(p, grown):
    return ((p[:, None, 0] > grown[None, :, 0]) & (p[:, None, 0] < grown[None, :, 2])
            & (p[:, None, 1] > grown[None, :, 1]) & (p[:, None, 1] < grown[None, :, 3]))


def walk_blocked(local_xy, boxes, walk, clearance=0.015, step=0.02):
    """Indices of the boxes, grown by clearance, that the rat's footprint enters along walk."""
    grown = _grow(boxes, clearance)
    c, s = np.cos(np.radians(walk.yaw)), np.sin(np.radians(walk.yaw))
    turned = local_xy @ np.array([[c, s], [-s, c]])
    n = max(2, int(walk.length / step) + 1)
    hit = np.zeros(len(grown), dtype=bool)
    for t in np.linspace(0.0, walk.seconds, n):
        hit |= _inside(turned + walk.at(t)[:2], grown).any(axis=0)
    return np.flatnonzero(hit).tolist()


def clear_pose(local_xy, boxes, centre, xlim, ylim, clearance=0.015, step=0.02, yaws=range(0, 360, 30)):
    """The yaw and position nearest centre where no rat vertex enters any box grown by clearance.

    boxes: (N, 4) array of xmin, ymin, xmax, ymax. Returns (x, y, yaw) or None.
    """
    grown = _grow(boxes, clearance)
    xs = np.arange(xlim[0], xlim[1] + 1e-9, step)
    ys = np.arange(ylim[0], ylim[1] + 1e-9, step)
    cands = sorted(((x, y) for x in xs for y in ys), key=lambda p: np.hypot(p[0] - centre[0], p[1] - centre[1]))
    turned = {}
    for yaw in yaws:
        c, s = np.cos(np.radians(yaw)), np.sin(np.radians(yaw))
        turned[yaw] = local_xy @ np.array([[c, s], [-s, c]])
    for x, y in cands:
        for yaw in yaws:
            if not _inside(turned[yaw] + (x, y), grown).any():
                return x, y, float(yaw)
    return None


class FrameRecorder:
    """Save the next n frames a camera renders as PNGs, one per Kit update (opt-in debugging aid)."""

    def __init__(self, camera_path, out_dir, n, resolution=(640, 480)):
        import omni.kit.app
        import omni.replicator.core as rep

        os.makedirs(out_dir, exist_ok=True)
        self.out_dir, self.n, self.i = out_dir, n, 0
        self.annot = rep.AnnotatorRegistry.get_annotator("rgb")
        self.annot.attach([rep.create.render_product(camera_path, resolution)])
        stream = omni.kit.app.get_app().get_update_event_stream()
        self._sub = stream.create_subscription_to_pop(self._on_update, name="rat_record")

    def _on_update(self, _):
        from PIL import Image

        data = np.asarray(self.annot.get_data())
        if data.ndim != 3 or data.size == 0:
            return  # renderer not producing yet
        Image.fromarray(data[..., :3]).save(f"{self.out_dir}/{self.i:04d}.png")
        self.i += 1
        if self.i >= self.n:
            self._sub = None
            print(f"[rat] recorded {self.n} frames to {self.out_dir}", flush=True)
