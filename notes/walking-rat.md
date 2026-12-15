# The walking rat

`RAT_WALK` (or a task's `rat_walk`) walks the rat along a strip across the table:

- `far` and `near` are strips at y 0.20 and -0.345 (env-local metres). A strip walk starts at
  x -0.55 or 0.55 and stops at the strip's middle, x 0. Add `,+` or `,-` for the direction; `+`
  walks towards +x, from x -0.55.

The rat stands at the start until the first env step, then walks over 5 s of physics
(125 env steps), slowing over the last second and crossfading into an Idle that lasts the rest of
the episode. Each task's four strip walks (`far,+`, `far,-`, `near,+`, `near,-`) end at one of two
points, in view for the whole episode.

## Clearance

The strips sit between the layout objects and the arms. The arm mounts reach y -0.402 at table
height, and in most tasks so does the face of the head camera's mast (a post at x ±0.15). The near
strip clears the mast by 15 mm, and at the arms' home pose the left arm's link6 passes 14 mm from
the rat near x 0, where a near walk stops. The grippers hang over the near strip at home, so on that strip the rat walks under them.

At the first env step a strip moves away from the table's middle, 5 mm at a time,
until the rat stays 15 mm clear of every scene object's bounding box. The far strip may move out
to y 0.30; the near strip cannot move, and a step that finds no clear strip raises. Each box comes
from its meshes' points, since `BBoxCache` trusts a mesh's authored extent and some assets' are
stale (`test_tube_slot`'s is 1e5 times its points).

## Tasks

`dojorat/tasks/<task>_rat.py` walks the rat along the far strip in five RoboDojo tasks, with the
instruction unchanged: `align_blocks`, `plug_in_charger`, `push_T`, `stack_blocks` and
`stack_bowls`. Over their seed-0 layouts:

- The far strip clears every layout but 2 of 55 in `stack_bowls`, where it moves out to clear them.
- The near strip clears every layout in `align_blocks`, `plug_in_charger` and `stack_blocks`. It is
  blocked in `push_T` (2 of 55) and `stack_bowls` (13 of 55), and on those layouts `RAT_WALK=near`
  raises at the first step.

On the near strip only the head camera sees the rat, low in its frame: the strip runs behind and
below both wrist cameras. The far strip is in all three.

When a reset raises, RoboDojo's own error handler fails on a missing `import sys` in
`src/eval_client/main.py` and Isaac hangs in its crash dialog, so batch runs need a timeout.

## Previewing

`scripts/preview_rat.sh TASK LAYOUT RUN_ID [frames]` holds the arms still for 200 env steps and
makes no LLM calls, and records that many frames (default 600, 0 for none) from a camera that
follows the rat. `scripts/rat_cams.sh RUN_ID OUT.mp4 [EPISODE]` tiles the eval's own cameras. A preview takes about four minutes: Kit and RTX start in about 80 s,
and the scene build and the episode take the rest.

## Foot slip

Planted paws slide during each stance. Each paw wants its own body speed (front right
0.079 m/s, front left 0.063, the back paws about 0.060), and none moves at a steady speed within a
stance. `WALK_SPEED` is AnimaSim's Walk gait speed (`hulls.load("rat")["gaits"]["Walk"]`,
0.0598 m/s), the single speed that best keeps the planted paws still: a paw drifts about 3.6 mm net
per stance at it.

Every AnimaSim clip ends on copies of its first frame (Walk on two). `ClipDriver` drops them, or
the loop would pause and slide all four paws together.

Pinning the paws at runtime, by shifting each paw joint through its stance with two-bone IK on
the leg, holds them to 0.1 mm but makes the ankles move unnaturally. A better gait needs a
re-authored clip in AnimaSim.
