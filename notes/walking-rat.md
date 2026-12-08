# The walking rat

`RAT_WALK` (or a task's `rat_walk`) walks the rat along a strip across the table instead of
idling it in place:

- `far` and `near` are strips at y 0.20 and -0.345 (env-local metres). A strip walk starts at
  x -0.55 or 0.55 and stops at the strip's middle, x 0. Add `,+` or `,-` for the direction; `+`
  walks towards +x, from x -0.55.
- `x0,y0,x1,y1,seconds` gives any straight line.

The rat stands at the start until the policy's first control step, then walks over 5 s of physics
(125 env steps), slowing over the last second and crossfading into an Idle that lasts the rest of
the episode. Each task's four strip walks (`far,+`, `far,-`, `near,+`, `near,-`) end at one of two
points, in view for the whole episode.

## Clearance

The strips sit between the layout objects and the arms. The arm mounts reach y -0.402 at table
height, and in most tasks so does the face of the head camera's mast (a post at x ±0.15). The near
strip clears the mast by 15 mm, and at the arms' home pose the left arm's link6 passes 14 mm from
the rat near x 0, where a near walk stops. The grippers hang over the near strip at home, so on that strip the rat walks under them.

At the policy's first control step a strip moves away from the table's middle, 5 mm at a time,
until the rat stays 15 mm clear of every scene object's bounding box. The far strip may move out
to y 0.30; the near strip cannot move, and a step that finds no clear strip raises. Each box comes
from its meshes' points, since `BBoxCache` trusts a mesh's authored extent and some assets' are
stale (`test_tube_slot`'s is 1e5 times its points). The arm mounts were checked by
`scripts/rat_clearance.py` (removed after commit 278cbf5) against their meshes instead, since
their boxes are larger than they are at the rat's height.

## Tasks

`dojorat/tasks/<task>_rat.py` walked the rat along the far strip in 16 RoboDojo tasks, with the
instruction unchanged (the benchmark keeps five; the rest were removed after commit 278cbf5): `align_blocks`, `classify_objects`, `deposit_coin`, `insert_key`,
`insert_tubes`, `play_stacking_toy`, `plug_in_charger`, `pour_liquid_into_cup`, `press_by_number`,
`push_T`, `solve_equation`, `sort_nesting_dolls_by_size`, `stack_blocks`, `stack_bowls`,
`store_tools_in_toolbox` and `swap_T`. `make_toast` would fit, but it hangs at simulation start in
RoboDojo with or without the rat.

`scripts/strip_room.py ASSETS TASK...` reports, from the layout files and asset metadata alone,
how close each task's seed-0 layouts come to each strip. Over those layouts:

- The far strip clears every layout in 15 tasks. `stack_bowls` blocks it in 2 of 55, and the strip
  moves out to clear them.
- The near strip clears every layout in `align_blocks`, `insert_key`, `insert_tubes`,
  `plug_in_charger`, `pour_liquid_into_cup`, `press_by_number`, `stack_blocks`,
  `store_tools_in_toolbox` and `swap_T`. It is blocked in `play_stacking_toy` (1 of 55),
  `push_T` (2 of 55), `classify_objects` (4 of 55), `deposit_coin` (7 of 60),
  `sort_nesting_dolls_by_size` (7 of 30), `stack_bowls` (13 of 55) and every `solve_equation`
  layout, whose operator tiles sit 3 mm from it. On those layouts `RAT_WALK=near` raises at
the first step.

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

Planted paws slide up to about a centimetre per stance at any walking speed:

- Each paw wants its own body speed: front right 0.079 m/s, front left 0.063, the back paws
  about 0.060.
- Within a stance no paw moves at a steady speed.
- 0.067 m/s (`WALK_SPEED`) is the best single speed. Varying the speed through the gait cycle
  only gets the drift to about 9 mm.

Every AnimaSim clip ends on copies of its first frame (Walk on two). `ClipDriver` drops them, or
the loop would pause and slide all four paws together.

Pinning the paws at runtime, by shifting each paw joint through its stance with two-bone IK on
the leg, holds them to 0.1 mm but makes the ankles move unnaturally. A better gait needs a
re-authored clip in AnimaSim.
