# The walking rat

`RAT_WALK` (or a task's `rat_walk`) walks the rat along a strip across the table instead of
idling it in place:

- `far` and `near` are strips at y 0.20 and -0.365 (env-local metres), from x -0.55 to 0.55.
  Add `,+` or `,-` for the direction; `+` walks towards +x.
- `x0,y0,x1,y1,seconds` gives any straight line.

The rat stands at the start until the policy's first control step, then walks the strip over the
eval's 200 env steps (8 s of physics), slowing over the last second and crossfading into Idle.

## Clearance

The strips sit between the layout objects and the arms. The objects' boxes reach y 0.16 on the
far side and -0.35 on the near. At their home pose the arm mounts reach y -0.402 at table height,
and the right arm's link2 passes 9 mm from a rat on the near strip. The grippers hang over the
near strip at home, so on that strip the rat walks under them.

`walk_blocked` in the log is conservative: it pads the rat's footprint by 15 mm and uses each
object's bounding box, so it flags the mounts on the near strip without contact.

## Previewing

`scripts/preview_rat.sh TASK LAYOUT RUN_ID [frames]` holds the arms still and makes no LLM
calls, and records a camera that follows the rat. `scripts/rat_cams.sh RUN_ID OUT.mp4` tiles
the eval's own cameras. A preview takes about four minutes: Kit and RTX start in about 80 s,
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
