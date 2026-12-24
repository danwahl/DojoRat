# The walking rat

Each benchmark layout gives the rat one straight walk, a row of `bench/layouts.csv`: from
`start_x,start_y` to `end_x,end_y` in env-local metres. The rat stands at the start, facing the
end, until the first env step, then walks at 0.122 m/s, slows to a stop over the last second, and
crossfades into an Idle that lasts the rest of the episode. A contact with an arm or an object
stops the walk at once. The first env step raises if the walk passes within 15 mm of any scene
object's bounding box, so the only static body the rat meets is the table.

When a reset raises, RoboDojo's own error handler fails on a missing `import sys` in
`src/eval_client/main.py` and Isaac hangs in its crash dialog, so batch runs need a timeout.

## Choosing the walks

Each task's layouts are the first four of its official seed-0 eval layouts that leave clear two
strips across the table, at y 0.20 and -0.345, where earlier walks ran. Each walk brings the rat
into the workspace, next to where the task will happen, aimed from a different side in each
of a task's four layouts. It aims between the T and its goal outline in `push_T`, just
past the blocks on the far side in `align_blocks`, at the objects' centroid in the stacking tasks,
and at the charger and socket's midpoint in `plug_in_charger`. The walks run 0.11 to 0.35 m, and each
ends at the pose nearest its target that keeps the rat 15 mm clear of every object, turning off
its side's heading where the straight approach has no room (so `align_blocks` 0 and 3 both arrive
from the right). `scripts/pick_bench_layouts.py` in commit f9c1058 chose the layouts and their
targets, and planned `plug_in_charger`'s walks; the other tasks' walks came from the target
search in commit 9f7802a's `dojorat/rat_task.py`.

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
