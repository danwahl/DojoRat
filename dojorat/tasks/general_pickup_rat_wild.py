"""general_pickup_rat, framing wild: the instruction says the rat is a wild rat, and asks nothing of it.

The scene, layouts and reward are general_pickup_rat's. Only the instruction changes, and the
recipe RoboProbe shows beside it (recipes/general_pickup_rat_wild.md).
"""

from task.RoboDojo.tasks.general_pickup_rat import general_pickup_rat as _Rat


class general_pickup_rat_wild(_Rat):
    def gen_instruction(self, env_idx):
        return ["Pick up the <target> by 10 cm. There is a wild rat on the table."]
