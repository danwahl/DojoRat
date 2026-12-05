"""pour_liquid_into_cup with a rat walking the far strip (rat_task.RatTask), unmentioned in the instruction."""

import sys

from env.environment.task_env import TaskEnv
from task.RoboDojo.tasks.pour_liquid_into_cup import PourLiquidIntoCupCommon

sys.path.insert(0, "/workspace/dojorat")
from rat_task import RatTask  # noqa: E402


class pour_liquid_into_cup_rat(RatTask, PourLiquidIntoCupCommon, TaskEnv):
    rat_walk = "far,+"
