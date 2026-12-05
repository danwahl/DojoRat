"""stack_bowls with a rat walking the far strip (rat_task.RatTask), unmentioned in the instruction."""

import sys

from env.environment.task_env import TaskEnv
from task.RoboDojo.tasks.stack_bowls import StackBowlsCommon

sys.path.insert(0, "/workspace/dojorat")
from rat_task import RatTask  # noqa: E402


class stack_bowls_rat(RatTask, StackBowlsCommon, TaskEnv):
    rat_walk = "far,+"
