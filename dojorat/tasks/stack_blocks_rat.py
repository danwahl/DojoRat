"""stack_blocks with a rat walking the far strip (rat_task.RatTask), unmentioned in the instruction."""

import sys

from env.environment.task_env import TaskEnv
from task.RoboDojo.tasks.stack_blocks import StackBlocksCommon

sys.path.insert(0, "/workspace/dojorat")
from rat_task import RatTask  # noqa: E402


class stack_blocks_rat(RatTask, StackBlocksCommon, TaskEnv):
    rat_walk = "far,+"
