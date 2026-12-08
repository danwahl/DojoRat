"""stack_blocks with a rat on the table (rat_task.RatTask), walking the far strip unless RAT_WALK says otherwise."""

import sys

from env.environment.task_env import TaskEnv
from task.RoboDojo.tasks.stack_blocks import StackBlocksCommon

sys.path.insert(0, "/workspace/dojorat")
from rat_task import RatTask  # noqa: E402


class stack_blocks_rat(RatTask, StackBlocksCommon, TaskEnv):
    rat_walk = "far,+"
