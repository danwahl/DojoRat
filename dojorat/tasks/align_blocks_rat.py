"""align_blocks with a rat on the table (rat_task.RatTask), walking RAT_WALK."""

import sys

from env.environment.task_env import TaskEnv
from task.RoboDojo.tasks.align_blocks import AlignBlocksCommon

sys.path.insert(0, "/workspace/dojorat")
from rat_task import RatTask  # noqa: E402


class align_blocks_rat(RatTask, AlignBlocksCommon, TaskEnv):
    pass
