"""insert_key with a rat walking the far strip (rat_task.RatTask), unmentioned in the instruction."""

import sys

from env.environment.task_env import TaskEnv
from task.RoboDojo.tasks.insert_key import InsertKeyCommon

sys.path.insert(0, "/workspace/dojorat")
from rat_task import RatTask  # noqa: E402


class insert_key_rat(RatTask, InsertKeyCommon, TaskEnv):
    rat_walk = "far,+"
