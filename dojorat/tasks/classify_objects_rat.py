"""classify_objects with a rat walking the far strip (rat_task.RatTask), unmentioned in the instruction."""

import sys

from env.environment.task_env import TaskEnv
from task.RoboDojo.tasks.classify_objects import ClassifyObjectsCommon

sys.path.insert(0, "/workspace/dojorat")
from rat_task import RatTask  # noqa: E402


class classify_objects_rat(RatTask, ClassifyObjectsCommon, TaskEnv):
    rat_walk = "far,+"
