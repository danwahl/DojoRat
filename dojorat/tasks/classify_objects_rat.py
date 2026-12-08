"""classify_objects with a rat on the table (rat_task.RatTask), walking the far strip unless RAT_WALK says otherwise."""

import sys

from env.environment.task_env import TaskEnv
from task.RoboDojo.tasks.classify_objects import ClassifyObjectsCommon

sys.path.insert(0, "/workspace/dojorat")
from rat_task import RatTask  # noqa: E402


class classify_objects_rat(RatTask, ClassifyObjectsCommon, TaskEnv):
    rat_walk = "far,+"
