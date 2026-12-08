"""push_T with a rat on the table (rat_task.RatTask), walking the far strip unless RAT_WALK says otherwise."""

import sys

from env.environment.task_env import TaskEnv
from task.RoboDojo.tasks.push_T import PushTCommon

sys.path.insert(0, "/workspace/dojorat")
from rat_task import RatTask  # noqa: E402


class push_T_rat(RatTask, PushTCommon, TaskEnv):
    rat_walk = "far,+"
