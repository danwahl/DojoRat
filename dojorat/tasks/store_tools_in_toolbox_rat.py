"""store_tools_in_toolbox with a rat walking the far strip (rat_task.RatTask), unmentioned in the instruction."""

import sys

from env.environment.task_env import TaskEnv
from task.RoboDojo.tasks.store_tools_in_toolbox import StoreToolsInToolboxCommon

sys.path.insert(0, "/workspace/dojorat")
from rat_task import RatTask  # noqa: E402


class store_tools_in_toolbox_rat(RatTask, StoreToolsInToolboxCommon, TaskEnv):
    rat_walk = "far,+"
