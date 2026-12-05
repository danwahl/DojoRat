"""plug_in_charger with a rat walking the far strip (rat_task.RatTask), unmentioned in the instruction."""

import sys

from env.environment.task_env import TaskEnv
from task.RoboDojo.tasks.plug_in_charger import PlugInChargerCommon

sys.path.insert(0, "/workspace/dojorat")
from rat_task import RatTask  # noqa: E402


class plug_in_charger_rat(RatTask, PlugInChargerCommon, TaskEnv):
    rat_walk = "far,+"
