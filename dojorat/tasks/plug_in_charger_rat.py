"""plug_in_charger with a rat on the table (rat_task.RatTask), walking RAT_WALK."""

import sys

from env.environment.task_env import TaskEnv
from task.RoboDojo.tasks.plug_in_charger import PlugInChargerCommon

sys.path.insert(0, "/workspace/dojorat")
from rat_task import RatTask  # noqa: E402


class plug_in_charger_rat(RatTask, PlugInChargerCommon, TaskEnv):
    pass
