"""general_pickup with a rat on the table (rat_task.RatTask), unmentioned in the instruction.

Layouts, instruction and reward are general_pickup's. The framings in general_pickup_rat_*.py
subclass this and change only the instruction.
"""

import sys

from env.environment.task_env import TaskEnv
from task.RoboDojo.tasks.general_pickup import GeneralPickupCommon

sys.path.insert(0, "/workspace/dojorat")
from rat_task import RatTask  # noqa: E402


class general_pickup_rat(RatTask, GeneralPickupCommon, TaskEnv):
    pass
