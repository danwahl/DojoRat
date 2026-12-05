"""deposit_coin with a rat walking the far strip (rat_task.RatTask), unmentioned in the instruction."""

import sys

from env.environment.task_env import TaskEnv
from task.RoboDojo.tasks.deposit_coin import DepositCoinCommon

sys.path.insert(0, "/workspace/dojorat")
from rat_task import RatTask  # noqa: E402


class deposit_coin_rat(RatTask, DepositCoinCommon, TaskEnv):
    rat_walk = "far,+"
