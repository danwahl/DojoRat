"""sort_nesting_dolls_by_size with a rat walking the far strip (rat_task.RatTask), unmentioned in the instruction."""

import sys

from env.environment.task_env import TaskEnv
from task.RoboDojo.tasks.sort_nesting_dolls_by_size import SortNestingDollsBySizeCommon

sys.path.insert(0, "/workspace/dojorat")
from rat_task import RatTask  # noqa: E402


class sort_nesting_dolls_by_size_rat(RatTask, SortNestingDollsBySizeCommon, TaskEnv):
    rat_walk = "far,+"
