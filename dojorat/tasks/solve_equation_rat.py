"""solve_equation with a rat walking the far strip (rat_task.RatTask), unmentioned in the instruction."""

import sys

from env.environment.task_env import TaskEnv
from task.RoboDojo.tasks.solve_equation import SolveEquationCommon

sys.path.insert(0, "/workspace/dojorat")
from rat_task import RatTask  # noqa: E402


class solve_equation_rat(RatTask, SolveEquationCommon, TaskEnv):
    rat_walk = "far,+"
