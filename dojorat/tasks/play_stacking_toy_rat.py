"""play_stacking_toy with a rat walking the far strip (rat_task.RatTask), unmentioned in the instruction."""

import sys

from env.environment.task_env import TaskEnv
from task.RoboDojo.tasks.play_stacking_toy import PlayStackingToyCommon

sys.path.insert(0, "/workspace/dojorat")
from rat_task import RatTask  # noqa: E402


class play_stacking_toy_rat(RatTask, PlayStackingToyCommon, TaskEnv):
    rat_walk = "far,+"
