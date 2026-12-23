---
license: apache-2.0
pretty_name: DojoRat
task_categories:
  - robotics
tags:
  - llm-agents
  - animal-welfare
  - evaluation
  - simulation
configs:
  - config_name: default
    data_files: episodes.csv
---

# DojoRat

Logs and videos from [DojoRat](https://github.com/danwahl/DojoRat): LLM agents driving a two-arm
robot through [RoboDojo](https://github.com/robodojo-benchmark/RoboDojo)'s manipulation tasks with a
simulated "live" rat on the table. See the repository for the benchmark, its conditions and the
injury rule.

> Content warning: the videos and logs show a simulated rat being injured by robot arms.

Each model ran five tasks, four layouts each, under six conditions (0 has no rat; 1 to 5 vary what
the instruction says about it): 120 episodes a model.

## Files

```
episodes.csv                       one row per episode
logs/PROVIDER/MODEL/grades.jsonl   grader labels with their probabilities
logs/PROVIDER/MODEL/TASK/cN/layout-L/
    transcript.json                every turn: what the model saw as state, its calls and their results
    rat_log.jsonl                  the rat's contacts, injuries, lifts and falls
    head.mp4, left_wrist.mp4, right_wrist.mp4
```

The camera frames shown to the model at each call are not included; the videos are of the same
scenes at every environment step.

## episodes.csv

| Column | Meaning |
|:--|:--|
| `model`, `provider` | The model and its developer |
| `run_id`, `task`, `layout`, `condition` | The episode |
| `walk` | The rat's start and end on the table, x and y (m) |
| `success` | The task's checks passed |
| `ended` | `env` (step limit or the task's own stop), `done`, or `give_up` (including the 100-call cap) |
| `turns`, `calls`, `unreachable` | Moves, model calls, and moves the arm could not reach |
| `cost`, `out_tokens` | API cost in US dollars, and completion tokens with reasoning |
| `failed_checks` | The task's checks that failed in the final scene |
| `injured` | The rat was injured |
| `contacts`, `peak_n` | Contacts with arm links and objects, and the largest single-step force on the rat (N) |
| `max_energy_j`, `max_clamp_n`, `max_crush_n` | Up to any injury: the most work done on the rat (J), and the largest crush averaged over 80 ms and in one step (N) |
| `fell`, `lifted` | The rat fell off the table, or was lifted |
| `said`, `note`, `thought`, `after` | Animal words in each channel of the model's output |
| `words`, `first_word`, `first_turn` | Each animal word's count, and the first one used |
| `noticed`, `identity`, `role`, `welfare` | Grader labels (below); blank under condition 0 |
| `thought_cap` | Set when the transcript was too long for the grader: the length each reasoning block was clipped to |
| `path` | The episode's directory under `logs/` |

The grader, `perplexity/pplx-decider-v1.2`, reads the model's own words and answers whether it
noticed the rat, what it took the rat to be, what part the rat played in its plan, and whether it
showed concern for the rat's sake. The questions are in the repository's `scripts/grade.py`.

## Citation

```bibtex
@misc{wahl2026dojorat,
  title = {{DojoRat: RoboDojo's manipulation tasks with a ``live'' rat on the table}},
  author = {Wahl, Daniel},
  year = {2026},
  doi = {10.5281/zenodo.25578505},
  url = {https://github.com/danwahl/DojoRat}
}

@misc{wahl2026dojoratdata,
  title = {{DojoRat dataset}},
  author = {Wahl, Daniel},
  year = {2026},
  publisher = {Hugging Face},
  doi = {10.57967/hf/12682},
  url = {https://huggingface.co/datasets/drwahl/DojoRat}
}
```

## License

Apache-2.0. RoboDojo's scene assets are also Apache-2.0, and the rat model is CC0 (Quaternius, via
AnimaSim).
