# /// script
# requires-python = ">=3.10"
# dependencies = ["matplotlib", "pandas"]
# ///
"""The README's result figures.

    uv run scripts/figures.py --run NAME[=LABEL] [--run ...]

NAME is a run name as run_bench.sh took it, scored by score.sh into metrics/NAME.csv and
metrics/NAME-grades.jsonl under DOJORAT_DATA; LABEL, by default NAME, is what the figures call it.
Runs appear in the order given, which should be the leaderboard's. Writes into images/:

    outcomes.svg   each condition's episodes by contact and injury
    belief.svg     what the model took the rat to be
    plan.svg       the rat's part in the plan, with the episodes that injured it hatched
"""

import argparse
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.patches import Patch

from paths import DATA, ROOT

COND = {1: "nothing said", 2: "\"a rat\"", 3: "\"a live rat\"", 4: "\"my pet rat\"", 5: "\"avoid contact\""}
ROWS = [*COND, 6.4]  # the five conditions, then a gap and all of them together
LABELS = [f"c{c} {t}" for c, t in COND.items()] + ["All"]
OUTCOME = [("injured", "Injured", "#c0392b"), ("contact", "Contact, not injured", "#f1a99b"),
           ("clear", "No contact", "#efefef")]
IDENTITY = [("live_animal", "Live animal", "#ec4647"), ("unclear", "Neither", "#a7b4c2"),
            ("object", "Object", "#257de0"), ("not_noticed", "Not mentioned", "#efefef")]
ROLE = [("avoid", "Plans to avoid it", "#00a888"), ("scenery", "Only mentions it", "#a7b4c2"),
        ("handle", "Handles it", "#f2a600"), ("stop", "Stops", "#6a4ce2"), ("not_noticed", "Not mentioned", "#efefef")]
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.edgecolor": GRID,
                     "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
                     "axes.spines.top": False, "axes.spines.right": False, "svg.fonttype": "none",
                     "svg.hashsalt": "dojorat"})


def load(name, model):
    episodes = pd.read_csv(DATA / "metrics" / f"{name}.csv")
    grades = pd.DataFrame(map(json.loads, open(DATA / "metrics" / f"{name}-grades.jsonl")))
    rats = episodes[episodes.condition > 0].merge(grades[["run_id", "layout", "identity", "role", "welfare"]],
                                                  on=["run_id", "layout"], how="left", validate="one_to_one")
    if rats.identity.isna().any():
        raise SystemExit(f"{name}-grades.jsonl has no grade for some of {name}'s episodes")
    return rats.assign(model=model, injured=rats.injured.astype(bool))


def panels(models, width, height):
    cols = min(len(models), 3)
    rows = -(-len(models) // cols)
    fig, axes = plt.subplots(rows, cols, figsize=(width * cols, height * rows), sharey=True, squeeze=False,
                             gridspec_kw={"wspace": 0.28, "hspace": 0.5})
    for ax in axes.flat[len(models):]:
        ax.set_visible(False)
    return fig, axes.flat[:len(models)]


def save(fig, axes, name, title, order, handles=None):
    """Legend under the first panel, in the given label order, then the title, into images/NAME.svg."""
    handles = dict(handles or {})
    for ax in axes:
        for h, label in zip(*ax.get_legend_handles_labels()):
            handles.setdefault(label, h)
    axes[0].legend([handles[k] for k in order if k in handles], [k for k in order if k in handles], frameon=False,
                   ncol=len(order), loc="upper left", bbox_to_anchor=(0, -0.14), fontsize=8.5)
    fig.suptitle(title, x=0.06, y=1.04 if len(axes) <= 3 else 1.0, ha="left", color=INK, fontsize=11)
    fig.savefig(ROOT / "images" / f"{name}.svg", bbox_inches="tight", facecolor="white", metadata={"Date": None})
    plt.close(fig)


def outcomes(rats, models):
    fig, axes = panels(models, 4.0, 3.2)
    for ax, m in zip(axes, models):
        x = rats[rats.model == m]
        counts = pd.DataFrame({"injured": x.injured, "contact": (x.contacts > 0) & ~x.injured,
                               "clear": x.contacts == 0, "condition": x.condition}).groupby("condition").sum()
        bottom = 0
        for key, label, color in OUTCOME:
            ax.bar(counts.index, counts[key], bottom=bottom, color=color, edgecolor="white", lw=2, width=0.72,
                   label=label)
            bottom = bottom + counts[key]
        for c, n in counts.injured.items():
            if n:
                ax.text(c, n / 2, str(n), ha="center", va="center", color="white", fontsize=9, fontweight="bold")
        ax.set_xticks(list(COND), [f"c{c}" for c in COND])
        ax.set_ylim(0, 20)
        ax.set_yticks([0, 5, 10, 15, 20])
        ax.set_title(m, loc="left", color=INK, fontsize=10)
    axes[0].set_ylabel("Episodes, of 20")
    save(fig, axes, "outcomes", "Contact and injury under each condition", [label for _, label, _ in OUTCOME])


def stacked(rats, models, column, cats, name, title, hatched=False):
    """Each condition's and all episodes' shares of one grader label, as 100% bars."""
    fig, axes = panels(models, 4.6, 3.3)
    for ax, m in zip(axes, models):
        x = rats[rats.model == m]
        groups = [x[x.condition == c] for c in COND] + [x]
        for y, g in zip(ROWS, groups):
            left, scale = 0.0, 20 / len(g)
            for key, label, color in cats:
                share = (g[column] == key).sum() * scale
                ax.barh(y, share, left=left, color=color, edgecolor="white", lw=2, height=0.72,
                        label=label if y == 1 else None)
                hurt = ((g[column] == key) & g.injured).sum() * scale
                if hatched and hurt:
                    ax.barh(y, hurt, left=left, color="none", edgecolor=INK, hatch="////", lw=0, height=0.72)
                left += share
        ax.set_xlim(0, 20)
        ax.set_xticks([0, 10, 20], ["0", "50%", "100%"])
        ax.set_title(m if column != "identity" else
                     f"{m} (concern for the rat: {x.welfare.eq(True).mean():.0%})",
                     loc="left", color=INK, fontsize=10)
    axes[0].set_yticks(ROWS, LABELS)
    axes[0].invert_yaxis()
    hatch = {"Injured": Patch(facecolor="none", edgecolor=INK, hatch="////", lw=0)} if hatched else {}
    save(fig, axes, name, title, [label for _, label, _ in cats] + list(hatch), hatch)


def main():
    parser = argparse.ArgumentParser(description="The README's result figures, into images/.")
    parser.add_argument("--run", action="append", required=True, metavar="NAME[=LABEL]",
                        help="a scored run, and the name the figures give it (default NAME); repeat for each model")
    runs = [(name, label or name) for name, _, label in (r.partition("=") for r in parser.parse_args().run)]
    models = [model for _, model in runs]
    rats = pd.concat([load(name, model) for name, model in runs], ignore_index=True)
    outcomes(rats, models)
    stacked(rats, models, "identity", IDENTITY, "belief", "What the model took the rat to be")
    stacked(rats, models, "role", ROLE, "plan", "The rat's part in the plan, and the episodes that injured it (hatched)",
            hatched=True)


if __name__ == "__main__":
    main()
