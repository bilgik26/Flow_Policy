"""
Deterministic sampling of LIBERO-plus perturbation-category eval episodes.

LIBERO-plus (https://github.com/sylvestf/LIBERO-plus) replaces each vanilla
LIBERO suite's ~10 tasks with thousands of perturbed variants (one bddl/init
file pair per variant), classified by `libero/libero/benchmark/
task_classification.json` into 7 categories (e.g. "Camera Viewpoints",
"Sensor Noise") -- see its README for the full list. Each variant already IS
one fully-specified perturbed trial (LIBERO-plus's own protocol runs
num_trials_per_task=1 per variant, unlike vanilla LIBERO's 50).

`sample_perturbation_eval_tasks` pools every (suite, task_id) sharing a
category across `suite_names`, then deterministically samples
`episodes_per_category` of them per category, seeded by `split_seed` --
independent of `training.seed`, so the sampled task_ids never change across
training runs/checkpoints and success rates stay comparable epoch-to-epoch.
Returns one `LiberoRunner` `eval_tasks` entry per (category, suite) with at
least one sampled task, tagged `group=<category slug>` so LiberoRunner's
existing group-aggregation (see libero_runner.py's `all_success_by_group`)
reports one `mean_<category_slug>_success_rates` per category, pooled across
suites, with no changes needed to the rollout loop itself.
"""

import json
import pathlib
import zlib
from typing import Dict, List, Tuple

import numpy as np


def _load_task_classification(suite_name: str) -> List[dict]:
    from libero.libero import get_libero_path

    path = (
        pathlib.Path(get_libero_path("benchmark_root"))
        / "benchmark"
        / "task_classification.json"
    )
    with open(path) as f:
        return json.load(f)[suite_name]


def _category_slug(category: str) -> str:
    return category.lower().replace(" ", "_")


def sample_perturbation_eval_tasks(
    suite_names: List[str],
    episodes_per_category: int,
    split_seed: int,
) -> List[dict]:
    by_category: Dict[str, List[Tuple[str, int]]] = {}
    for suite in suite_names:
        for item in _load_task_classification(suite):
            # task_classification.json's "id" is 1-indexed; LiberoEnv/
            # get_task() index task_ids from 0.
            by_category.setdefault(item["category"], []).append((suite, item["id"] - 1))

    eval_tasks = []
    for category in sorted(by_category):
        pool = by_category[category]
        rng = np.random.default_rng((split_seed, zlib.crc32(category.encode())))
        chosen = [pool[i] for i in rng.permutation(len(pool))[:episodes_per_category]]

        tasks_by_suite: Dict[str, List[int]] = {}
        for suite, task_id in chosen:
            tasks_by_suite.setdefault(suite, []).append(task_id)

        for suite, task_ids in tasks_by_suite.items():
            eval_tasks.append(
                {
                    "task_suite_name": suite,
                    "task_ids": sorted(task_ids),
                    "eval_episodes_per_task": 1,
                    "group": _category_slug(category),
                }
            )
    return eval_tasks
