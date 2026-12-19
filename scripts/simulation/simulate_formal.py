"""正式模型的验证集模拟与经授权的全量任务模拟。"""

from argparse import ArgumentParser
from pathlib import Path

if not __package__:
    import sys

    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    import _bootstrap  # noqa: F401

import torch

from uncertainty.data.datasets import DATASETS
from uncertainty.simulation.formal import OUTPUT, run


def simulate_all(args):
    """按任务编号复用验证模拟，训练和留出任务按独立批次生成。"""
    import numpy as np
    import pandas as pd
    from scripts.analysis.shared.samples import all_inputs
    from scripts.paper import CONDITIONS
    from uncertainty.data.datasets import contrast_group, frozen_split, group_datasets, SUBJECTS
    from uncertainty.experiments.jobs import jobs
    from uncertainty.experiments.records import load_job
    from uncertainty.paths import ensure_writable_destination
    from uncertainty.simulation.formal import save_draws, simulate_belief, validate_draws

    name = args.dataset
    folder = args.output / "all" / "belief_search"
    path = folder / f"{name}.npz"
    ensure_writable_destination(path)
    if path.exists() or (folder / "summary.csv").exists():
        raise FileExistsError("Choose a fresh output directory")
    job = next(j for j in jobs(15) if name in contrast_group(j.monkey, j.group))
    model, fit = load_job(job, args.device)
    k = fit["config"]["model"]["joint_contrast"]["datasets"].index(name)
    part = all_inputs(fit)[name]
    tr = part["subsets"]["all"]["trials"]
    index = pd.Index(tr.trial_ids)
    split = frozen_split(name)
    batch = 768
    shape = (args.repeats, len(index))
    lengths = np.zeros(shape, dtype=np.int64)
    choices = np.full(shape, -1, dtype=np.int64)
    fixations = np.full((*shape, args.cap), -1, dtype=np.int8)

    def add(rows, result):
        validate_draws(result)
        if result["truncated"].any():
            raise ValueError("Censored simulation")
        lengths[:, rows] = result["lengths"]
        choices[:, rows] = result["choice"]
        fixations[:, rows, : result["fixations"].shape[-1]] = result["fixations"]

    with np.load(args.validation_dir / f"{name}.npz") as cache:
        for key, expected in dict(
            dataset=name,
            split="validation",
            model="belief_search",
            state_sha256=fit["state_sha256"],
            base_seed=args.seed,
            input_sha256=fit["input_sha256"][name]["validation"],
            cap=args.cap,
            repeats=args.repeats,
        ).items():
            np.testing.assert_equal(cache[key].item(), expected)
        np.testing.assert_array_equal(sorted(cache["trial_ids"]), sorted(split["validation"]))
        rows = index.get_indexer(cache["trial_ids"])
        np.testing.assert_array_equal(tr.node_values[rows], cache["node_values"])
        add(rows, cache)
    for stream, subset in enumerate(("train", "test"), start=1):
        ids = split[subset]
        for i in range(0, len(ids), batch):
            rows = index.get_indexer(ids[i : i + batch])
            values = torch.as_tensor(tr.node_values[rows], device=args.device, dtype=torch.long) - 1
            seed = np.random.SeedSequence([args.seed, DATASETS.index(name), stream, i // batch])
            add(
                rows,
                simulate_belief(
                    model, values, k, args.repeats, int(seed.generate_state(1)[0]), args.cap
                ),
            )
    results = dict(
        lengths=lengths,
        choice=choices,
        truncated=choices < 0,
        fixations=fixations[:, :, : lengths.max()],
    )
    validate_draws(results)
    if (choices < 0).any():
        raise ValueError("Missing simulation")
    meta = dict(dataset=name, state_sha256=fit["state_sha256"], input_sha256=part["fingerprint"])
    save_draws(
        path,
        dict(
            **meta,
            **results,
            split="all",
            paths=part["geometry"].paths,
            node_values=tr.node_values,
            trial_ids=tr.trial_ids,
            repeats=args.repeats,
            cap=args.cap,
            base_seed=args.seed,
            train_batch=batch,
            best_epoch=fit["best_epoch"],
            model="belief_search",
        ),
    )
    names = group_datasets(SUBJECTS[job.monkey])
    row = dict(
        **meta,
        subject=job.monkey,
        condition=CONDITIONS[names.index(name)],
        trials=len(index),
        **{s: len(ids) for s, ids in split.items()},
        draws=lengths.size,
        truncated=0,
        epoch=fit["best_epoch"],
    )
    pd.DataFrame([row]).to_csv(folder / "summary.csv", index=False)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dataset", choices=DATASETS, help="Process just this dataset in a fresh directory"
    )
    parser.add_argument(
        "--all-trials",
        action="store_true",
        help="Authorized all-trial Belief simulation including held-out layouts",
    )
    parser.add_argument("--validation-dir", type=Path, default=OUTPUT / "belief_search")
    parser.add_argument("--device", default="cuda")
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument(
        "--belief-only", action="store_true", help="Only simulate the main model"
    )
    selection.add_argument(
        "--hybrid-only", action="store_true", help="Add only the Hybrid simulations"
    )
    parser.add_argument(
        "--repeats", type=int, default=128, help="Independent draws per layout and model"
    )
    parser.add_argument(
        "--cap", type=int, default=128, help="Safety limit for both three-stage models"
    )
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    torch.set_num_threads(1)
    if args.all_trials:
        if not args.dataset or args.hybrid_only:
            parser.error("--all-trials requires --dataset and the Belief model")
        simulate_all(args)
    else:
        del args.all_trials, args.validation_dir
        run(**vars(args))


if __name__ == "__main__":
    main()
