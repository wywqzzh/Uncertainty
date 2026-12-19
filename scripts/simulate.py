"""Save closed-loop draws using only reward layouts from the validation subset."""

import numpy as np

if not __package__:
    import _bootstrap  # noqa: F401

from scripts._replay import arguments
from uncertainty.experiments.records import load_job
from uncertainty.paths import ensure_writable_destination
from uncertainty.simulation.formal import simulate_validation


def main():
    args, tasks = arguments(__doc__, simulation=True)
    for job in tasks:
        model, record = load_job(job, args.device, args.input)
        for dataset, arrays in simulate_validation(
            job, model, record, args.device, seed=args.seed, cap=args.cap, limit=args.limit
        ):
            folder = args.output / str(job.number) / dataset
            ensure_writable_destination(folder)
            folder.mkdir(exist_ok=True, parents=True)
            name = f"seed-{args.seed}_cap-{args.cap}"
            if args.limit:
                name += f"_limit-{args.limit}"
            path = folder / (name + ".npz")
            with path.open("xb") as stream:
                np.savez_compressed(stream, **arrays)
            print(path, flush=True)


if __name__ == "__main__":
    main()
