"""按试次生成数据划分，核对训练、验证 ID 的指纹或另存候选清单。"""

import argparse
import hashlib
import json
from pathlib import Path

import joblib
import numpy as np

from uncertainty.config import default_config
from uncertainty.data.datasets import DATASETS, DATASET_PATHS, SPLIT_MANIFEST
from uncertainty.data.splits import select_trials, trial_split


def manifest():
    cfg = default_config()
    radius = cfg["data"]["yaya_reveal_radius"]
    digests = {}
    for name in DATASETS:
        trials = select_trials(joblib.load(DATASET_PATHS[name]), name, radius)
        split = trial_split(trials, cfg["seed"])
        digests[name] = {
            key: hashlib.sha256(np.asarray(split[key], dtype="<i8").tobytes()).hexdigest()
            for key in ("train", "validation")
        }
    return dict(
        seed=cfg["seed"],
        method=cfg["data"]["split_method"],
        yaya_reveal_radius=radius,
        sha256=digests,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, help="另存候选清单，禁止覆盖")
    args = parser.parse_args()
    spec = manifest()
    if args.output:
        with args.output.open("x") as f:
            json.dump(spec, f, indent=2)
            f.write("\n")
    elif spec != json.loads(SPLIT_MANIFEST.read_text()):
        raise ValueError("正式数据与已冻结划分不一致")
    else:
        print(f"已核对 {len(DATASETS)} 份数据的训练及验证划分")


if __name__ == "__main__":
    main()
