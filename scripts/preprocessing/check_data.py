"""按正式数据集统计筛选、注视去重和试次数量，不计算任何模型预测。"""

import argparse
from pathlib import Path

import joblib
import pandas as pd

from uncertainty.config import default_config
from uncertainty.data.datasets import DATASETS, DATASET_PATHS, frozen_split
from uncertainty.data.splits import select_trials


def counts(name):
    path = DATASET_PATHS[name]
    full = joblib.load(path)
    valid = select_trials(full, name, default_config()["data"]["yaya_reveal_radius"])
    original = joblib.load(path.with_name(path.name.replace("_dedup", "")))
    before = original.set_index("trial_uid").loc[valid.trial_uid].fixation_seq.map(len)
    after = valid.fixation_seq.map(len)
    split = frozen_split(name)
    return dict(
        dataset=name,
        raw=len(full),
        invalid_choice=int((~full.choice_valid).sum()),
        excluded_radius=int(full.choice_valid.sum() - len(valid)),
        trials=len(valid),
        sessions=valid.session_id.nunique(),
        fixations_before=before.sum(),
        fixations_after=after.sum(),
        zero_fixations=after.eq(0).sum(),
        **{k: len(v) for k, v in split.items()}
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    frame = pd.DataFrame(map(counts, DATASETS))
    print(frame.to_string(index=False))
    if args.output:
        frame.to_csv(args.output, index=False)


if __name__ == "__main__":
    main()
