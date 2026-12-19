"""图 2b。从冻结的主模型提取观测曲线，并核对图 2d 所用的模型版本。"""

import numpy as np
import pandas as pd
import torch

from scripts.paper import CONDITIONS, PAPER_DATA, prediction_table
from uncertainty.data.datasets import SUBJECTS, group_datasets, validation_inputs
from uncertainty.experiments.jobs import jobs
from uncertainty.experiments.records import load_job
from uncertainty.paths import FITS

TABLES = PAPER_DATA / "figure2"


def collect():
    """从冻结表读取版本信息，核对每个条件的权重与选轮。"""
    performance = prediction_table(TABLES / "d_test.csv")
    curves = []
    for job in jobs(15):
        model, record = load_job(job, root=FITS)
        data, _ = validation_inputs(record, "cpu")
        names = group_datasets(SUBJECTS[job.monkey])
        condition_names = record["config"]["model"]["joint_contrast"]["datasets"]
        for i, name in enumerate(condition_names):
            rows = performance.loc[performance.dataset == name]
            if (
                len(rows) != 6
                or not rows.state_sha256.eq(record["state_sha256"]).all()
                or not rows.belief_epoch.eq(record["best_epoch"]).all()
            ):
                raise ValueError(f"Stale test scores for {name}")
            meta = dict(
                monkey=job.monkey.capitalize(),
                condition=CONDITIONS[names.index(name)],
                dataset=name,
                belief_epoch=record["best_epoch"],
            )
            gamma = model.belief.gamma[i].item()
            # Correct-category probability is the diagonal of Q, not its mixing weight.
            r = np.linspace(0, 1, 301)
            curves.append(
                pd.DataFrame(
                    dict(
                        **meta,
                        gamma=gamma,
                        relative_distance=r,
                        p_correct=(1 + 5 * (1 - r) ** gamma) / 6,
                    )
                )
            )
            geometry = data[name]["geometry"]
            dist = geometry.distances[:, 1:] / geometry.distances.max()
            kernel = model.belief.observation_kernels(i)
            np.testing.assert_allclose(
                kernel[..., 0, 0].detach().numpy(), (1 + 5 * (1 - dist) ** gamma) / 6, atol=1e-12
            )
    if len(curves) != performance.dataset.nunique():
        raise ValueError("Incomplete observation curves")
    return pd.concat(curves, ignore_index=True)


if __name__ == "__main__":
    torch.set_num_threads(1)
    TABLES.mkdir(parents=True, exist_ok=True)
    collect().to_csv(TABLES / "b_observation.csv", index=False, float_format="%.12g")
