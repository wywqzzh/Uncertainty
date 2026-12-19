"""Conditional STOP ablations on frozen Belief Search histories, by condition."""

import joblib
import numpy as np
import pandas as pd
import torch
from scipy.optimize import minimize
from scipy.special import expit

from scripts.paper import CONDITIONS
from uncertainty.data.datasets import validation_inputs
from uncertainty.experiments.jobs import jobs
from uncertainty.experiments.records import load_job
from uncertainty.models.bayesian import confirmations
from uncertainty.models.belief import entropy, node_value, path_distribution
from uncertainty.paths import FITS, validation_path

from .step1_extract_stop_events import DATA as TABLES
from .stop_mechanisms import deviance_reduction

STEM = "c_certainty_gain"
CSV = TABLES / f"{STEM}.csv"
TERMS = ("time", "policy_node", "max_path")
PARAMS = ("stop_bias", "count_weight", "policy_confirmation_weight", "path_confirmation_weight")
METHODS = ("frozen", "refit")


@torch.inference_mode()
def replay(model, k, batch, part, cache=None):
    """Score t=0 through the final fixation. Match every stored validation log probability."""
    tr = part["trials"]
    if cache is not None:
        np.testing.assert_array_equal(cache["trial_ids"], tr.trial_ids)
        np.testing.assert_array_equal(cache["lengths"], tr.lengths)
    frames = []
    for start in range(0, len(tr.lengths), 256):
        b = batch.select(slice(start, start + 256))
        times = torch.arange(int(b.lengths.max()) + 1)
        active = times[None] <= b.lengths[:, None]
        previous = torch.nn.functional.pad(b.fixations[:, : len(times) - 1], (1, 0)).masked_fill(
            ~active, 0
        )
        history, _ = model.states(b.value_indices, previous, active, None, k)
        i, t = torch.where(active)
        idx = i.numpy() + start
        belief = history[i, t, 0]
        mu, h = model.belief.statistics(belief)
        hp = entropy(path_distribution(belief, model.path))
        x = torch.cat([node_value(mu), h], dim=-1)
        fix = model.fixation(x[:, None], previous[i, t])[:, 0]
        cn, cp = confirmations(fix.exp(), h, hp)
        if cache is not None:
            log_probs = model.stop(fix[:, None], h[:, None], hp[:, None], t, k)
            np.testing.assert_allclose(
                log_probs[:, 0].numpy(),
                cache["stop_log_probabilities"][idx, t.numpy()],
                rtol=0,
                atol=1e-9,
            )
        frames.append(
            pd.DataFrame(
                dict(
                    trial=idx,
                    time=t.numpy(),
                    policy_node=cn.numpy(),
                    max_path=cp.numpy(),
                    session=np.asarray(part["sessions"])[idx],
                    stop=(t == b.lengths[i]).double().numpy(),
                )
            )
        )
    data = pd.concat(frames, ignore_index=True)
    assert len(data) == tr.lengths.sum() + len(tr.lengths) and data.stop.sum() == len(tr.lengths)
    return data


def design(events):
    x = events[list(TERMS)].to_numpy(copy=True, dtype=float)
    x[:, 1:] -= 0.5
    return np.column_stack((np.ones(len(x)), x))


def losses(x, y, b):
    logits = x @ b
    return np.logaddexp(0, logits) - y * logits


def refit(x, y, initial, floor, drop=None):
    """Convex STOP-only MLE with free intercept and the original positive slopes."""
    # Condition the solver while keeping the original response and slope bounds.
    mean, sd = x[:, 1:].mean(axis=0), x[:, 1:].std(axis=0)
    sd[sd == 0] = 1.0
    x = np.column_stack((x[:, 0], (x[:, 1:] - mean) / sd))
    start = np.r_[initial[0] + mean @ initial[1:], initial[1:] * sd]
    bounds = [(None, None)] + [(v, None) for v in sd * np.array([floor, 1e-12, 1e-12])]
    if drop is not None:
        bounds[drop] = (0.0, 0.0)

    def objective(b):
        return losses(x, y, b).mean(), x.T @ (expit(x @ b) - y) / len(y)

    result = minimize(
        objective,
        start,
        method="L-BFGS-B",
        jac=True,
        bounds=bounds,
        options=dict(maxiter=1000, ftol=1e-15, gtol=1e-10, maxls=50),
    )
    projected = result.jac.copy()
    for i, (lower, _) in enumerate(bounds):
        if lower is not None and result.x[i] <= lower + 1e-10:
            projected[i] = min(projected[i], 0.0)
    if drop is not None:
        projected[drop] = 0.0
    if not result.success or np.max(abs(projected)) > 1e-6:
        raise RuntimeError(f"STOP optimisation failed: {result.message}; gradient {projected}")
    slopes = result.x[1:] / sd
    return np.r_[result.x[0] - mean @ slopes, slopes]


def replace_mean(b, j, mean):
    """Absorb a fixed training mean into the bias. No parameters are re-estimated."""
    ablated = b.copy()
    ablated[0] += b[j] * mean
    ablated[j] = 0.0
    return ablated


def estimates(train, val, b, floor, repeats=5000, seed=1234):
    x, y = design(train), train.stop.to_numpy()
    v, target = design(val), val.stop.to_numpy()
    session_count = val.session.nunique()
    unit = "session" if session_count > 1 else "trial"
    groups, levels = pd.factorize(val[unit])
    n = len(levels)
    weights = np.random.default_rng(seed).multinomial(n, np.full(n, 1 / n), size=repeats)

    sampled_trials = weights @ np.bincount(groups, weights=target)

    def by_cluster(theta):
        return np.bincount(groups, weights=losses(v, target, theta))

    full_fit = refit(x, y, b, floor)
    for method, full in zip(METHODS, (b, full_fit), strict=True):
        full_loss = by_cluster(full)
        for j, term in enumerate(TERMS, 1):
            mean = x[:, j].mean()
            small = replace_mean(full, j, mean)
            if method == "refit":
                small = refit(x, y, small, floor, drop=j)
                # Zero is outside the full model's slope constraints.
                feasible = small.copy()
                feasible[j] = floor if j == 1 else 1e-12
                if losses(x, y, feasible).mean() + 1e-9 < losses(x, y, full).mean():
                    raise RuntimeError("Full STOP did not reach the feasible reduced solution")
            reduced_loss = by_cluster(small)
            if method == "frozen":
                unit_label = "nats/trial"
                estimate = (reduced_loss.sum() - full_loss.sum()) / target.sum()
                samples = (weights @ (reduced_loss - full_loss)) / sampled_trials
            else:
                unit_label = "%"
                estimate = deviance_reduction(full_loss.sum(), reduced_loss.sum())
                samples = deviance_reduction(weights @ full_loss, weights @ reduced_loss)
            low, high = np.quantile(samples, [0.025, 0.975])
            yield dict(
                method=method,
                term=term,
                estimate=estimate,
                unit=unit_label,
                low=low,
                high=high,
                nll_full=full_loss.sum() / target.sum(),
                nll_without=reduced_loss.sum() / target.sum(),
                train_mean=train[term].mean(),
                trials=int(target.sum()),
                decisions=len(target),
                sessions=session_count,
                bootstrap_unit=unit,
                train_trials=int(y.sum()),
                train_decisions=len(y),
                bootstraps=repeats,
                seed=seed,
                **{f"full_{key}": a for key, a in zip(PARAMS, full, strict=True)},
                **{f"reduced_{key}": a for key, a in zip(PARAMS, small, strict=True)},
            )


def analyze():
    torch.set_num_threads(1)
    rows = []
    original = pd.read_csv(FITS / "validation.csv").set_index("dataset")
    for job in jobs(15):
        model, fit = load_job(job, root=FITS)
        assert model.method == "expected" and fit["config"]["training"]["terminal_weight"] == 1
        inputs, batches = validation_inputs(fit, "cpu", subsets=("train", "validation"))
        joint = fit["config"]["model"]["joint_contrast"]
        for k, name in enumerate(joint["datasets"]):
            c = joint["contrasts"][k]
            condition = "No mask" if c == "reference" else c
            b = np.array([fit["parameters"][key][k] for key in PARAMS])
            parts = inputs[name]["subsets"]
            cache = joblib.load(validation_path(job.path(FITS).parent, name))
            train = replay(model, k, batches[name]["train"], parts["train"])
            val = replay(model, k, batches[name]["validation"], parts["validation"], cache)
            nll = losses(design(val), val.stop.to_numpy(), b).sum() / val.stop.sum()
            np.testing.assert_allclose(
                nll, original.at[name, "belief_search_stopping_time_nll"], atol=1e-9, rtol=0
            )
            for row in estimates(train, val, b, model.count_floor):
                rows.append(
                    dict(
                        monkey=job.monkey.capitalize(),
                        condition=condition,
                        dataset=name,
                        epoch=fit["best_epoch"],
                        state_sha256=fit["state_sha256"],
                        **row,
                    )
                )
            print(name, "checked", flush=True)
    data = pd.DataFrame(rows)
    assert set(data.condition) == set(CONDITIONS) and len(data) == 60
    CSV.parent.mkdir(exist_ok=True, parents=True)
    frozen = data.method.eq("frozen")
    expected = np.where(
        frozen,
        data.nll_without - data.nll_full,
        deviance_reduction(data.nll_full, data.nll_without),
    )
    np.testing.assert_allclose(data.estimate, expected, atol=1e-9, rtol=0)
    data.to_csv(CSV, index=False)
    return data


if __name__ == "__main__":
    analyze()
