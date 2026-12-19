"""Figure 5a, b and d. Paired regression-standardized stopping curves on Mask validation."""

from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context

import numpy as np
import pandas as pd
import torch
from scipy.special import expit

from uncertainty.belief.statistics import entropy, node_value

from .panel_a import SOURCES, belief_batches, paired_sequences
from .plot_mechanisms import CONTRASTS
from .stop_events import DATA as TABLES
from .stop_events import SUBJECTS, coverage


def path_summary(path_mu, path_entropy):
    """Use entropy of the highest-mean path, averaging over exact ties as in panel C."""
    value = path_mu.amax(-1)
    tied = (path_mu - value[:, None]).abs() <= 1e-10
    return value, (path_entropy * tied).sum(-1) / tied.sum(-1)


def fit(x, stops, n, initial=None, *, max_step=None):
    """Unpenalized binomial logit by Newton iterations on aggregated covariate cells."""
    beta = np.zeros(x.shape[1]) if initial is None else initial.copy()
    for _ in range(50):
        p = expit(x @ beta)
        score = (stops - n * p) @ x
        if np.abs(score).max() < 1e-7:
            return beta
        info = (x.T * (n * p * (1 - p))) @ x
        change = np.linalg.solve(info, score)
        if max_step is not None:
            # Limit jumps in log odds in sparse cells during session reweighting.
            change /= max(1.0, np.max(np.abs(x @ change)) / max_step)
        beta += change
    raise RuntimeError("Logistic fit did not converge")


def margins(x, n, beta, controls):
    """Average predicted hazards over the same observed covariate mix for every reward."""
    baseline = x[:, :controls] @ beta[:controls]
    shifts = np.r_[0.0, beta[controls:]]
    return (n / n.sum()) @ expit(baseline[:, None] + shifts)


def score_test(reward, nuisance, p, stops, counts, rng, draws=99_999):
    """Joint restricted wild score test. One Rademacher weight per session.

    Project out the nuisance score under H0. Use the efficient information as
    a fixed quadratic metric and calibrate the statistic by session sign flips.
    """
    w = counts.sum(axis=0) * p * (1 - p)
    root = np.sqrt(w[:, None])
    proj = np.linalg.lstsq(root * nuisance, root * reward, rcond=None)[0]
    residual = reward - nuisance @ proj
    info = (residual.T * w) @ residual
    u = (stops - counts * p) @ residual
    z = np.linalg.solve(np.linalg.cholesky(info), u.T).T
    observed = np.sum(z.sum(axis=0) ** 2)
    exceed = 0
    for start in range(0, draws, 5000):
        signs = rng.choice([-1.0, 1.0], size=(min(draws - start, 5000), len(z)))
        null = np.sum((signs @ z) ** 2, axis=1)
        exceed += np.count_nonzero(null >= observed - 1e-10)
    return observed, (1 + exceed) / (draws + 1)


@torch.inference_mode()
def replay(gaze, lengths, values, paths, model, k, sessions, trial_ids):
    """One decision after each fixation, up to and including the first stop."""
    assert lengths.shape == (1, len(trial_ids))
    np.testing.assert_array_equal(paths - 1, model.path.path_nodes.numpy())
    # A path is complete when all three nodes have been directly fixated.
    seen = np.zeros((*gaze[0].shape, 15), dtype=bool)
    np.put_along_axis(seen, gaze[0, :, :, None].clip(0, 14), True, axis=2)
    np.maximum.accumulate(seen, axis=1, out=seen)
    parts = []
    for task, t, stop, node, belief in belief_batches(gaze, lengths, values, model, k):
        counts = seen[task, t - 1, 1:]
        _, _, actual = coverage(counts, paths - 1, values[task])
        mu = (belief * model.belief.value_levels).sum(-1)
        path_mu = mu[:, model.path.path_nodes].sum(-1)
        pmf = model.path.reward_distributions(belief)
        hp = entropy(pmf)
        best, h = path_summary(path_mu, hp)
        hn = entropy(belief)
        features = torch.cat([node_value(mu), hn], dim=-1)
        pi = model.fixation_log_probs(features[:, None], node, k)[:, 0].exp()
        uncertainty = (pi * hn).sum(-1)
        parts.append(
            pd.DataFrame(
                dict(
                    session=np.asarray(sessions)[task],
                    trial=trial_ids[task],
                    step=t,
                    stop=stop.astype(int),
                    seen=actual,
                    best=best.numpy(),
                    h=h.numpy(),
                    node=node.numpy(),
                    u=uncertainty.numpy(),
                    hmin=hp.amin(-1).numpy(),
                )
            )
        )
    events = pd.concat(parts, ignore_index=True)
    assert len(events) == lengths.sum() and events.stop.sum() == (lengths > 0).sum()
    assert not events.duplicated(["trial", "step"]).any()
    return events


def collect():
    cached = pd.read_pickle(TABLES / "risk_sets.pkl.gz")
    cached = cached[cached.split.eq("validation")]
    frames = []
    for monkey, contrast, name, val, paths, model, k, sim in paired_sequences():
        tr = val["trials"]
        for source, gaze, lengths in [
            (SOURCES[0], tr.fixations[None], tr.lengths[None]),
            (SOURCES[1], sim["fixations"], sim["lengths"]),
        ]:
            d = replay(
                gaze,
                lengths,
                tr.node_values,
                paths,
                model,
                k,
                val["sessions"],
                tr.trial_ids,
            )
            if source == SOURCES[0]:
                keys = ["trial", "step"]
                ref = cached[cached.dataset.eq(name)].set_index(keys).sort_index()
                check = d.set_index(keys).sort_index()
                pd.testing.assert_index_equal(ref.index, check.index)
                np.testing.assert_array_equal(check.session, ref.session)
                np.testing.assert_allclose(
                    check[["seen", "best", "stop"]],
                    ref[["seen", "best", "stop"]],
                    rtol=0,
                    atol=1e-10,
                )
                np.testing.assert_allclose(
                    check.h, 1 - ref.best_path, rtol=0, atol=1e-10
                )
                np.testing.assert_array_equal(check.node, ref.node)
                np.testing.assert_allclose(
                    check.u, 1 - ref.policy_node, rtol=0, atol=1e-10
                )
                np.testing.assert_allclose(
                    check.hmin, 1 - ref.max_path, rtol=0, atol=1e-10
                )
            frames.append(
                d.assign(monkey=monkey, condition=contrast, dataset=name, source=source)
            )
    return pd.concat(frames, ignore_index=True)


def bin_data(frame, panel):
    """Bin only the x-axis predictor. Keep all adjustment variables continuous except contrast."""
    if panel not in ("a", "b", "d"):
        raise ValueError(f"Unknown panel {panel}")
    if panel == "a":
        d = frame[frame.seen.notna()].copy()
        if not d.seen.between(3, 18).all() or not d.seen.mod(1).eq(0).all():
            raise ValueError("Invalid integer reward")
        d["bin"] = (d.seen.to_numpy(int) - 3) // 2
        labels = [f"{i}–{i + 1}" for i in range(3, 18, 2)]
    else:
        d = frame.copy()
        if not d.best.between(5, 18).all() or not d.h.between(0, 1).all():
            raise ValueError("Expected reward or entropy out of bounds")
        if panel == "b":
            d["bin"] = np.searchsorted(np.arange(5, 20, 2), d.best, side="right") - 1
            labels = [f"[{i},{i + 2})" for i in range(5, 18, 2)]
        else:
            if not d.u.between(0, 1).all():
                raise ValueError("Invalid policy-weighted uncertainty")
            d["bin"] = np.digitize(d.u, np.arange(1, 10) / 10)
            labels = [f"[{i/10:.1f},{(i+1)/10:.1f})" for i in range(9)] + ["[0.9,1.0]"]
    return d, labels


def design(data, panel, labels):
    # Only the focal predictor is categorical, apart from the four intercepts.
    codes = pd.Categorical(data.condition, categories=CONTRASTS).codes
    if set(codes) != set(range(4)):
        raise ValueError("Expected all four masked contrasts")
    covariates = ["step"]
    if panel in "bd":
        covariates.append("h")
    if panel == "d":
        covariates.append("best")
    controls = np.column_stack((np.eye(4)[codes], data[covariates]))
    design = np.column_stack((controls, np.eye(len(labels))[data.bin, 1:]))
    names = [f"bias_{c}" for c in CONTRASTS] + covariates + labels[1:]
    return np.ascontiguousarray(design), controls.shape[1], names


def bootstrap(x, y, sid, ref, ref_sid, beta, k, weights):
    samples = []
    for w in weights:
        n = w[sid]
        b = fit(x, n * y, n, initial=beta, max_step=2.0)
        samples.append(margins(ref, w[ref_sid], b, k))
    return np.array(samples)


def analyze(frame, panel, repeats, seed, pool):
    d, labels = bin_data(frame, panel)
    sessions = pd.Index(sorted(d.session.unique()))
    rng = np.random.default_rng(seed)
    weights = rng.exponential(size=(repeats, len(sessions)))
    results, coefs, tests = [], [], []
    for source in SOURCES:
        sub = d[d.source.eq(source)]
        x, k, names = design(sub, panel, labels)
        y = sub.stop.to_numpy(float)
        sid = sessions.get_indexer(sub.session)
        if source == SOURCES[0]:
            ref, ref_sid = x, sid
        n = np.ones(len(y))
        beta = fit(x, y, n, max_step=2.0)
        estimate = margins(ref, np.ones(len(ref)), beta, k)
        jobs = [
            pool.submit(bootstrap, x, y, sid, ref, ref_sid, beta, k, chunk)
            for chunk in np.array_split(weights, min(repeats, 64))
        ]
        samples = np.concatenate([job.result() for job in jobs])
        if not np.isfinite(samples).all():
            raise ValueError("Nonfinite bootstrap estimates")
        if source == SOURCES[0]:
            observed, obs_samples = estimate, samples
        low, high = np.quantile(samples, [0.025, 0.975], axis=0)
        dl, dh = np.quantile(samples - obs_samples, [0.025, 0.975], axis=0)
        results.append(
            pd.DataFrame(
                dict(
                    source=source,
                    group=labels,
                    decisions=np.bincount(sub.bin),
                    stops=np.bincount(sub.bin, weights=y).astype(int),
                    estimate=estimate,
                    low=low,
                    high=high,
                    difference=estimate - observed,
                    difference_low=dl,
                    difference_high=dh,
                )
            )
        )
        coefs.append(pd.DataFrame(dict(source=source, term=names, coefficient=beta)))
        base = x[:, :k]
        null = fit(base, y, n)
        counts = (np.arange(len(sessions))[:, None] == sid).astype(float)
        score, p = score_test(
            x[:, k:], base, expit(base @ null), counts * y, counts, rng
        )
        tests.append(
            dict(
                source=source,
                decisions=len(y),
                sessions=len(sessions),
                parameters=len(beta),
                score=score,
                session_p=p,
                df=len(labels) - 1,
                seed=seed,
                bootstraps=repeats,
            )
        )
        print(
            panel,
            sub.monkey.iloc[0],
            source,
            len(y),
            np.round(100 * estimate, 2),
            flush=True,
        )
    rates = pd.concat(results).rename(
        columns={"group": "uncertainty" if panel == "d" else "reward"}
    )
    return rates, pd.concat(coefs), pd.DataFrame(tests)


def write_tables(
    panels, stems, *, repeats=10_000, seed=1234, workers=24, folder=TABLES
):
    """Refit paired stopping regressions with a shared slope for each continuous control."""
    folder.mkdir(exist_ok=True, parents=True)
    torch.set_num_threads(1)
    events = collect()
    print("Verified observed and simulated decisions", len(events), flush=True)
    with ProcessPoolExecutor(
        max_workers=workers, mp_context=get_context("fork")
    ) as pool:
        for panel, stem in zip(panels, stems, strict=True):
            tables = []
            for monkey in SUBJECTS:
                fit_tables = analyze(
                    events[events.monkey.eq(monkey)], panel, repeats, seed, pool
                )
                tables.append([df.assign(monkey=monkey) for df in fit_tables])
            for suffix, parts in zip(
                ("", "_coefficients", "_tests"), zip(*tables), strict=True
            ):
                table = pd.concat(parts, ignore_index=True)
                table.to_csv(folder / f"{stem}{suffix}.csv", index=False)
