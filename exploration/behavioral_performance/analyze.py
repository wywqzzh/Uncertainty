"""Task performance and eight-alternative reward regression for Xixi and Yaya."""

from argparse import ArgumentParser
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import log_softmax
from scipy.stats import f, t
from statsmodels.stats.multitest import multipletests

from scripts.descriptive.bayesian_dynamic_decision.common import DATASET_PATHS, select_trials
from scripts.paper.figure1.analyze import CONDITIONS, GROUPS
from scripts.paper.style import CONDITION_NAMES
from uncertainty.task import make_geometry

from plot import plot_performance


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
PATHS = make_geometry(1.).paths
PATH_BIASES = np.eye(len(PATHS))[:, 1:]  # P1 is the reference intercept.


def cluster_index(session_ids):
    codes, groups = pd.factorize(session_ids, sort=True)
    if len(groups) == 1:
        return np.arange(len(codes)), len(codes), "trial (single stored session)"
    return codes, len(groups), "session"


def performance_table(trials, bootstrap_samples, rng):
    rows = []
    for (monkey, condition, dataset), part in trials.groupby(["monkey", "condition", "dataset"], sort=False):
        earned, best = part.chosen_reward.to_numpy(), part.best_reward.to_numpy()
        optimal = earned == best
        counts = np.column_stack([optimal, np.ones(len(part)), earned, best])
        codes, n_clusters, unit = cluster_index(part.session_id)
        totals = np.zeros((n_clusters, counts.shape[1]), dtype=np.int64)
        np.add.at(totals, codes, counts.astype(np.int64))
        weights = rng.multinomial(n_clusters, np.full(n_clusters, 1 / n_clusters), size=bootstrap_samples)
        draws = weights @ totals
        lower, upper = np.quantile(draws[:, [0, 2]] / draws[:, [1, 3]], [.025, .975], axis=0)
        rows.append(dict(
            monkey=monkey, condition=condition, dataset=dataset, trials=len(part),
            sessions=part.session_id.nunique(), interval_unit=unit, optimal_trials=int(optimal.sum()),
            earned_points=int(earned.sum()), maximum_points=int(best.sum()),
            optimal_rate=float(optimal.mean()), optimal_lower=lower[0], optimal_upper=upper[0],
            reward_rate=float(earned.sum() / best.sum()), reward_lower=lower[1], reward_upper=upper[1],
            mean_trial_reward_rate=float((earned / best).mean()),
        ))
    return pd.DataFrame(rows)


def load_choices(dataset):
    split_file = ROOT / "data/paper/figure2/transition" / dataset / "model.joblib"
    split = joblib.load(split_file)["split"]
    frame = joblib.load(DATASET_PATHS[dataset])
    frame = frame.loc[frame.trial_uid.isin(split["train"] + split["validation"])]
    frame = select_trials(frame, dataset, yaya_reveal_radius=2.4)
    train, validation = (frame.loc[frame.trial_uid.isin(split[name])] for name in ("train", "validation"))
    if (frame.trial_uid.duplicated().any() or len(train) != len(split["train"])
            or len(validation) != len(split["validation"]) or len(train) + len(validation) != len(frame)):
        raise ValueError(f"Saved TRAIN/VALIDATION split does not match eligible trial IDs in {dataset}.")
    return train, validation


def path_data(frame):
    chosen = np.stack(frame.chosen_path.to_numpy())
    matches = (chosen[:, None, :] == PATHS).all(axis=-1)
    if not (matches.sum(axis=1) == 1).all():
        raise ValueError("A choice does not match exactly one legal path.")
    rewards = np.stack(frame.node_values.to_numpy()).astype(float)
    return rewards[:, PATHS - 1], matches.argmax(axis=1)


def design(rewards, by_depth):
    reward_features = rewards if by_depth else rewards.sum(axis=-1, keepdims=True)
    intercepts = np.broadcast_to(PATH_BIASES, (*reward_features.shape[:2], PATH_BIASES.shape[1]))
    return np.concatenate([intercepts, reward_features], axis=-1)


def fit_logit(features, choices):
    rows = np.arange(len(choices))
    chosen = features[rows, choices]

    def objective(parameters):
        log_probability = log_softmax(features @ parameters, axis=1)
        expected = np.einsum("na,nap->np", np.exp(log_probability), features)
        return -log_probability[rows, choices].mean(), (expected - chosen).mean(axis=0)

    fit = minimize(objective, np.zeros(features.shape[-1]), jac=True, method="L-BFGS-B",
                   options={"ftol": 1e-15, "gtol": 1e-9, "maxiter": 500})
    if not fit.success or np.abs(fit.jac).max() > 1e-6:
        raise RuntimeError(f"Choice fit failed to converge: {fit.message}, max gradient {abs(fit.jac).max():.3g}")
    return fit.x


def validation_scores(features, choices, parameters):
    logits = features @ parameters
    log_probability = log_softmax(logits, axis=1)
    return (logits.argmax(axis=1) == choices).mean(), -log_probability[np.arange(len(choices)), choices].mean()


def slope_inference(features, choices, parameters, sessions):
    probability = np.exp(log_softmax(features @ parameters, axis=1))
    expected = np.einsum("na,nap->np", probability, features)
    centered = features - expected[:, None, :]
    hessian = np.einsum("na,nap,naq->pq", probability, centered, centered, optimize=True)
    scores = features[np.arange(len(choices)), choices] - expected
    codes, n_clusters, unit = cluster_index(sessions)
    grouped = np.zeros((n_clusters, features.shape[-1]))
    np.add.at(grouped, codes, scores)
    influence = np.linalg.solve(hessian, grouped.T).T
    covariance = n_clusters / (n_clusters - 1) * influence.T @ influence
    slopes = parameters[-3:]
    slope_covariance = covariance[-3:, -3:]
    se = np.sqrt(np.diag(slope_covariance))
    df = n_clusters - 1
    critical = t.ppf(.975, df)
    p_value = 2 * t.sf(np.abs(slopes / se), df)
    # Joint H0: all three slopes are equal, tested as two linear contrasts.
    contrasts = np.array([[1, -1, 0], [0, 1, -1]])
    differences = contrasts @ slopes
    contrast_covariance = contrasts @ slope_covariance @ contrasts.T
    wald_f = differences @ np.linalg.solve(contrast_covariance, differences) / len(contrasts)
    return slopes, se, critical, p_value, float(f.sf(wald_f, len(contrasts), df)), df, unit


def analyze_choice(monkey, condition, dataset):
    train, validation = load_choices(dataset)
    train_rewards, train_choices = path_data(train)
    val_rewards, val_choices = path_data(validation)
    results = dict(monkey=monkey, condition=condition, dataset=dataset,
                   train_trials=len(train), validation_trials=len(validation), train_sessions=train.session_id.nunique())
    for by_depth, name in ((False, "shared"), (True, "depth")):
        features = design(train_rewards, by_depth)
        parameters = fit_logit(features, train_choices)
        top1, nll = validation_scores(design(val_rewards, by_depth), val_choices, parameters)
        results.update({f"{name}_top1": top1, f"{name}_nll": nll})
        if not by_depth:
            results["shared_reward_coefficient"] = parameters[-1]
    slopes, se, critical, p, p_equal, df, unit = slope_inference(features, train_choices, parameters, train.session_id)
    results.update(top1_gain=results["depth_top1"] - results["shared_top1"],
                   nll_gain=results["shared_nll"] - results["depth_nll"],
                   p_equal_weights=p_equal, inference_df=df, interval_unit=unit)
    weights = [dict(monkey=monkey, condition=condition, dataset=dataset, depth=j + 1,
                    coefficient=slopes[j], se=se[j], lower=slopes[j] - critical * se[j],
                    upper=slopes[j] + critical * se[j], p_value=p[j], inference_df=df, interval_unit=unit)
               for j in range(3)]
    return results, weights


def write_tables(directory, *, keys=(), **tables):
    directory.mkdir(parents=True, exist_ok=True)
    for name, table in tables.items():
        columns = list(keys) + [column for column in table if column not in keys]
        table[columns].to_csv(directory / f"{name}.csv", index=False)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=HERE)
    parser.add_argument("--bootstrap-samples", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=1234)
    args = parser.parse_args()
    if args.bootstrap_samples < 1:
        parser.error("--bootstrap-samples must be positive")
    figure_dir = args.output_dir / "figures"
    trials = pd.read_csv(ROOT / "data/paper/figure1/trials.csv", dtype={"session_id": str})
    performance = performance_table(trials, args.bootstrap_samples, np.random.default_rng(args.seed))
    models, weights = [], []
    for monkey, (_, prefix, reference) in GROUPS.items():
        for condition in CONDITIONS:
            dataset = reference if condition == "reference" else f"{prefix}-{condition}_dedup"
            result, slopes = analyze_choice(monkey, condition, dataset)
            models.append(result)
            weights.extend(slopes)
            print(f"{monkey:<4} {CONDITION_NAMES[condition]:>7}  train {result['train_trials']:>5}  "
                  f"validation {result['validation_trials']:>4}  depth Top-1 {result['depth_top1']:.2%}", flush=True)
    models, weights = pd.DataFrame(models), pd.DataFrame(weights)
    models["p_equal_weights_holm"] = multipletests(models.p_equal_weights, method="holm")[1]
    weights["p_holm"] = multipletests(weights.p_value, method="holm")[1]
    write_tables(args.output_dir / "tables", performance=performance,
                 choice_regression=models, reward_weights=weights)
    plot_performance(performance, weights, figure_dir)


if __name__ == "__main__":
    main()
