"""Figure 5e,f. Exclusive search categories and their conditional random-gaze baselines."""

import joblib
import numpy as np
import pandas as pd
import torch
from scipy.stats import t as student

from uncertainty.data.datasets import DATASET_PATHS

from .search import LABELS, PATH_LABELS, classify
from .search import collect as first_events
from .search import next_recorded, random_gaze, top_two, with_choice
from .step1_extract_stop_events import DATA as TABLES

SUMMARY = "ef_search_categories.csv"
EVENTS = "ef_search_events.csv"


def collect():
    """Align the first qualifying prefix with unmerged gaze records and classify the next look."""
    events = first_events()
    rows = []
    for dataset, group in events.groupby("dataset"):
        path = DATASET_PATHS[dataset].with_name(dataset.removesuffix("_dedup") + ".joblib")
        trials = joblib.load(path).set_index("trial_uid").loc[group.trial]
        np.testing.assert_array_equal(trials.session_id.astype(str), group.session.astype(str))
        for e, tr in zip(group.itertuples(), trials.itertuples(), strict=True):
            seq = tr.fixation_seq
            t, nxt = next_recorded(seq, e.step, e.current, e.following)
            if np.isnan(nxt):
                continue
            alternatives = top_two(e.choice_probs, e.target)
            first, further, revised = classify(e.target, alternatives, seq, t)
            target = f"P{e.target + 1}"
            choice = PATH_LABELS[tuple(tr.chosen_path)]
            category = with_choice(further, revised, target, choice)
            # The random first draw can land on Shared even if the recorded one did not.
            stop_after_next = t + 1 == len(seq)
            chance_c, chance_a = random_gaze(
                e.target,
                alternatives,
                stop_after_next=stop_after_next,
                chose_target=choice == target,
            )
            rows.append(
                dict(
                    monkey=e.monkey,
                    condition=e.condition,
                    dataset=dataset,
                    session=e.session,
                    trial=e.trial,
                    step=e.step,
                    recorded_step=t,
                    target=target,
                    value=e.value,
                    entropy=e.entropy,
                    competitor="|".join(f"P{p+1}" for p in alternatives),
                    p_choice_target=e.choice_probs[e.target],
                    p_choice_top1=e.choice_probs[alternatives[0]],
                    p_choice_top2=e.choice_probs[alternatives[1]],
                    current=e.current,
                    next_node=int(nxt),
                    original=first,
                    followup=further,
                    further_node=seq[t + 1] if first == "Shared" and t + 1 < len(seq) else None,
                    stop_choice=choice if further == "Stop" else None,
                    category=category,
                    stop_after_next=stop_after_next,
                    chose_target=choice == target,
                    chance_confirmation=chance_c,
                    chance_alternative=chance_a,
                )
            )
    return pd.DataFrame(rows)


def session_interval(values, sessions):
    """Mean and 95% cluster-robust interval with session-level t reference."""
    ix, levels = pd.factorize(sessions)
    g = len(levels)
    estimate = values.mean()
    scores = np.bincount(ix, weights=(values - estimate) / len(values))
    se = np.linalg.norm(scores) * np.sqrt(g / (g - 1))
    width = student.ppf(0.975, g - 1) * se
    return estimate, estimate - width, estimate + width


def summarize(data):
    """Use the same resolved category counts in both panels."""
    rows = []
    for name, d in data.groupby("monkey"):
        base = dict(monkey=name, trials=len(d), sessions=d.session.nunique())
        for category in LABELS:
            y = d.category.eq(category).astype(float)
            counts = dict(**base, category=category, hits=int(y.sum()), rate=y.mean())
            rows.append(dict(**counts, panel="e"))
            if category not in ("Confirmation", "Alternative"):
                continue
            baseline = d[f"chance_{category.lower()}"]
            row = dict(**counts, panel="f", chance=baseline.mean())
            for key, values in (("rate", y), ("difference", y - baseline)):
                row[key], row[key + "_low"], row[key + "_high"] = session_interval(
                    values, d.session
                )
            rows.append(row)
    table = pd.DataFrame(rows).sort_values(["monkey", "panel"], ignore_index=True)
    np.testing.assert_allclose(table[table.panel == "e"].groupby("monkey").rate.sum(), 1)
    return table


def main():
    torch.set_num_threads(1)
    data = collect()
    table = summarize(data)
    TABLES.mkdir(parents=True, exist_ok=True)
    data.to_csv(TABLES / EVENTS, index=False)
    table.to_csv(TABLES / SUMMARY, index=False)
    print(table.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
