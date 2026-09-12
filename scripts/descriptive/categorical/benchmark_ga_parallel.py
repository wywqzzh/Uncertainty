#!/usr/bin/env python
"""Benchmark population-parallel GA on real data without saving fits or changing the optimizer."""

from __future__ import annotations

import argparse
from contextlib import ExitStack
from multiprocessing import get_context
import os
from pathlib import Path
import resource
import sys
from time import perf_counter
from unittest.mock import patch

for variable in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ[variable] = "1"

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[3]
for path in (ROOT, ROOT / "src"):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from scripts.descriptive.categorical.fit_multiseed import load_data
from uncertainty.categorical.fitting import (
    _run_ga, exploration_objective, parse_fit_config, parse_model_config,
)
from uncertainty.categorical.generative import _prepare_score
from uncertainty.task import make_geometry


_objective = None
_lower = _width = None


def initialize(configuration, data_path, ready=None):
    """Load and warm a private scorer once in each worker."""
    global _objective, _lower, _width
    geometry = make_geometry(configuration["task"]["scale"])
    model = parse_model_config(configuration["model"])
    fit = parse_fit_config(configuration["fit"], model)
    data = load_data(data_path, geometry, model)
    scorer = _prepare_score(data, geometry, model, include_accuracy=fit.accuracy_lambda > 0,
                            accuracy_tau=fit.accuracy_tau)
    _lower = np.array([p.lower for p in fit.free_parameters])
    _width = np.array([p.upper - p.lower for p in fit.free_parameters])
    _objective = lambda values: exploration_objective(values, data, geometry, model, fit, scorer=scorer)
    evaluate_unit(np.full(len(_lower), 0.5))
    metadata = (data.trial_count, int(data.lengths.sum()), resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024)
    if ready is not None:
        ready.put(metadata)
    return metadata


def evaluate_unit(values):
    try:
        loss = float(_objective(_lower + _width * values))
        return loss if np.isfinite(loss) else np.inf
    except (FloatingPointError, OverflowError):
        return np.inf


class PopulationRunner:
    """Send only parameter vectors; never pickle the scorer or trial data per individual."""
    def __init__(self, pool, workers):
        self.pool, self.workers = pool, workers

    def __call__(self, elementwise_function, points):
        chunk = max(1, len(points) // (4 * self.workers))
        losses = self.pool.map(evaluate_unit, points, chunksize=chunk)
        return [{"F": value} for value in losses]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--config", type=Path,
                        default=ROOT / "scripts/descriptive/categorical_entropy_static_normalized_ga.yaml")
    parser.add_argument("--workers", type=int, nargs="+", default=[1, 8, 32, 64])
    parser.add_argument("--population-size", type=int, default=256)
    parser.add_argument("--generations", type=int, default=3)
    parser.add_argument("--repeats", type=int, default=3)
    args = parser.parse_args(argv)
    if args.workers[0] != 1 or min(args.workers) < 1 or args.repeats < 1:
        parser.error("workers must start with serial baseline 1; workers and repeats must be positive")
    configuration = yaml.safe_load(args.config.read_text())
    model = parse_model_config(configuration["model"])
    fit = parse_fit_config(configuration["fit"], model)
    if fit.optimizer != "ga":
        parser.error("configuration must select optimizer: ga")
    options = {**fit.optimizer_options, "ga_population_size": args.population_size,
               "ga_max_generations": args.generations}
    configuration["fit"]["optimizer_options"] = options
    fit = parse_fit_config(configuration["fit"], model)
    bounds = [(p.lower, p.upper) for p in fit.free_parameters]

    from pymoo.operators.sampling.rnd import FloatRandomSampling
    from pymoo.core.problem import Problem
    from pymoo.optimize import minimize

    started = perf_counter()
    trials, predictions, rss = initialize(configuration, args.data)
    print(f"data={args.data} trials={trials} predictions={predictions} parameters={len(bounds)} "
          f"main_load_warm_s={perf_counter()-started:.3f} main_peak_RSS_MiB={rss:.1f}", flush=True)
    points = FloatRandomSampling().do(Problem(n_var=len(bounds), xl=0., xu=1.),
                                     args.population_size, seed=fit.seed).get("X")
    reference = serial_time = serial_ga = serial_curve = serial_result = None
    context = get_context("spawn")
    for workers in args.workers:
        memory = dict(line.split()[:2] for line in Path("/proc/meminfo").read_text().splitlines())
        if workers > 1 and 1.25 * rss * 1024**2 * workers + 20 * 1024**3 >= int(memory["MemAvailable:"]) * 1024:
            raise RuntimeError(f"Insufficient available memory for {workers} workers")
        with ExitStack() as stack:
            started = perf_counter()
            if workers == 1:
                runner = None
                pool_rss = rss
            else:
                ready = context.Queue()
                stack.callback(ready.close)
                pool = stack.enter_context(context.Pool(workers, initializer=initialize,
                                                        initargs=(configuration, args.data, ready)))
                metadata = [ready.get(timeout=180) for _ in range(workers)]
                pool_rss = sum(item[2] for item in metadata)
                runner = PopulationRunner(pool, workers)
            startup = perf_counter() - started
            durations = []
            max_error = 0.0
            for repeat in range(args.repeats):
                started = perf_counter()
                losses = np.array([evaluate_unit(x) for x in points] if runner is None else
                                  [row["F"] for row in runner(None, points)])
                durations.append(perf_counter() - started)
                if reference is None:
                    reference = losses.copy()
                np.testing.assert_allclose(losses, reference, rtol=0, atol=1e-8)
                max_error = max(max_error, float(np.max(np.abs(losses - reference))))
                print(f"workers={workers} population_repeat={repeat+1} seconds={durations[-1]:.4f} "
                      f"max_loss_error={np.max(np.abs(losses-reference)):.3g}", flush=True)
            elapsed = float(np.median(durations))
            serial_time = elapsed if workers == 1 else serial_time
            curve = []

            def parallel_minimize(problem, algorithm, **kwargs):
                if runner is not None:
                    problem.elementwise_runner = runner
                kwargs["callback"] = lambda algorithm: curve.append(float(algorithm.opt.get("F").min()))
                return minimize(problem, algorithm, **kwargs)

            started = perf_counter()
            # The production GA is unchanged; only its library evaluation runner is replaced for this test.
            with patch("pymoo.optimize.minimize", side_effect=parallel_minimize):
                result = _run_ga(_objective, bounds, fit)
            ga_time = perf_counter() - started
            if workers == 1:
                serial_ga, serial_curve, serial_result = ga_time, np.array(curve), result
            np.testing.assert_allclose(curve, serial_curve, rtol=0, atol=1e-8)
            np.testing.assert_array_equal(result[0], serial_result[0])
            assert result[2:] == serial_result[2:]
            print(f"RESULT workers={workers} startup_s={startup:.3f} population_median_s={elapsed:.4f} "
                  f"population_speedup={serial_time/elapsed:.2f} GA_s={ga_time:.4f} GA_speedup={serial_ga/ga_time:.2f} "
                  f"evaluations={result[2]} generations={result[3]} best_objective={result[1]:.12f} "
                  f"worker_peak_RSS_sum_MiB={pool_rss:.1f} loss_error={max_error:.3g} "
                  f"best_parameters_identical=True", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
