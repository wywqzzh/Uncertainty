"""Independent SciPy probability check and differentiable integration resolution audit."""

import os
for key in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[key] = '1'
import argparse
from pathlib import Path
import sys
import time
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'src'))
import numpy as np
import torch
from scipy.stats import multivariate_normal
from gaussian_decision.belief import Belief
from gaussian_decision.paths import GaussianPaths
from gaussian_decision.posterior import WinnerProbability
from gaussian_decision.data import atomic_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=ROOT/'results/audit/posterior.json')
    args = parser.parse_args()
    torch.set_num_threads(1)
    rng = np.random.default_rng(2026)
    mean = rng.uniform(-.9, .9, (24, 14))
    variance = np.exp(rng.uniform(np.log(1e-3), np.log(.6), (24, 14)))
    mean[:4] = 0.
    variance[:2] = .3
    paths = GaussianPaths()
    state = Belief(torch.tensor(mean), torch.tensor(variance))
    m, p = paths.moments(state)
    cov = paths.covariance(state.variance)
    reference = np.zeros((len(mean), 8))
    diff = WinnerProbability(64).differences.numpy()
    cache = ROOT/'results/audit/scipy_reference.npz'
    if cache.exists():
        saved = np.load(cache)
        np.testing.assert_array_equal(saved['mean'], mean)
        np.testing.assert_array_equal(saved['variance'], variance)
        reference = saved['reference']
    else:
        for i in range(len(mean)):
            for j in range(8):
                d = diff[j]
                np.random.seed(10000+8*i+j)
                reference[i,j] = multivariate_normal.cdf(d@m[i].numpy(), mean=np.zeros(7),
                    cov=d@cov[i].numpy()@d.T, maxpts=2_000_000, abseps=1e-7, releps=1e-7)
        cache.parent.mkdir(parents=True, exist_ok=True)
        np.savez(cache, mean=mean, variance=variance, reference=reference)
    results = []
    for count in (64, 256, 1024):
        model = WinnerProbability(count)
        t = time.perf_counter()
        q, mass = model(m, cov)
        q = q.exp().detach().numpy()
        row = dict(points=count, seconds=time.perf_counter()-t,
            max_absolute_error=float(np.abs(q-reference).max()),
            mean_absolute_error=float(np.abs(q-reference).mean()),
            raw_mass_error_max=float(mass.expm1().abs().max()),
            max_log_error_q_gt_001=float(np.abs(np.log(q[reference>.001])-np.log(reference[reference>.001])).max()))
        print(row, flush=True)
        results.append(row)
    # Test the differentiated integral, without finite-difference discontinuities from argmax.
    small_m = m[4:5].clone().requires_grad_()
    small_variance = state.variance[4:5].clone().requires_grad_()
    w = WinnerProbability(64)
    gradient_ok = torch.autograd.gradcheck(lambda a,b: w(a, paths.covariance(b))[0], (small_m, small_variance),
                                         eps=1e-6, atol=2e-4, rtol=2e-3)
    accepted = [r for r in results if r['max_absolute_error'] < .002 and r['raw_mass_error_max'] < .005]
    atomic_json(args.output, dict(reference='SciPy multivariate_normal.cdf independent integration',
        reference_mass_error_max=float(np.abs(reference.sum(-1)-1.).max()),
        gradient_ok=gradient_ok, resolutions=results,
        selected_points=accepted[0]['points'] if accepted else None,
        probability_tolerance=.002, raw_mass_tolerance=.005))
    if not accepted or not gradient_ok:
        raise SystemExit('Numerical audit failed; do not train posterior variant.')


if __name__ == '__main__':
    main()
