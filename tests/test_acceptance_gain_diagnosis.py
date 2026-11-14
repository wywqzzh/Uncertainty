"""Numerical checks for the diagnostic convex likelihood probes."""

import unittest

import numpy as np
import pandas as pd

from scripts.descriptive.bayesian_dynamic_decision.acceptance_gain.diagnose import (
    evaluate, fit_readout, score_readout,
)


class FrozenReadoutTests(unittest.TestCase):
    def frame(self, terminal, m):
        return pd.DataFrame(dict(dataset='a', subset='train', terminal=terminal,
            m=m, gain=np.linspace(.01, .02, len(m)), best_gain=.03, time=0., node_entropy=.5,
            weight=1./len(m)))

    def test_convex_fit_recovers_known_logistic_solution(self):
        frame = self.frame([0, 0, 0, 1, 0, 1, 1, 1], [-1.]*4+[1.]*4)
        fit = fit_readout(frame, ['m'])
        self.assertAlmostEqual(fit['intercept'], 0., places=7)
        self.assertAlmostEqual(fit['coefficients'][0], np.log(3.), places=7)
        self.assertLess(fit['projected_gradient_max'], 1e-8)

    def test_sign_bound_is_respected_and_unconstrained_fit_can_reverse_it(self):
        frame = self.frame([0, 1, 1, 1, 0, 0, 0, 1], [-1.]*4+[1.]*4)
        constrained = fit_readout(frame, ['m'])
        free = fit_readout(frame, ['m'], constrained=False)
        self.assertAlmostEqual(constrained['coefficients'][0], 0., places=8)
        self.assertAlmostEqual(free['coefficients'][0], -np.log(3.), places=7)
        self.assertLess(constrained['projected_gradient_max'], 1e-8)

    def test_constant_optimum_matches_equal_condition_stopping_likelihood(self):
        rows = []
        for dataset, lengths in (('a', [1, 2]), ('b', [2, 2, 2])):
            for trial, length in enumerate(lengths):
                rows.extend(dict(dataset=dataset, terminal=t == length, time=t, m=.1, gain=.01,
                    node_entropy=.5, best_gain=.03, weight=1./(2*len(lengths))) for t in range(length+1))
        frame = pd.DataFrame(rows)
        fit = fit_readout(frame, [])
        hazard = 1./(1.+(.5*1.5+.5*2.))
        self.assertAlmostEqual(fit['intercept'], np.log(hazard/(1.-hazard)), places=8)
        score = score_readout(frame, fit)
        metric = evaluate(frame, score)
        expected = -np.log(hazard)-1.75*np.log(1.-hazard)
        self.assertAlmostEqual(metric['stopping_nll'], expected, places=12)
        self.assertAlmostEqual(metric['continue_nll']+metric['terminal_nll'], expected, places=12)


if __name__ == '__main__':
    unittest.main()
