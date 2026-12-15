"""Decay toward the same prior before the next observation."""


def forget(belief, prior, retention):
    return retention * belief + (1.0 - retention) * prior
