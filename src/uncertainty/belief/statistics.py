"""Shared dimensionless features for normalized choice and confirmation STOP."""

import math

import torch


def entropy(p):
    return -(p * p.clamp_min(torch.finfo(p.dtype).tiny).log()).sum(-1) / math.log(p.size(-1))


def node_value(mean):
    return (mean - 3.5) / 2.5


def path_value(mean):
    return (mean - 10.5) / 7.5
