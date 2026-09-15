"""Exact information from observing one target node; independent of the model.

Node beliefs factorize. Ties split probability equally among all best paths.
All internal tensors use float64 and retain ordinary PyTorch autograd graphs.
"""

import math

import torch
from torch import nn
from torch.nn import functional as F


def _add_value(probability, mass):
    """Convolve six node values with a (score, channel) mass table."""
    windows = F.pad(mass, (0, 0, 5, 5)).unfold(-2, 6, 1)
    return (windows * probability.flip((-1,))[..., None, None, :]).sum(-1)


def _shift_weights(weights, length):
    """Index the outside weights at score + value, for each of six values."""
    return weights.unfold(-2, length, 1).transpose(-1, -2)


class PathInformation(nn.Module):
    def __init__(self, paths, value_levels, mode="voi", chunk_size=128):
        super().__init__()
        if mode not in ("voi", "ig", "both"):
            raise ValueError("Path information mode must be voi, ig or both.")
        if chunk_size < 1:
            raise ValueError("chunk_size must be positive.")
        levels = torch.tensor(value_levels, dtype=torch.float64)
        if not torch.equal(levels, torch.arange(1., 7., dtype=torch.float64)):
            raise ValueError("The exact tree algorithm uses reward categories 1..6.")
        paths = torch.tensor(paths, dtype=torch.long) - 1
        self.mode = mode
        self.chunk_size = chunk_size
        self.output_size = 28 if mode == "both" else 14
        scales = []
        if mode in ("voi", "both"):
            scales.extend([15.] * 14)
        if mode in ("ig", "both"):
            scales.extend([math.log(8.)] * 14)
        self.register_buffer("feature_scale", torch.tensor(scales, dtype=torch.float64))
        mask = F.one_hot(paths, num_classes=14).sum(1).bool()
        self.register_buffer("paths", paths)
        self.register_buffer("path_mask", mask)
        self.register_buffer("value_levels", levels)
        ties = torch.arange(1., 5., dtype=torch.float64)
        self.register_buffer("inverse_ties", ties.reciprocal())
        self.register_buffer("inverse_sum", (ties[:, None] + ties[None, :]).reciprocal())
        self.register_buffer("lower", torch.ones(18, 18, dtype=torch.float64).tril(-1))
        order = []
        for branch in range(4):
            sibling = branch ^ 1
            other = 4 * (1 - branch // 2)
            order.append([2*branch, 2*branch+1, 2*sibling, 2*sibling+1,
                          other, other+1, other+2, other+3])
        self.register_buffer("branch_order", torch.tensor(order).argsort(-1))
        node_order = torch.cat((paths[::4, 0], paths[::2, 1],
                                paths[::2, 2], paths[1::2, 2]))
        self.register_buffer("node_order", node_order.argsort())

    def _below(self, values, dim):
        # Small fixed triangular products keep CUDA deterministic, unlike cumsum
        # on float tensors in the supported PyTorch 2.1 environment.
        size = values.shape[dim]
        result = values.movedim(dim, -1) @ self.lower[:size, :size].T
        return result.movedim(-1, dim)

    def _above(self, values, dim):
        return self._below(values.flip((dim,)), dim).flip((dim,))

    def forward(self, beliefs, kernel):
        """Return raw VOI (reward units), IG (nats), or their concatenation."""
        if not beliefs.shape[0]:
            return beliefs.new_empty((0, self.output_size))
        chunks = []
        for batch in beliefs.split(self.chunk_size):
            probability = batch @ kernel.T
            features = []
            if self.mode in ("voi", "both"):
                features.append(self.value_information(batch, kernel, probability))
            if self.mode in ("ig", "both"):
                features.append(self.path_information(batch, kernel, probability))
            chunks.append(torch.cat(features, dim=-1))
        return torch.cat(chunks, dim=0)

    def value_information(self, beliefs, kernel, probability):
        means = beliefs @ self.value_levels
        scores = means @ self.path_mask.to(beliefs.dtype).T
        inside = (scores[:, :, None] - means[:, None]).masked_fill(~self.path_mask, -torch.inf).amax(1)
        outside = scores[:, :, None].expand(-1, -1, 14).masked_fill(self.path_mask, -torch.inf).amax(1)
        moment = (beliefs * self.value_levels) @ kernel.T
        after = torch.maximum(probability * inside[..., None] + moment,
                              probability * outside[..., None]).sum(-1)
        return after - scores.amax(-1, keepdim=True)

    def path_information(self, beliefs, kernel, probability):
        joint = self.node_path_joint(beliefs)
        paths = joint[:, 0].sum(-2)
        observed = torch.einsum("ov,bavp->baop", kernel, joint)
        tiny = torch.finfo(beliefs.dtype).tiny
        log_ratio = (observed.clamp_min(tiny).log()
                     - probability.clamp_min(tiny).log()[..., None]
                     - paths.clamp_min(tiny).log()[:, None, None])
        return (observed * log_ratio).sum((-2, -1))

    def node_path_joint(self, beliefs):
        """P(node value, best path), [B,14,6,8], using inside/outside messages.

        Score axes use compact supports: leaves 1..6, branches 2..12,
        paths 3..18. The tie axes contain counts 1..2 or 1..4.
        """
        roots = beliefs[:, self.paths[::4, 0]]
        parents = beliefs[:, self.paths[::2, 1]]
        left = beliefs[:, self.paths[::2, 2]]
        right = beliefs[:, self.paths[1::2, 2]]
        left_below, right_below = self._below(left, -1), self._below(right, -1)
        leaf = torch.stack((left * right_below, right * left_below, left * right), -1)
        branch = _add_value(parents, leaf)
        x, y = branch[:, ::2], branch[:, 1::2]
        xl, xr, xt = x.unbind(-1)
        yl, yr, yt = y.unbind(-1)
        xu, yu = xl + xr, yl + yr
        xb, yb = self._below(x.sum(-1), -1), self._below(y.sum(-1), -1)
        mass = torch.stack((xu*yb + yu*xb, xt*yb + yt*xb + xu*yu,
                            xt*yu + yt*xu, xt*yt), -1)
        members = torch.stack((
            torch.stack((xl*yb, xr*yb, yl*xb, yr*xb), -1),
            torch.stack((xt*yb + xl*yu, xt*yb + xr*yu,
                         yt*xb + yl*xu, yt*xb + yr*xu), -1),
            torch.stack((xt*yu + xl*yt, xt*yu + xr*yt,
                         yt*xu + yl*xt, yt*xu + yr*xt), -1),
            (xt*yt)[..., None].expand(-1, -1, -1, 4),
        ), -2)
        root_mass = _add_value(roots, mass)
        root_members = _add_value(roots, members.flatten(-2)).unflatten(-1, (4, 4))
        other_mass = root_mass.flip((1,))
        other_members = root_members.flip((1,))
        win = (self._below(other_mass.sum(-1), -1)[..., None] * self.inverse_ties
               + other_mass @ self.inverse_sum.T)
        other = (self._above((other_members * self.inverse_ties[:, None]).sum(-2), -2)[..., None, :]
                 + torch.einsum("bsrlp,kl->bsrkp", other_members, self.inverse_sum))
        shifted_win = _shift_weights(win, 11)
        shifted_other = _shift_weights(other.flatten(-2), 11).unflatten(-1, (4, 4))
        own_joint = torch.einsum("bsrkp,bsvrk->bsvp", members, shifted_win)
        other_joint = torch.einsum("bsrk,bsvrkp->bsvp", mass, shifted_other)
        root_joint = roots[..., None] * torch.cat((own_joint, other_joint), -1)
        root_joint = torch.stack((root_joint[:, 0], root_joint[:, 1].roll(4, -1)), 1)
        sub_win = (roots[..., None, None] * shifted_win).sum(2).repeat_interleave(2, 1)
        sub_other = (roots[..., None, None, None] * shifted_other).sum(2).repeat_interleave(2, 1)

        sibling = branch.reshape(-1, 2, 2, 11, 3).flip((2,)).reshape(-1, 4, 11, 3)
        sl, sr, st = sibling.unbind(-1)
        su = sl + sr
        sb = self._below(sibling.sum(-1), -1)
        branch_win = (sb[..., None]*sub_win[..., :2] + su[..., None]*sub_win[..., 1:3]
                      + st[..., None]*sub_win[..., 2:4])
        sibling_above = self._above(torch.stack((sl*sub_win[..., 0] + st*sub_win[..., 1],
                                           sr*sub_win[..., 0] + st*sub_win[..., 1]), -1), -2)
        sibling_other = torch.stack((sl[..., None]*sub_win[..., 1:3] + st[..., None]*sub_win[..., 2:4],
                                     sr[..., None]*sub_win[..., 1:3] + st[..., None]*sub_win[..., 2:4]), -1)
        sibling_other = sibling_other + sibling_above[..., None, :]
        far_above = self._above(su[..., None]*sub_other[..., 0, :] + st[..., None]*sub_other[..., 1, :], -2)
        far_other = (sb[..., None, None]*sub_other[..., :2, :]
                     + su[..., None, None]*sub_other[..., 1:3, :]
                     + st[..., None, None]*sub_other[..., 2:4, :] + far_above[..., None, :])
        branch_other = torch.cat((sibling_other, far_other), -1)
        shifted_win = _shift_weights(branch_win, 6)
        shifted_other = _shift_weights(branch_other.flatten(-2), 6).unflatten(-1, (2, 6))
        leaf_mass = torch.stack((leaf[..., 0] + leaf[..., 1], leaf[..., 2]), -1)
        leaf_members = torch.stack((leaf[..., :2], leaf[..., 2, None].expand(-1, -1, -1, 2)), -2)
        own_joint = torch.einsum("bgrkp,bgvrk->bgvp", leaf_members, shifted_win)
        other_joint = torch.einsum("bgrk,bgvrkp->bgvp", leaf_mass, shifted_other)
        parent_joint = parents[..., None] * torch.cat((own_joint, other_joint), -1)
        leaf_win = (parents[..., None, None]*shifted_win).sum(2)
        leaf_other = (parents[..., None, None, None]*shifted_other).sum(2)
        unique, tied = leaf_win.unbind(-1)
        left_own = torch.stack((left*(right_below*unique + right*tied),
                                left*(self._above(right*unique, -1) + right*tied)), -1)
        right_own = torch.stack((right*(self._above(left*unique, -1) + left*tied),
                                 right*(left_below*unique + left*tied)), -1)
        unique, tied = leaf_other.unbind(-2)
        left_other = left[..., None]*(right_below[..., None]*unique + right[..., None]*tied
                                      + self._above(right[..., None]*unique, -2))
        right_other = right[..., None]*(left_below[..., None]*unique + left[..., None]*tied
                                        + self._above(left[..., None]*unique, -2))
        left_joint = torch.cat((left_own, left_other), -1)
        right_joint = torch.cat((right_own, right_other), -1)
        order = self.branch_order[None, :, None, :].expand(beliefs.shape[0], -1, 6, -1)
        parts = [root_joint]
        for joint in (parent_joint, left_joint, right_joint):
            parts.append(joint.gather(-1, order))
        return torch.cat(parts, 1)[:, self.node_order]
