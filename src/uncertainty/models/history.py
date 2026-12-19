"""混合模型的树搜索策略，以及只用真实注视历史预测选择或停止的两个独立对照。"""

import numpy as np
import torch
from scipy.special import log_expit, log_softmax
from torch import nn
from torch.nn import functional as F

from uncertainty.task.geometry import legal_targets, parent_nodes


class TreeHistoryPolicy(nn.Module):
    """根据当前位置和访问历史预测下一眼，不读取节点价值或信念。

    首眼有 14 个候选目标，之后排除当前位置，剩余 13 个。每行固定一个参照分数，
    共学习 13 + 14×12 个位置参数和 4 个共享历史系数，合计 185 个参数。
    """

    def __init__(self, geometry):
        super().__init__()
        nodes = np.arange(1, geometry.node_count + 1)
        targets = legal_targets(geometry.node_count)
        self.first = nn.Parameter(torch.zeros(len(nodes) - 1, dtype=torch.double))
        self.baseline = nn.Parameter(
            torch.zeros(len(nodes), targets.shape[1] - 1, dtype=torch.double)
        )
        self.history = nn.Parameter(torch.zeros(4, dtype=torch.double))
        self.register_buffer("nodes", torch.tensor(nodes), persistent=False)
        self.register_buffer("targets", torch.tensor(targets - 1), persistent=False)
        self.register_buffer("parents", torch.tensor(parent_nodes(geometry)[1:]), persistent=False)
        self.register_buffer("side", torch.tensor(geometry.side), persistent=False)

    def visits(self, previous):
        """用前缀最大值记录各节点最近一次被看到的步数。首眼记作 1，未访问记作 0。"""
        time = torch.arange(previous.size(1), device=previous.device)
        seen = previous[..., None] == self.nodes
        return (seen * time[None, :, None]).cummax(dim=1).values

    def forward(self, current, last, t):
        """返回形状为 (状态数, 1, 14) 的对数概率，中间保留信念链维度。"""
        # 每行最后一个合法目标的基础分数固定为 0，消除整行加常数的自由度。自转移设为负无穷。
        rows = F.pad(self.baseline, (0, 1))
        transitions = rows.new_full((len(self.nodes), len(self.nodes)), -torch.inf)
        transitions = transitions.scatter(1, self.targets, rows)
        base = torch.cat((F.pad(self.first, (0, 1))[None], transitions))[current]

        new = last == 0
        # 前沿节点要求自己未访问且父节点已访问。中心不计作已访问的父节点。
        frontier = new & (F.pad(last, (1, 0))[:, self.parents] > 0)
        # 回访特征按距上次注视的步数取倒数。换侧特征只对对侧目标生效，
        # 强度取决于当前半棵树的 7 个节点中已有多少比例被看过。
        recency = (~new) / (t[:, None] - last).clamp_min(1).double()
        same = self.side[current, None] == self.side[1:]
        coverage = (same & ~new).sum(1, keepdim=True).double() / (len(self.nodes) / 2)
        features = torch.stack((new, frontier, recency, (~same) * coverage), dim=-1)
        # 在中心时还没有访问历史，首眼只由中心行的基础分数决定。
        logits = base + (features @ self.history) * (current != 0)[:, None]
        return logits.log_softmax(-1)[:, None, :]


class HistoryChoice:
    """基于折扣访问次数的路径选择对照，每层各有一个保持率和一个权重。

    一个节点每次被看到时贡献 λ_层^间隔，间隔为此后所有层的注视次数。
    末次注视贡献 1，未看过的节点贡献 0。预先保存有效注视的索引供反复拟合。
    """

    def __init__(self, fixations, lengths, geometry):
        self.paths = geometry.paths
        self.shape = (len(lengths), geometry.node_count + 1)
        depth = np.zeros(self.shape[1], dtype=int)
        depth[self.paths] = np.arange(3)
        trial, time = np.nonzero(np.arange(fixations.shape[1]) < lengths[:, None])
        nodes = fixations[trial, time]
        # 把试次和节点合为唯一索引，同一试次的多次回访可用一次 bincount 累加。
        self.index = trial * self.shape[1] + nodes
        self.depth = depth[nodes]
        self.lag = lengths[trial] - time - 1
        self.ages = np.arange(fixations.shape[1])

    def _features(self, powers):
        """把各次注视的折扣贡献按节点汇总，再取每条路径的三层特征。"""
        visits = np.bincount(
            self.index, weights=powers[self.depth, self.lag], minlength=np.prod(self.shape)
        )
        return visits.reshape(self.shape)[:, self.paths]

    def log_probabilities(self, retention, weights):
        """按层加权折扣访问次数，用八条路径的相对分数计算选择对数概率。"""
        powers = np.asarray(retention)[:, None] ** self.ages
        return log_softmax(self._features(powers) @ weights, axis=1)

    def loss_gradient(self, theta, labels):
        """返回平均选择负对数似然及解析梯度，前三项对应保持率，后三项对应权重。"""
        retention, weights = theta[:3], theta[3:]
        powers = retention[:, None] ** self.ages
        derivative = np.zeros_like(powers)
        # 间隔为 0 时贡献恒为 1，导数为 0。其余用 m·λ^(m−1)，避免直接除以 λ。
        derivative[:, 1:] = powers[:, :-1] * self.ages[1:]
        features = self._features(powers)
        lp = log_softmax(features @ weights, axis=1)
        target = (np.arange(len(labels)), labels)
        residual = np.exp(lp)
        residual[target] -= 1
        residual /= len(labels)
        grad_r = weights * np.einsum("np,npd->d", residual, self._features(derivative))
        grad_w = np.einsum("np,npd->d", residual, features)
        return -lp[target].mean(), np.r_[grad_r, grad_w]


TERMS = ("bias", "t", "K", "L", "M", "LR")


def stop_features(fixations, lengths, geometry):
    """用截至每一步的访问记录构造六列停止特征，形状为 (试次, 时间, 6)。

    各列依次是常数、已注视次数、完整访问过的路径数、当前是否在第一层、
    任一节点的最大回访次数、当前是否回访第一层。初始状态仅常数为 1，填充行全为 0。
    """
    n, width = fixations.shape
    visits = np.zeros((n, geometry.node_count + 1), dtype=int)
    x = np.zeros((n, width + 1, len(TERMS)), dtype=float)
    x[:, 0, 0] = 1
    for t in range(1, width + 1):
        i = np.flatnonzero(lengths >= t)
        nodes = fixations[i, t - 1]
        revisit = visits[i, nodes] > 0
        first = nodes <= 2
        visits[i, nodes] += 1
        seen = visits[i] > 0
        complete = seen[:, geometry.paths].all(axis=2).sum(axis=1)
        # 最大回访次数 M 是累计访问峰值减去首次访问，换到新节点也保留。
        # LR 只标记当前这一眼，因此必须在更新计数之前判断是否回访。
        features = (complete, first, visits[i].max(axis=1) - 1, first & revisit)
        x[i, t] = np.column_stack((np.ones(len(i)), np.full(len(i), t), *features))
    return x


def stop_log_probabilities(x, coefficients):
    """按继续、停止的顺序返回对数概率。填充行的线性分数为 0，由调用方排除。"""
    z = x @ coefficients
    return np.stack((log_expit(-z), log_expit(z)), axis=-1)
