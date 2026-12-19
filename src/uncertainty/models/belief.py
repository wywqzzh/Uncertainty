"""从注视位置更新节点价值信念，并由三个节点的分布计算路径总价值分布。

张量末两维通常是 14 个节点和 6 档价值。任务节点编号为 1～14，中心为 0。
价值索引为 0～5，计算均值时才映射回实际价值 1～6。
"""

import math

import torch
from torch import nn
from torch.nn import functional as F


def entropy(p):
    """沿末维计算归一化熵。确定分布为 0，均匀分布为 1，零概率项贡献为 0。"""
    return -(p * p.clamp_min(torch.finfo(p.dtype).tiny).log()).sum(-1) / math.log(p.size(-1))


def node_value(mean):
    """将节点期望价值从 [1, 6] 映射到 [−1, 1]，均匀先验对应 0。"""
    return (mean - 3.5) / 2.5


def path_value(mean):
    """按三节点总价值的范围 [3, 18] 归一化，等价于取三个归一化节点值的均值。"""
    return (mean - 10.5) / 7.5


def path_buffers(paths):
    """预计算路径索引和两次求和所需的映射，保留已拟合权重中的 path.* 键。"""
    path = nn.Module()
    levels = torch.arange(6)
    # 用从 0 开始的索引相加。两节点有 11 种和，加入第三个节点后有 16 种。
    # 每一行把一种取值组合分到唯一的总和列，同一列的概率随后相加。
    pairs = levels[:, None] + levels[None, :]
    totals = levels[:, None] + torch.arange(11)[None, :]
    path.register_buffer("path_nodes", torch.tensor(paths.copy(), dtype=torch.long) - 1)
    path.register_buffer("pair_kernel", F.one_hot(pairs, 11).double().reshape(36, 11))
    path.register_buffer("sum_kernel", F.one_hot(totals, 16).double().reshape(66, 16))
    return path


def _convolve(left, right, kernel):
    """先用外积求独立取值的联合概率，再按总和归并，保留所有批次维。"""
    return (left.unsqueeze(-1) * right.unsqueeze(-2)).flatten(-2) @ kernel


def path_distribution(beliefs, path, *, fast_cuda=False):
    """把 (..., 14, 6) 的节点信念转为 (..., 8, 16) 的路径边缘分布。

    每条路径内部按节点独立计算总价值 3～18 的概率。不同路径可以共享节点，
    这里不计算八条路径之间的联合分布，也不直接给出路径被选中的概率。
    """
    if fast_cuda:
        from uncertainty.kernels.path import PathPMF

        return PathPMF.apply(beliefs, path.path_nodes)
    nodes = beliefs[..., path.path_nodes, :]
    pair = _convolve(nodes[..., 0, :], nodes[..., 1, :], path.pair_kernel)
    return _convolve(nodes[..., 2, :], pair, path.sum_kernel)


def _check_distributions(levels, prior, confusion, distances):
    # 距离矩阵包含中心。混淆矩阵每列对应一个真实价值，每行对应一种观测，
    # 给出判断出错时各错误类别的条件概率，因此对角线为 0。
    if levels.shape != (6,) or prior.shape != (6,):
        raise ValueError("value_levels and prior must each have six entries.")
    if confusion.shape != (6, 6) or distances.shape != (15, 15):
        raise ValueError("Expected confusion (6,6) and task distances (15,15).")
    if not torch.isfinite(levels).all() or not torch.all(levels[1:] > levels[:-1]):
        raise ValueError("Value levels must be finite and strictly increasing.")
    if not torch.all(prior > 0):
        raise ValueError("Prior probabilities must be positive.")
    if not torch.isclose(prior.sum(), prior.new_tensor(1.0), atol=1e-12, rtol=0.0):
        raise ValueError("Prior probabilities must sum to one.")
    if not torch.all(confusion >= 0):
        raise ValueError("Confusion probabilities must be nonnegative.")
    if not torch.all(confusion.diag().abs() <= 1e-14):
        raise ValueError("Confusion diagonal must be zero.")
    if not torch.all((confusion.sum(0) - 1.0).abs() <= 1e-12):
        raise ValueError("Each confusion column must sum to one.")


def _observation_parameters(levels, confusion, initial, bounds):
    # 要求近处正确观测的概率至少与最可能的错误类别相等，即 q ≥ (1−q) max(confusion)。
    q_min = float(confusion.max() / (1.0 + confusion.max()))
    lower, upper = bounds["q_near"]
    if not q_min <= lower < upper <= 1.0:
        raise ValueError("q_near bounds must favor the true category and stay within [0,1].")
    lower, upper = bounds["a_far"]
    if not 0.0 <= lower < upper <= 1.0:
        raise ValueError("a_far bounds must lie within [0,1].")
    lower, upper = bounds["gamma"]
    if not 0.0 < lower < upper or not math.isfinite(upper):
        raise ValueError("gamma bounds must be positive and finite.")
    names = ("q_near", "a_far", "gamma")
    limits = torch.tensor([bounds[name] for name in names], dtype=torch.float64)
    near = levels.new_tensor(initial["q_near"])
    far = levels.new_tensor(initial["a_far"])
    gamma = levels.new_tensor(initial["gamma"])
    if gamma.ndim > 1 or gamma.numel() == 0:
        raise ValueError("Expected a scalar gamma or one gamma per condition.")
    for value, (lower, upper) in zip((near, far, gamma), limits):
        if not ((lower <= value) & (value <= upper)).all():
            raise ValueError("Initial observation parameters must lie within their bounds.")
    return limits, near, far, gamma


class Belief(nn.Module):
    """维护每个节点的六档价值分布，每次注视都可更新全部节点。

    forward 为参考模型逐一枚举观测。sequence 用于固定观测端点的模型，
    按配置计算期望更新或保留多条独立采样历史。两者都先遗忘，再加入新证据。
    单条件回放用标量 γ。按条件读取参数时，只有一个条件也保留向量维度。
    """

    def __init__(
        self,
        *,
        value_levels,
        prior,
        confusion,
        distances,
        initial,
        bounds,
        memory_retention=None,
        fixed_endpoints=False,
    ):
        super().__init__()
        levels = torch.tensor(value_levels, dtype=torch.float64)
        prior = torch.tensor(prior, dtype=torch.float64)
        confusion = torch.tensor(confusion, dtype=torch.float64)
        distances = torch.tensor(distances, dtype=torch.float64)
        _check_distributions(levels, prior, confusion, distances)
        limits, near, far, gamma = _observation_parameters(levels, confusion, initial, bounds)

        # γ 为正，在对数空间优化。仅将 γ 的约束也转到对数空间。
        limits[2] = limits[2].log()
        self.register_buffer("bounds", limits)
        self.register_buffer("value_levels", levels)
        self.register_buffer("prior", prior)
        self.register_buffer("confusion", confusion)
        self.register_buffer("identity", torch.eye(6, dtype=torch.float64))
        # 15 种注视来源（含中心）× 14 个待估计节点。距离按整棵树的最大距离缩放。
        base = (1.0 - distances[:, 1:] / distances.max()).clamp(0.0, 1.0)
        self.register_buffer("positive_base", base > 0)
        # 最远处的底数为 0。先避开 log(0)，求幂后再用掩码恢复精确的 0。
        self.register_buffer("log_base", base.masked_fill(base == 0, 1.0).log())

        # 固定端点作为缓冲量随模型保存，不参与优化。注册顺序与已有权重一致。
        self.fixed_endpoints = fixed_endpoints
        if fixed_endpoints:
            if near != 1 or far != 0:
                raise ValueError("Symmetric updates require q_near=1 and a_far=0.")
            self.register_buffer("q_near", near)
            self.register_buffer("a_far", far)
        else:
            self.q_near = nn.Parameter(near)
            self.a_far = nn.Parameter(far)
        self.log_gamma = nn.Parameter(gamma.log())
        self.memory_retention = (
            None
            if memory_retention is None
            else nn.Parameter(torch.tensor(memory_retention, dtype=torch.float64))
        )

    @property
    def gamma(self):
        """将训练用的对数参数还原为观测衰减指数。"""
        return self.log_gamma.exp()

    def foveal_kernel(self):
        """注视目标本身时，以 q_near 读对价值，其余概率按混淆矩阵分配。"""
        q_near = self.q_near
        return q_near * self.identity + (1.0 - q_near) * self.confusion

    def observation_decay(self, gamma):
        """计算 (1−d/d_max)^γ。该项控制清晰观测的权重，随机猜测也可能读对。"""
        return (gamma * self.log_base).exp().masked_fill(~self.positive_base, 0.0)

    def observation_kernels(self, condition=None):
        """返回形状为 (15, 14, 6, 6) 的 P(观测 | 真实价值)，末维是真实价值。"""
        if self.log_gamma.ndim == 0:
            if condition is not None:
                raise ValueError("A single-condition view already has a fixed condition.")
            gamma = self.gamma
        else:
            if condition is None:
                raise ValueError("Select a condition for the joint model.")
            gamma = self.log_gamma[condition].exp()
        decay = self.observation_decay(gamma)
        # 以 weight 混合近处观测核和均匀噪声。即使 a_far 为 0，最远处仍有 1/6 概率读对。
        weight = self.a_far + (1.0 - self.a_far) * decay
        near = self.foveal_kernel()
        return weight[..., None, None] * near + (1.0 - weight[..., None, None]) / 6.0

    def forget(self, belief):
        """以保持率 r 延续旧信念，将剩余质量按初始先验分配。未配置保持率时完整保留。"""
        if self.memory_retention is None:
            return belief
        return self.memory_retention * belief + (1.0 - self.memory_retention) * self.prior

    def step(self, belief, value_indices, kernels):
        """对单步的六种可能观测分别做贝叶斯更新，再按真实价值下的观测概率加权。

        分母对假设价值求和，得到当前先验预测的观测概率。外层权重则取观测核中
        真实价值所在的列。真实价值只决定观测如何产生，不直接替代模型的先验。
        """
        joint = self.forget(belief).unsqueeze(-2) * kernels
        denominator = joint.sum(-1, keepdim=True)
        weights = kernels.gather(-1, value_indices[..., None, None].expand(-1, -1, 6, 1))
        # 分母为零时该观测的联合质量也为零。只替换这些分母，避免给信念人为添加概率。
        safe = denominator.masked_fill(denominator == 0, 1.0)
        posterior = (weights * joint / safe).sum(-2)
        return posterior / posterior.sum(-1, keepdim=True)

    def forward(self, value_indices, fixations, lengths, condition=None):
        """按真实注视序列回放，返回 (批次, 最大注视次数+1, 14, 6)。

        状态 0 已包含中心观测。完成 T 次注视后用状态 T 做选择，后面的填充位置
        沿用最后一次有效信念。因此没有注视的试次也保留一个可停止和选择的状态。
        """
        kernels = self.observation_kernels(condition)
        batch_size = value_indices.shape[0]
        belief = self.prior.expand(batch_size, 14, 6)
        belief = self.step(belief, value_indices, kernels[0].expand(batch_size, -1, -1, -1))
        states = [belief]
        for time in range(fixations.shape[1]):
            active = time < lengths
            source = fixations[:, time].masked_fill(~active, 0)
            updated = self.step(belief, value_indices, kernels[source])
            belief = torch.where(active[:, None, None], updated, belief)
            states.append(belief)
        return torch.stack(states, dim=1)

    def statistics(self, beliefs):
        """先得到更新后的分布，再从同一分布提取原始均值和归一化熵。"""
        means = (beliefs * self.value_levels).sum(-1)
        return means, entropy(beliefs)

    @torch.no_grad()
    def project_parameters_(self):
        """在优化步骤之后，将观测参数和记忆保持率限制在各自的可行范围内。"""
        for parameter, limits in zip((self.q_near, self.a_far, self.log_gamma), self.bounds):
            parameter.clamp_(limits[0], limits[1])
        if self.memory_retention is not None:
            self.memory_retention.clamp_(0.0, 1.0)

    def features(self, beliefs, fixations, lengths):
        """为参考模型生成整段特征，中心对应第一行，终点之后的填充行清零。"""
        active = torch.arange(beliefs.shape[1], device=beliefs.device)[None, :] <= lengths[:, None]
        previous = torch.cat((fixations.new_zeros((fixations.shape[0], 1)), fixations), dim=1)
        previous = previous.masked_fill(~active, 0)
        return self.state_features(beliefs, previous).masked_fill(~active[..., None], 0.0)

    def state_features(self, beliefs, previous_fixations):
        """拼接 14 个原始均值、14 个归一化熵和 15 维当前位置独热编码，中心索引为 0。"""
        if beliefs.ndim == 2:
            beliefs = beliefs.unsqueeze(0)
        previous_fixations = torch.as_tensor(
            previous_fixations, dtype=torch.long, device=beliefs.device
        ).expand(beliefs.shape[:-2])
        means, uncertainty = self.statistics(beliefs)
        one_hot = F.one_hot(previous_fixations, num_classes=15).to(beliefs.dtype)
        return torch.cat((means, uncertainty, one_hot), dim=-1)

    @staticmethod
    def expected_update(prior, likelihood, off, weight):
        """利用对称观测核 Q(o|v) = off + weight·I[o=v] 计算期望后验。

        denom 是对各观测的先验预测概率，likelihood 是真实价值下各观测的概率。
        对每个假设价值 v，把六种观测共有的噪声贡献与 o=v 时的额外贡献拆开，
        即可省去显式的 6×6 矩阵。结果由调用方统一归一化。
        """
        denom = off + weight * prior
        ratio = likelihood / denom.masked_fill(denom == 0.0, 1.0)
        return prior * (off * ratio.sum(-1, keepdim=True) + weight * ratio)

    @staticmethod
    def sampled_update(w, off, levels, truth, u, active):
        """每个时刻、每个节点、每条链抽取一次观测，并返回各链完整观测序列的对数概率。"""
        # 固定均匀随机数 u 后用逆分布法取样。离散索引不求导，抽样概率保留梯度。
        with torch.no_grad():
            cdf = off[..., None] * (levels + 1) + w[..., None] * (levels >= truth)
            sampled = torch.searchsorted(cdf, u, right=True).clamp_max(5)
        log_draw = (off[..., None] + w[..., None] * (sampled == truth)).clamp_min(1e-300).log()
        # 只在有效时刻累加所有节点的对数概率。将链维移到节点维之前以便逐链递推。
        log_draw = (log_draw * active[..., None, None]).sum((1, 2))
        evidence = sampled.transpose(2, 3)[..., None] == levels
        return evidence, log_draw

    def sequence(self, method, values, previous, active, u, condition, initial, fast_cuda):
        """返回 (批次, 时间, 链, 节点, 价值) 的信念序列和可选的抽样对数概率。

        整段回放从中心开始。闭环模拟可传入上一步的 initial，只更新当前一步。
        期望更新保留一个状态，采样更新中每条链只继承本链上一步的后验。
        """
        if not self.fixed_endpoints or self.log_gamma.ndim != 1:
            raise ValueError(
                "Packed histories require fixed endpoints and condition-specific gamma."
            )
        k = 1 if method == 'expected' else u.size(-1)
        w = self.observation_decay(self.gamma[condition])[previous]
        off = (1.0 - w) / 6.0
        levels = torch.arange(6, device=w.device)
        truth = values[:, None, :, None]
        if method == 'sampled':
            evidence, log_draw = self.sampled_update(w, off, levels, truth, u, active)
        else:
            log_draw = None
            evidence = (truth == levels).unsqueeze(2)
        w, off = w[:, :, None, :, None], off[:, :, None, :, None]
        # 对称核下，两种计算共用同一表达式。期望法沿末维枚举观测，采样法枚举假设价值。
        likelihood = off + w * evidence
        b = self.prior.expand(len(values), k, 14, 6) if initial is None else initial
        # 加速内核从固定先验启动。模拟若已有上一时刻的信念，走下面的逐步实现。
        if fast_cuda and initial is None:
            from uncertainty.kernels.belief import BeliefRecursion

            decay = w if method == 'expected' else None
            return BeliefRecursion.apply(
                likelihood, self.prior, self.memory_retention, active, decay
            ), log_draw
        states = []
        for t, y in enumerate(likelihood.unbind(1)):
            prior = self.forget(b)
            if method == 'sampled':
                raw = prior * y
            else:
                raw = self.expected_update(prior, y, off[:, t], w[:, t])
            updated = raw / raw.sum(-1, keepdim=True)
            # 已经结束的试次既不遗忘也不接收新证据。
            b = torch.where(active[:, t, None, None, None], updated, b)
            states.append(b)
        return torch.stack(states, 1), log_draw
