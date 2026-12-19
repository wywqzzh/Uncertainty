"""信念引导搜索、采样更新与混合模型的决策规则，以及三阶段行为的联合损失。"""

import math

import torch
from torch import nn
from torch.nn import functional as F

from uncertainty.models.belief import (
    Belief,
    entropy,
    node_value,
    path_buffers,
    path_distribution,
)
from uncertainty.models.history import TreeHistoryPolicy


class BayesianSearch(nn.Module):
    """从同一时刻的信念预测下一眼、是否停止和最终路径。

    先计算假如继续搜索时的注视策略，用它给节点确定性加权，再计算停止概率。
    实际继续时才使用下一眼分布，停止时才使用路径分布。混合模型只替换注视策略。
    """

    def __init__(self, config, geometry):
        super().__init__()
        params = config['model']
        if params['fixation_bias']:
            raise ValueError("Paired updates require unbiased gaze")
        self.count_floor = float(params['count_floor'])
        if not 0 < self.count_floor < float('inf'):
            raise ValueError("count_floor must be finite and positive")
        self.fast_cuda = False
        self.method = params['kind']
        training = config['training']
        if training['terminal_weight'] != 1 or training['choice_weight'] != 1:
            raise ValueError('Expected unit STOP and choice weights')
        if self.method not in ('expected', 'sampled'):
            raise ValueError(self.method)
        n = len(params['joint_contrast']['datasets'])
        init = params["initial"]
        if len(init["gamma"]) != n:
            raise ValueError("Expected one gamma per condition.")
        observation = dict(params["belief"])
        observation["initial"] = {**params["fixed_observation"], "gamma": init["gamma"]}
        self.belief = Belief(distances=geometry.distances, fixed_endpoints=True, **observation)
        # 同一拟合组内共享注视参数。主模型的 43 项输入包含价值、熵和当前位置。
        self.uses_history = params.get("gaze", "belief") == "tree_history"
        if self.uses_history:
            self.gaze = TreeHistoryPolicy(geometry)
        else:
            self.gaze = nn.Linear(43, 14, bias=False, dtype=torch.double)
        self.path = path_buffers(geometry.paths)
        self.register_buffer('rewards', torch.arange(3, 19, dtype=torch.double))
        if params['choice_scope'] != 'depth':
            raise ValueError('Expected depth-weighted choice')
        coefficients = torch.tensor([init['alpha'], init['penalty']], dtype=torch.double)
        # 将初始价值权重和不确定性惩罚各均分给三层。训练中六个正系数可独立变化。
        coefficients = (coefficients / 3)[:, None].repeat(1, 3)
        paths = self.path.path_nodes
        # membership[p,j] 标记路径 p 是否经过节点 j，depths[j] 决定该节点使用哪层权重。
        self.register_buffer('membership', F.one_hot(paths, 14).sum(1).double(), persistent=False)
        depths = torch.empty(14, dtype=torch.long)
        for level in range(3):
            depths[paths[:, level]] = level
        self.register_buffer('depths', depths, persistent=False)
        self.log_choice = nn.Parameter(coefficients.log())
        # 同组内每个对比度分别学习停止偏置、两项确定性的权重和注视次数系数。
        self.stop_bias = nn.Parameter(torch.full((n,), init['stop_bias'], dtype=torch.double))
        weights = torch.tensor(
            [init['policy_confirmation_weight'], init['path_confirmation_weight']],
            dtype=torch.double,
        )
        self.log_certainty = nn.Parameter(weights.log().repeat(n, 1))
        self.count_weight = nn.Parameter(torch.full((n,), self.count_floor, dtype=torch.double))

    def states(self, values, previous, active, u, condition, initial=None):
        """整批回放和逐步模拟共用同一个观测与记忆更新过程。"""
        return self.belief.sequence(
            self.method, values, previous, active, u, condition, initial, self.fast_cuda
        )

    def fixation(self, x, previous, *, last=None, t=None):
        """给出继续搜索条件下的注视对数概率。混合模型仅读取截至当前的访问历史。"""
        if self.uses_history:
            if last is None or t is None:
                raise ValueError("Hybrid gaze requires the visit history through the current state")
            return self.gaze(previous, last, t)
        return packed_log_probs(self.gaze.weight, x, previous)

    def stop(self, fix, h, hp, t, condition):
        """返回各链的 [继续, 停止] 对数概率。t 是已经完成的注视次数。"""
        # 两项确定性均以 0.5 为中心。把继续的分数定为 0，停止分数即停止相对继续的对数几率。
        node, path = confirmations(fix.exp(), h, hp)
        a, p = self.log_certainty[condition].exp().unbind()
        score = self.stop_bias[condition] + a * (node - 0.5) + p * (path - 0.5)
        score = score + self.count_weight[condition] * t[:, None]
        return torch.stack((torch.zeros_like(score), score), -1).log_softmax(-1)

    def choice(self, x, h):
        """按深度加权节点价值并扣除熵惩罚，在八条路径间归一化。"""
        alpha, penalty = self.log_choice.exp().unbind()
        scores = packed_node_scores(x, h, self.membership, alpha, penalty, self.depths)
        return scores.log_softmax(-1)

    def readout(self, b, previous, t, condition, last=None):
        """一次处理多个有效状态。b 的末三维是链、节点、价值，各链分别计算决策。"""
        mu, h = self.belief.statistics(b)
        x = torch.cat((node_value(mu), h), -1)
        fix = self.fixation(x, previous, last=last, t=t)
        # 停止使用路径总价值分布的熵。选择使用沿途各节点的熵，两者不可互换。
        pmf = path_distribution(b, self.path, fast_cuda=self.fast_cuda)
        hp = entropy(pmf)
        stop = self.stop(fix, h, hp, t, condition)
        return fix, stop, self.choice(x, h)

    def forward(self, batch, condition, *, uniforms=None, capacity=None):
        """沿给定注视历史计算各链的对数概率。路径标签只在损失中使用。

        返回下一眼分布、实际下一眼的对数概率、逐步停止分布、终点路径分布和抽样
        对数概率。一次含 T 次注视的试次有 T 个注视目标、T+1 个停止判断和一次选择。
        """
        values, fixations, lengths = batch.value_indices, batch.fixations, batch.lengths
        t = torch.arange(fixations.size(1) + 1, device=values.device)
        active = t[None] <= lengths[:, None]
        previous = F.pad(fixations, (1, 0)).masked_fill(~active, 0)
        beliefs, scores = self.states(values, previous, active, uniforms, condition)
        # 合并批次与时间维，只计算需要的状态。捕获 CUDA 图时用预先估计的固定容量，
        # 因此可能包含额外的填充状态，后续按长度屏蔽。
        flat = active.flatten()
        indices = (
            flat.nonzero().flatten()
            if capacity is None
            else flat.int().topk(capacity, sorted=False).indices
        )
        last = self.gaze.visits(previous).flatten(0, 1)[indices] if self.uses_history else None
        outputs = self.readout(
            beliefs.flatten(0, 1)[indices],
            previous.flatten()[indices],
            t[indices % len(t)],
            condition,
            last,
        )

        def unpack(x):
            # 按原索引还原试次和时间顺序。固定容量下 topk 返回的索引不保证有序。
            result = x.new_zeros(flat.numel(), *x.shape[1:])
            return result.index_copy_(0, indices, x).unflatten(0, active.shape)

        fix, stop, choice = map(unpack, outputs)
        if capacity is not None:
            # 容量不足会丢失有效状态，用非有限损失触发训练端检查，避免静默截断。
            stop = stop.masked_fill(flat.sum() > capacity, float('nan'))
        rows = torch.arange(len(values), device=values.device)
        # 状态 t 预测第 t+1 眼。任务编号从 1 开始，取概率时转为从 0 开始的列索引。
        targets = (fixations - 1).masked_fill(~active[:, 1:], 0)
        obs = fix[:, :-1].gather(-1, targets[..., None, None].expand(-1, -1, fix.size(2), 1))
        return (
            fix[:, :-1],
            obs.squeeze(-1).masked_fill(~active[:, 1:, None], 0.0),
            stop,
            choice[rows, lengths],
            scores,
        )

    @staticmethod
    def loss(outputs, batch, mean_length):
        """从前向结果中取出真实事件的概率，按试次计算联合损失。"""
        _, obs, stop, choice, scores = outputs
        return trajectory_loss(obs, stop, choice, batch.lengths, batch.choices, scores, mean_length)

    @torch.no_grad()
    def predict(self, batch, condition, *, uniforms=None):
        """把多条感知链合成可与真实行为比较的条件预测。"""
        outputs = self(batch, condition, uniforms=uniforms)
        return predictions(*outputs[:4], batch.lengths)

    @torch.no_grad()
    def project(self):
        """约束保持率、衰减指数和正时间系数。其余正权重通过指数变换保证。"""
        self.belief.memory_retention.clamp_(0.0, 1.0)
        self.belief.log_gamma.clamp_(self.belief.bounds[2, 0], self.belief.bounds[2, 1])
        self.count_weight.clamp_(min=self.count_floor)

    @torch.no_grad()
    def settings(self):
        """导出可解释尺度的参数，选择系数按层排列，停止系数按条件排列。"""
        a, p = self.log_choice.exp().tolist()
        eta = self.log_certainty.exp().T.tolist()
        return dict(
            q_near=float(self.belief.q_near),
            a_far=float(self.belief.a_far),
            gamma=self.belief.gamma.tolist(),
            retention=float(self.belief.memory_retention),
            alpha=a,
            penalty=p,
            stop_bias=self.stop_bias.tolist(),
            policy_confirmation_weight=eta[0],
            path_confirmation_weight=eta[1],
            count_weight=self.count_weight.tolist(),
        )


def packed_node_scores(x, h, membership, alpha, penalty, depths):
    """每个节点贡献 α₍层₎·归一化均值 − 惩罚系数₍层₎·熵，按路径成员矩阵求和。"""
    return F.linear(alpha[depths] * x[..., :14] - penalty[depths] * h, membership)


def packed_log_probs(weight, x, previous):
    """计算信念引导的注视分布，允许每个目标读取所有节点的信息。"""
    # 前 28 列乘以价值和熵，后 15 列直接取当前位置对应的列，等价于乘以独热向量。
    # 同一状态的各条链共享真实注视位置，各自使用本链的信念。
    return (F.linear(x, weight[:, :28]) + weight[:, 28:].T[previous][:, None]).log_softmax(-1)


def confirmations(policy, node_entropy, path_entropy):
    """节点确定性按下一眼策略加权。路径确定性取八条路径中最大的 1−熵。"""
    return (policy * (1.0 - node_entropy)).sum(-1), 1.0 - path_entropy.amin(-1)


def trajectory_loss(observed, stop, choice, lengths, labels, log_draw, mean_length):
    """计算注视、停止时刻和路径选择的联合负对数似然，并按训练集平均长度缩放注视项。

    每条链先累加所有「继续且注视指定节点」事件，再加入终点停止和最终选择。
    多链情形在概率空间对整条轨迹取平均后再取对数，保留同一链跨时刻的依赖。
    """
    k = stop.size(-2)
    active = (
        torch.arange(observed.size(1), device=lengths.device)[None, :, None]
        < lengths[:, None, None]
    )
    gaze = observed.masked_fill(~active, 0.0)
    events = gaze + stop[:, :-1, :, 0].masked_fill(~active, 0.0)
    after = events.cumsum(1)
    prefix = events.sum(1)
    selected = choice.gather(-1, labels[:, None, None].expand(-1, k, 1)).squeeze(-1)
    full = (
        prefix + stop[torch.arange(len(lengths), device=lengths.device), lengths, :, 1] + selected
    )

    def weighted(logmean):
        # 两个前缀只差本次注视，边缘对数似然之差即给定过去和本次继续时的注视对数概率。
        # 联合项已含一次注视贡献，故只补上 (1/平均长度−1) 倍，停止和选择仍各占一份。
        gaze_logp = (logmean(after) - logmean(after - gaze)).sum(1)
        joint = logmean(full)
        return joint + (1 / mean_length - 1) * gaze_logp

    if k == 1:
        return -weighted(lambda x: x.squeeze(-1)).mean()
    likelihood = weighted(lambda x: x.logsumexp(-1) - math.log(k))
    # 离散采样不可直接反传。为每条链用其余链估计基线，以降低抽样分布梯度的方差。
    # log_draw 减去自身的脱离梯度副本，前向数值为零，反向仍保留抽样概率的梯度。
    with torch.no_grad():
        mask = torch.eye(k, dtype=torch.bool, device=lengths.device)
        loo = weighted(
            lambda x: x.unsqueeze(-2).masked_fill(mask, -math.inf).logsumexp(-1) - math.log(k - 1)
        )
        advantage = likelihood[:, None] - loo
    return -(likelihood + (advantage * (log_draw - log_draw.detach())).sum(-1)).mean()


def predictions(gaze, observed, stop, choice, lengths):
    """仅根据预测时已知的事件更新各链的相对权重。

    状态 t 的停止预测只用此前的继续与注视记录。下一眼再以本次继续为条件，
    终点路径则以本次停止为条件。返回注视和路径的对数概率、终点有效链数
    以及每个状态的继续和停止对数概率。有效链数等于 1/Σᵢwᵢ²。
    """
    prefix = F.pad((observed + stop[:, :-1, :, 0]).cumsum(1), (0, 0, 1, 0))
    joint = prefix.unsqueeze(-1) + stop
    hazard = joint.logsumexp(2).log_softmax(-1)
    next_gaze = (gaze + joint[:, :-1, :, 0].log_softmax(-1).unsqueeze(-1)).logsumexp(2)
    weights = joint[torch.arange(len(lengths), device=lengths.device), lengths, :, 1].log_softmax(
        -1
    )
    paths = (choice + weights.unsqueeze(-1)).logsumexp(1)
    return {
        "fixation_log_probabilities": next_gaze,
        "choice_log_probabilities": paths,
        "ess": (-(2 * weights).logsumexp(1)).exp(),
        "stop_log_probabilities": hazard,
    }


def joint_loss(model, outputs, batch, train_mean_length):
    """两个参考模型共用的损失。注视按训练集平均次数缩放，停止和选择按试次平均。"""
    fixation_logits, stop_logits, choice_logits = outputs[:3]
    lengths = batch.lengths
    batch_size, steps, _ = fixation_logits.shape
    active = torch.arange(steps, device=fixation_logits.device)[None, :] < lengths[:, None]
    logits = fixation_logits[active]
    targets = batch.fixations[active] - 1
    fixation = F.cross_entropy(logits, targets, reduction="sum")

    states = torch.arange(stop_logits.shape[1], device=stop_logits.device)[None, :]
    # t<T 计入继续，t=T 只计一次停止。T=0 的试次仍计入停止和选择。
    continue_mask = states < lengths[:, None]
    terminal_mask = states == lengths[:, None]
    stop_log_probability = stop_logits.log_softmax(-1)
    stop = (
        -(
            stop_log_probability[..., 0][continue_mask].sum()
            + stop_log_probability[..., 1][terminal_mask].sum()
        )
        / batch_size
    )
    choice = F.cross_entropy(choice_logits, batch.choices, reduction="sum")
    # γ 的正则项按条件取均值，避免联合训练时惩罚随条件数成倍增加。
    return (
        fixation / (batch_size * train_mean_length)
        + stop
        + choice / batch_size
        + model.gamma_lambda * model.belief.gamma.mean()
    )


class GazeChoice(nn.Module):
    """图 5 补充模型。保留主模型的信念、注视和选择模块，不构造停止概率或停止损失。"""

    method = "expected"
    fast_cuda = False

    def __init__(self, template):
        super().__init__()
        self.belief = template.belief
        self.gaze = template.gaze
        self.log_choice = template.log_choice
        self.path = template.path
        self.register_buffer("depths", template.depths)
        self.register_buffer("membership", template.membership)

    def states(self, d, k):
        time = torch.arange(d.fixations.size(1) + 1, device=d.lengths.device)
        active = time <= d.lengths[:, None]
        prev = F.pad(d.fixations, (1, 0)).masked_fill(~active, 0)
        history, _ = self.belief.sequence(
            "expected", d.value_indices, prev, active, None, k, None, self.fast_cuda
        )
        return history[:, :, 0], prev, active

    def readout(self, belief, prev):
        mu, h = self.belief.statistics(belief)
        x = torch.cat((node_value(mu), h), -1)
        gaze = packed_log_probs(self.gaze.weight, x[:, None], prev)[:, 0]
        path = packed_node_scores(
            x, h, self.membership, *self.log_choice.exp().unbind(), self.depths
        )
        return gaze, path.log_softmax(-1)

    def forward(self, d, k, *, uniforms=None, capacity=None):
        b, prev, active = self.states(d, k)
        gaze, paths = self.readout(b.flatten(0, 1), prev.flatten())
        rows = torch.arange(len(d.lengths), device=d.lengths.device)
        return (
            gaze.view(*active.shape, 14)[:, :-1],
            paths.view(*active.shape, 8)[rows, d.lengths],
            active[:, 1:],
        )

    @staticmethod
    def loss(outputs, d, mean_length):
        gaze, paths, valid = outputs
        labels = (d.fixations - 1).masked_fill(~valid, 0)
        obs = gaze.gather(2, labels.unsqueeze(-1)).squeeze(-1)
        return -obs.masked_fill(~valid, 0).sum(1).mean() / mean_length + F.nll_loss(
            paths, d.choices
        )

    @torch.no_grad()
    def project(self):
        self.belief.memory_retention.clamp_(0.0, 1.0)
        self.belief.log_gamma.clamp_(*self.belief.bounds[2].unbind())

    def settings(self):
        alpha, penalty = self.log_choice.detach().exp().tolist()
        return dict(
            gamma=self.belief.gamma.tolist(),
            retention=self.belief.memory_retention.item(),
            alpha=alpha,
            penalty=penalty,
        )
