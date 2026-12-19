"""八路径扩散竞争模型。最先越界的时刻决定停止，最先越界的路径决定选择。"""

import math

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from uncertainty.models.belief import Belief
from uncertainty.models.first_passage import FirstPassageRace


class DiffusionRace(nn.Module):
    """由节点信念生成八条路径的漂移率，共用一个可学习且不随时间变化的正边界。

    注视策略单独预测下一眼。扩散部分将 14 个原始均值和 14 个归一化熵送入
    两层各 8 个单元的网络，再根据相邻时刻的分数构造漂移率。
    """

    def __init__(
        self,
        belief,
        paths,
        *,
        grid_size=193,
        max_distance=40.0,
        quadrature_order=48,
        gamma_lambda=0.01,
    ):
        super().__init__()
        self.belief = belief
        self.gamma_lambda = gamma_lambda
        self.fixation_head = nn.Linear(43, 14, dtype=torch.float64)
        self.register_buffer('paths', torch.tensor(np.array(paths) - 1, dtype=torch.long))
        self.drift_encoder = nn.Sequential(
            nn.Linear(28, 8, dtype=torch.float64),
            nn.Tanh(),
            nn.Linear(8, 8, dtype=torch.float64),
            nn.Tanh(),
        )
        self.drift_head = nn.Linear(8, 8, dtype=torch.float64)
        nn.init.zeros_(self.drift_head.weight)
        nn.init.constant_(self.drift_head.bias, 0.25)
        # 先对初值 4 做 softplus 的逆变换，后续优化不受限的原始参数，实际边界保持为正。
        self.raw_boundary = nn.Parameter(
            torch.tensor(math.log(math.expm1(4.0)), dtype=torch.float64)
        )
        self.race = FirstPassageRace(grid_size, max_distance, quadrature_order)
        self.raw_history_weight = nn.Parameter(torch.zeros((), dtype=torch.float64))

    @property
    def boundary(self):
        """返回所有路径、所有区间共用的越界阈值。"""
        return F.softplus(self.raw_boundary)

    def drifts(self, beliefs):
        """返回当前状态的八个路径分数，尚未扣除上一时刻的分数。"""
        means, entropy = self.belief.statistics(beliefs)
        return self.drift_head(self.drift_encoder(torch.cat((means, entropy), dim=-1)))

    @property
    def history_weight(self):
        """上一时刻路径分数的扣除比例 ρ，与信念中的记忆保持率是两个参数。"""
        return self.raw_history_weight.sigmoid()

    def drift_from_scores(self, scores, previous):
        """区间漂移率 v_t = s_t − ρ·s_{t−1}，修正的是输入分数，累积证据本身不衰减。"""
        return scores - self.history_weight * previous

    def race_drifts(self, beliefs):
        """将分数序列右移一格构造历史项，中心观测之前的分数固定为 0。"""
        scores = self.drifts(beliefs)
        previous = torch.cat((torch.zeros_like(scores[:, :1]), scores[:, :-1]), 1)
        return self.drift_from_scores(scores, previous)

    def forward(self, value_indices, fixations, lengths, condition=None):
        """按真实历史递推尚未越界时的证据分布，计算逐步停止和给定终点的选择概率。"""
        beliefs = self.belief(value_indices, fixations, lengths, condition)
        features = self.belief.features(beliefs, fixations, lengths)
        drift = self.race_drifts(beliefs)
        # 中心观测后已可发生首次越界。零注视试次直接保留这一步的选择分布。
        mass, stop, choice = self.race.start(drift[:, 0], self.boundary)
        stop_states = [stop]
        terminal_masses, terminal_indices = [], []
        lengths_cpu = lengths.cpu()
        for step in range(1, beliefs.shape[1]):
            # 仅推进仍有真实观测的试次。index 指向原批次，terminal 指向当前子批次。
            index_cpu = (lengths_cpu >= step).nonzero().flatten()
            if not len(index_cpu):
                break
            index = index_cpu.to(lengths.device)
            terminal = (lengths_cpu[index_cpu] == step).nonzero().flatten().to(lengths.device)
            # 赢家概率必须从终止区间开始前的分布计算。推进后已排除本区间越界的轨迹。
            terminal_indices.append(index[terminal])
            terminal_masses.append(mass[index[terminal]])
            stop = self.race.stop_logits(mass[index], drift[index, step], self.race.grid)
            updated = self.race.propagate(mass[index], drift[index, step])
            mass = mass.index_copy(0, index, updated)
            stop_states.append(stop.new_zeros((len(lengths), 2)).index_copy(0, index, stop))
        if terminal_indices:
            # 汇集不同长度的终点后统一积分，避免每一步为所有未结束试次计算赢家概率。
            index = torch.cat(terminal_indices)
            terminal_choice = self.race.choice_logits(
                torch.cat(terminal_masses), drift[index, lengths[index]], self.race.grid
            )
            choice = choice.index_copy(0, index, terminal_choice)
        stop_sequence = torch.stack(stop_states, 1)
        stop_sequence = F.pad(stop_sequence, (0, 0, 0, beliefs.shape[1] - stop_sequence.shape[1]))
        active = torch.arange(fixations.shape[1], device=lengths.device)[None] < lengths[:, None]
        fixation = self.fixation_head(features[:, :-1]).masked_fill(~active[..., None], 0.0)
        return fixation, stop_sequence, choice, beliefs

    @torch.no_grad()
    def parameters_summary(self):
        """导出实际参数值，单条件回放还报告分数输出层的权重和偏置摘要。"""
        summary = dict(
            boundary=float(self.boundary),
            q_near=float(self.belief.q_near),
            a_far=float(self.belief.a_far),
            gamma=self.belief.gamma.tolist(),
            history_weight=float(self.history_weight),
        )
        if self.belief.log_gamma.ndim == 0:
            summary["drift_weight_norm"] = float(self.drift_head.weight.norm())
            summary["drift_bias_mean"] = float(self.drift_head.bias.mean())
        if self.belief.memory_retention is not None:
            summary["memory_retention"] = float(self.belief.memory_retention)
        return summary


class BoundedProbability(nn.Module):
    """在原有上下界内用平滑变换表示观测概率，初始化时用逆变换保留给定概率。"""

    def __init__(self, lower, upper):
        super().__init__()
        self.register_buffer('lower', lower.detach().clone())
        self.register_buffer('upper', upper.detach().clone())

    def forward(self, raw):
        return self.lower + (self.upper - self.lower) * raw.sigmoid()

    def right_inverse(self, value):
        return torch.logit((value - self.lower) / (self.upper - self.lower))


def restore_best(model, source):
    """加载已拟合参数，保留当前求解网格，便于同一组权重在更细网格上复核。"""
    state = model.state_dict()
    device = next(model.parameters()).device
    fixed = {key for key in state if not key.startswith("race.")}
    supplied = {key for key in source['state_dict'] if not key.startswith("race.")}
    if fixed != supplied:
        raise ValueError("Incomplete or unexpected diffusion parameters")
    state.update(
        {
            key: torch.from_numpy(value).to(device)
            for key, value in source['state_dict'].items()
            if not key.startswith('race.')
        }
    )
    model.load_state_dict(state)


def build_model(config, geometry, *, joint=True):
    """构建有遗忘的八路径竞争模型。联合拟合用 γ 向量，单条件回放用标量。"""
    params = config["model"]
    if params["race_variant"] != "F8-8-forgetting":
        raise ValueError("Only the retained F8-8 belief-forgetting model is supported.")
    observation = dict(params["belief"])
    if joint:
        count = len(params["joint_contrast"]["datasets"])
        initial = observation["initial"]
        observation["initial"] = dict(initial, gamma=[initial["gamma"]] * count)
    else:
        observation.setdefault("memory_retention", 0.99)
    belief = Belief(distances=geometry.distances, **observation)
    torch.nn.utils.parametrize.register_parametrization(
        belief, 'q_near', BoundedProbability(belief.bounds[0, 0], belief.bounds[0, 1])
    )
    return DiffusionRace(
        belief,
        geometry.paths,
        **config['model']['adaptive_race'],
        gamma_lambda=config['training']['gamma_lambda'],
    )


def condition_snapshot(model, config, geometry, condition):
    """从联合拟合复制一个只用于推断的单条件模型，只选取对应的 γ，其余权重共享同一取值。

    临时构建网络会随机初始化参数，因此隔离并恢复随机数状态，确保回放不改变后续训练。
    """
    device = next(model.parameters()).device
    with torch.random.fork_rng(devices=[]):
        snapshot = build_model(config, geometry, joint=False).to(device)
    state = dict(model.state_dict())
    state['belief.log_gamma'] = state['belief.log_gamma'][condition]
    snapshot.load_state_dict(state)
    return snapshot.eval()
