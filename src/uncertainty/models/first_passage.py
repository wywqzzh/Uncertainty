"""八路径扩散模型的首次越界概率求解器。

每个注视区间长度定为 1，漂移率在区间内恒定，单位时间扩散方差为 1。
通过吸收边界的转移核排除区间内越界后又返回的轨迹。只对空间分布和赢家
时刻的积分作数值离散，越界事件本身按连续时间处理。
"""

import math

import numpy as np
import torch
from torch import nn


class FirstPassageRace(nn.Module):
    """在八条路径都尚未越界的条件下，分别推进各自的证据分布。

    用距离 a = 边界 B − 证据 E 表示状态，正漂移会缩短距离。a=0 为吸收边界。
    网格远端仅用于截断积分范围，可用 tail_mass 检查遗漏的概率。
    """

    def __init__(self, grid_size=129, max_distance=40.0, quadrature_order=24):
        super().__init__()
        if grid_size < 3 or grid_size % 2 != 1:
            raise ValueError("Simpson spatial quadrature requires an odd grid_size >= 3.")
        self.spacing = max_distance / (grid_size - 1)
        self.max_distance = float(max_distance)
        grid = torch.arange(grid_size, dtype=torch.float64) * self.spacing
        # 空间积分采用辛普森公式，权重依次为 1、4、2、…、4、1，再乘以网格间距的三分之一。
        spatial_weights = torch.full_like(grid, 2.0)
        spatial_weights[1:-1:2] = 4.0
        spatial_weights[[0, -1]] = 1.0
        self.register_buffer("spatial_weights", spatial_weights * self.spacing / 3.0)
        # 把高斯–勒让德积分节点从 [−1, 1] 映射到一个决策区间 [0, 1]。
        points, weights = np.polynomial.legendre.leggauss(quadrature_order)
        self.register_buffer("grid", grid)
        self.register_buffer("times", torch.tensor((points + 1.0) / 2.0, dtype=torch.float64))
        self.register_buffer("weights", torch.tensor(weights / 2.0, dtype=torch.float64))
        self.register_buffer("difference", grid[None, :] - grid[:, None])
        # 对给定的正起止距离 a、b，区间内从未触碰边界的条件概率为 1−exp(−2ab)。
        self.register_buffer("bridge", -torch.expm1(-2.0 * grid[:, None] * grid[None, :]))
        # 零漂移核由网格唯一决定，无需随拟合权重重复保存。
        kernel = (-0.5 * self.difference.square()).exp() * self.bridge
        kernel = kernel * self.spatial_weights / math.sqrt(2.0 * math.pi)
        self.register_buffer("zero_drift_kernel", kernel, persistent=False)

    @staticmethod
    def survival(distance, drift, time):
        """恒定漂移下单条路径至给定时刻仍未越界的概率。镜像项在对数空间计算。"""
        root = time.sqrt()
        first = torch.special.ndtr((distance - drift * time) / root)
        log_image = 2.0 * drift * distance + torch.special.log_ndtr(-(distance + drift * time) / root)
        return (first - log_image.exp()).clamp_min(1e-300)

    def stop_logits(self, mass, drift, distance):
        """先对各路径的起始距离积分，再将八条路径的生存概率相乘得到继续概率。"""
        end_survival = (mass * self.survival(distance, drift[..., None], drift.new_tensor(1.0))).sum(-1)
        log_continue = end_survival.clamp_min(1e-300).log().sum(-1)
        # 当继续概率接近 1 时，用 expm1 避免直接相减造成精度损失。
        log_stop = (-torch.expm1(log_continue)).clamp_min(1e-300).log()
        return torch.stack((log_continue, log_stop), -1)

    def choice_logits(self, mass, drift, distance):
        """给定本区间内发生了越界，计算各条路径最先越界的条件对数概率。"""
        time = self.times[:, None]
        a = distance.unsqueeze(-2)
        v = drift[..., None, None]
        survival = (mass.unsqueeze(-2) * self.survival(a, v, time)).sum(-1)
        density = a / (math.sqrt(2.0 * math.pi) * time.pow(1.5))
        density = density * (-0.5 * (a - v * time).square() / time).exp()
        density = (mass.unsqueeze(-2) * density).sum(-1)
        log_survival = survival.clamp_min(1e-300).log()
        # 路径 i 在时刻 t 获胜的密度 = 它的首次越界密度 × 其余七条路径到 t 的生存概率。
        log_integrand = density.clamp_min(1e-300).log() + log_survival.sum(-2, keepdim=True) - log_survival
        log_winner = torch.logsumexp(log_integrand + self.weights.log(), dim=-1)
        # 总停止概率已由解析生存概率确定。这里只把积分结果归一化为八个赢家的条件概率。
        return log_winner.log_softmax(-1)

    def interval(self, mass, drift, distance):
        """返回继续与停止的对数概率，以及停止条件下各条路径获胜的对数概率。"""
        return self.stop_logits(mass, drift, distance), self.choice_logits(mass, drift, distance)

    def transition(self, drift, distance=None):
        """计算一个区间内未越界且落在各目标网格的概率质量，起点可取整张网格或指定距离。"""
        if distance is None:
            displacement = self.difference + drift[..., None, None]
            bridge = self.bridge
        else:
            displacement = self.grid - distance[..., None] + drift[..., None]
            bridge = -torch.expm1(-2.0 * distance[..., None] * self.grid)
        return (
            (-0.5 * displacement.square()).exp()
            * bridge
            * (self.spatial_weights / math.sqrt(2.0 * math.pi))
        )

    def start(self, drift, boundary):
        """初始证据为 0，到边界的距离确定为 B。首个区间后再转到离散网格。"""
        distance = boundary.expand_as(drift)[..., None]
        mass = torch.ones_like(distance)
        stop, choice = self.interval(mass, drift, distance)
        updated = self.transition(drift, boundary.expand_as(drift))
        updated = updated / updated.sum(-1, keepdim=True).clamp_min(1e-300)
        return updated, stop, choice

    def propagate(self, mass, drift):
        """返回本区间未越界条件下的终点概率质量，每条路径沿网格重新归一化。"""
        # 漂移过大时指数因子可能超出双精度范围，改为直接计算带漂移的转移核。
        if float(drift.detach().abs().max()) * self.max_distance > 600.0:
            kernel = self.transition(drift)
            survival = self.survival(self.grid, drift[..., None], drift.new_tensor(1.0))
            kernel = kernel * (survival / kernel.sum(-1).clamp_min(1e-300))[..., None]
            updated = torch.matmul(mass.unsqueeze(-2), kernel).squeeze(-2)
            return updated / updated.sum(-1, keepdim=True).clamp_min(1e-300)
        # K_v(a,b) = K_0(a,b) exp(v·a − v·b − v²/2)。
        # 按解析生存概率校正每一行后，只依赖起点 a 的因子抵消。保留终点因子，
        # 用两次共享矩阵乘法替代为每个试次的每条路径单独生成整张转移矩阵。
        tilt = (-drift[..., None] * (self.grid - self.max_distance / 2.0)).exp()
        row_sum = tilt @ self.zero_drift_kernel.T
        survival = self.survival(self.grid, drift[..., None], drift.new_tensor(1.0))
        source = mass * survival / row_sum.clamp_min(1e-300)
        updated = (source @ self.zero_drift_kernel) * tilt
        return updated / updated.sum(-1, keepdim=True).clamp_min(1e-300)

    def step(self, mass, drift):
        """从区间起始分布计算本步决策，并为仍继续的试次给出下一步分布。"""
        stop, choice = self.interval(mass, drift, self.grid)
        return self.propagate(mass, drift), stop, choice

    def tail_mass(self, mass, drift):
        """在本区间未越界的条件下，估计终点距离超过网格上限的概率。"""
        a = self.grid
        v = drift[..., None]
        first = torch.special.ndtr(a - v - self.max_distance)
        image = (2.0 * v * a + torch.special.log_ndtr(-self.max_distance - a - v)).exp()
        omitted = (mass * (first - image).clamp_min(0.0)).sum(-1)
        survival = (mass * self.survival(a, v, v.new_tensor(1.0))).sum(-1)
        return omitted / survival.clamp_min(1e-300)
