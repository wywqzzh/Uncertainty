"""非扩散基准模型。三项决策共享节点信念，训练损失见 bayesian.joint_loss。"""

import torch
from torch import nn

from uncertainty.models.belief import Belief


class CategoricalModel(nn.Module):
    """以离散信念为输入，分别预测下一眼、是否停止及最终路径。

    注视层读取 14 个原始均值、14 个归一化熵和 15 维位置编码。停止和选择只读取
    前 28 项，不显式输入时间或位置。与主模型不同，这里的均值保留 1～6 的原始尺度。
    """

    def __init__(self, belief: Belief, *, gamma_lambda=0.01):
        super().__init__()
        self.belief = belief
        self.gamma_lambda = gamma_lambda
        self.fixation_head = nn.Linear(43, 14, dtype=torch.float64)
        self.choice_head = nn.Linear(28, 8, bias=False, dtype=torch.float64)
        self.stop_encoder = nn.Sequential(nn.Linear(28, 16, dtype=torch.float64), nn.Tanh())
        self.stop_head = nn.Linear(16, 2, bias=False, dtype=torch.float64)
        # 两个输出层均无偏置，零权重使初始路径概率均为 1/8，初始停止概率为 1/2。
        nn.init.zeros_(self.choice_head.weight)
        nn.init.zeros_(self.stop_head.weight)

    def choice_logits(self, features):
        """线性映射直接输出八个路径分数，不把分数限定为沿途节点贡献之和。"""
        return self.choice_head(features[..., :28])

    def stop_logits(self, features):
        """先提取 16 维非线性特征，再输出继续和停止两个分数。"""
        return self.stop_head(self.stop_encoder(features[..., :28]))

    def decision_logits(self, beliefs, previous_fixations, *, completed_fixations=None):
        """闭环模拟的单步接口，支持单个或一批信念。基准模型不使用已完成的注视次数。"""
        single = beliefs.ndim == 2
        if single:
            beliefs = beliefs.unsqueeze(0)
        features = self.belief.state_features(beliefs, previous_fixations)
        fixation = self.fixation_head(features)
        stop = self.stop_logits(features)
        choice = self.choice_logits(features)
        if single:
            return fixation[0], stop[0], choice[0]
        return fixation, stop, choice

    def forward(self, value_indices, fixations, lengths):
        """回放注视历史，返回逐步注视分数、停止分数、终点选择分数和信念序列。"""
        beliefs = self.belief(value_indices, fixations, lengths)
        features = self.belief.features(beliefs, fixations, lengths)
        steps = torch.arange(beliefs.shape[1], device=beliefs.device)
        # 长度 T 对应 T 个下一眼目标和 T+1 个停止判断，二者的有效掩码相差终点一行。
        active_fixation = steps[:-1][None, :] < lengths[:, None]
        active_state = steps[None, :] <= lengths[:, None]
        fixation = self.fixation_head(features[:, :-1]).masked_fill(
            ~active_fixation[..., None], 0.0
        )
        stop = self.stop_logits(features).masked_fill(~active_state[..., None], 0.0)
        trial = torch.arange(features.shape[0], device=features.device)
        # 逐试次取自己的终点。零注视试次用中心观测后的状态。
        choice = self.choice_logits(features[trial, lengths])
        return fixation, stop, choice, beliefs


SCHEMA = "bayesian-dynamic-decision-node-choice-mlp-stop-v1"


def build_model_from_config(config: dict, geometry):
    """用任务几何计算观测距离，按配置构建参考模型和 γ 正则系数。"""
    if config["model"].get("kind") not in (None, 'categorical'):
        raise ValueError(f"Unsupported model kind: {config['model']['kind']}")
    belief = Belief(distances=geometry.distances, **config["model"]["belief"])
    return CategoricalModel(belief, gamma_lambda=config["training"]["gamma_lambda"])
