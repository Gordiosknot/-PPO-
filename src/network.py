import torch
import torch.nn as nn
import numpy as np
from torch.distributions import Categorical


class ActorCritic(nn.Module):
    """Actor-Critic 共享特征提取网络（PPO 离散动作空间）"""

    def __init__(self, obs_dim, act_dim, hidden_sizes=[64, 64], activation="Tanh"):
        super().__init__()

        # 构建隐藏层
        act_fn = getattr(nn, activation)
        layers = []
        in_dim = obs_dim
        for h in hidden_sizes:
            layers.append(nn.Linear(in_dim, h))
            layers.append(act_fn())
            in_dim = h
        self.shared = nn.Sequential(*layers)

        # 输出头
        self.actor_head = nn.Linear(in_dim, act_dim)   # 动作 logits
        self.critic_head = nn.Linear(in_dim, 1)         # 状态价值

        # 正交初始化
        self._init_weights()

    def _init_weights(self):
        """正交权重初始化（ICLR 2022 推荐）"""
        for module in self.modules():
            if isinstance(module, nn.Linear):
                # 隐藏层 gain = sqrt(2)
                if module in [self.actor_head, self.critic_head]:
                    # 判断是 actor 还是 critic 头
                    if module == self.actor_head:
                        nn.init.orthogonal_(module.weight, gain=0.01)
                    else:
                        nn.init.orthogonal_(module.weight, gain=1.0)
                else:
                    nn.init.orthogonal_(module.weight, gain=np.sqrt(2))
                nn.init.constant_(module.bias, 0.0)

    def forward(self, obs):
        """前向传播：返回 (action_logits, value)"""
        features = self.shared(obs)
        action_logits = self.actor_head(features)
        value = self.critic_head(features)
        return action_logits, value

    def get_action(self, obs):
        """采样动作：返回 (action, log_prob)
        - action: 离散动作索引 [batch_size]
        - log_prob: 对应动作的对数概率 [batch_size]
        """
        action_logits, value = self.forward(obs)
        dist = Categorical(logits=action_logits)
        action = dist.sample()
        log_prob = dist.log_prob(action)
        return action, log_prob
