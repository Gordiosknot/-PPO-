import torch
import torch.nn as nn
import torch.optim as optim
from torch.distributions import Categorical

from network import ActorCritic
from utils import explained_variance


class PPO:
    """PPO (Proximal Policy Optimization) 核心算法

    严格按照 ICLR 2022 "37 Implementation Details" 实现，
    涵盖所有 12 个常见陷阱的解决方案。
    """

    def __init__(self, config, obs_dim, act_dim):
        # ——— 网络 ———
        self.network = ActorCritic(
            obs_dim=obs_dim,
            act_dim=act_dim,
            hidden_sizes=config['hidden_sizes'],
            activation=config['activation'],
        )

        # ★★★ 关键 Pitfall #1：Adam eps=1e-5（非 PyTorch 默认 1e-8）★★★
        self.optimizer = optim.Adam(
            self.network.parameters(),
            lr=config['lr'],
            eps=config['adam_eps'],  # 必须为 1e-5
        )

        # ——— 超参数缓存 ———
        self.gamma = config['gamma']
        self.gae_lambda = config['gae_lambda']
        self.clip_epsilon = config['clip_epsilon']
        self.n_epochs = config['n_epochs']
        self.vf_coef = config['vf_coef']
        self.ent_coef = config['ent_coef']
        self.max_grad_norm = config['max_grad_norm']
        self.batch_size = config['batch_size']

    def select_action(self, obs):
        """选择动作（训练时采样）

        Args:
            obs: numpy array [num_envs, obs_dim] 或 [obs_dim]

        Returns:
            action:  离散动作索引 [num_envs] 或 []
            log_prob: 对数概率 [num_envs] 或 []
            value:   状态价值 [num_envs, 1] 或 [1, 1]
        """
        obs = torch.FloatTensor(obs)
        action_logits, value = self.network(obs)
        dist = Categorical(logits=action_logits)
        action = dist.sample()
        log_prob = dist.log_prob(action)
        return action, log_prob, value

    def update(self, rollout_buffer):
        """PPO 核心更新：对收集的 rollout 数据执行多轮 SGD 更新

        Args:
            rollout_buffer: RolloutBuffer 实例（已调用 compute_gae_and_returns）

        Returns:
            dict: {'policy_loss': float, 'value_loss': float,
                   'entropy': float, 'total_loss': float}
        """
        total_policy_loss = 0.0
        total_value_loss = 0.0
        total_entropy = 0.0
        n_updates = 0

        self.network.train()

        # Pitfall #11：多轮 epoch 更新（同一批数据重复使用）
        for _ in range(self.n_epochs):
            # Pitfall #12：shuffle + partition 由 buffer.get_minibatches 处理
            for mb in rollout_buffer.get_minibatches(self.batch_size):
                # ——— 1. 重新计算当前策略下的输出 ———
                obs = mb['obs']
                action_logits, values_new = self.network(obs)
                values_new = values_new.squeeze(-1)  # [B, 1] → [B]

                # ——— 2. 计算新策略下所选动作的 log_prob ———
                dist = Categorical(logits=action_logits)
                log_probs_new = dist.log_prob(mb['actions'])

                # ——— 3. 计算 ratio ★ Pitfall #2 ———
                #  必须用 buffer 中存储的 log_prob_old，
                #  不能从当前网络重新计算 (log_prob_old)
                log_probs_old = mb['log_probs']
                ratio = torch.exp(log_probs_new - log_probs_old)

                # ——— 4. PPO Clip 损失（离散动作版本）———
                # Pitfall #4：min(ratio*A, clip(ratio)*A) NOT clip(ratio*A)
                advantages = mb['advantages'].squeeze(-1)  # [B, 1] → [B]

                surr1 = ratio * advantages
                surr2 = torch.clamp(
                    ratio, 1.0 - self.clip_epsilon, 1.0 + self.clip_epsilon
                ) * advantages

                # ★ Pitfall #3：负号 — PyTorch 最小化 → 取 -mean(min(...))
                policy_loss = -torch.min(surr1, surr2).mean()

                # ——— 5. Value 损失（含 clipping）★ Pitfall #8 ———
                values_old = mb['values']                    # [B]
                returns = mb['returns'].squeeze(-1)          # [B, 1] → [B]

                # v_clipped = v_old + clip(v_new - v_old, -ε, +ε)
                v_clipped = values_old + torch.clamp(
                    values_new - values_old,
                    -self.clip_epsilon,
                    self.clip_epsilon,
                )

                # max((v_new - R)^2, (v_clipped - R)^2) * 0.5
                v_loss_unclipped = (values_new - returns) ** 2
                v_loss_clipped = (v_clipped - returns) ** 2
                value_loss = 0.5 * torch.max(
                    v_loss_unclipped, v_loss_clipped
                ).mean()

                # ——— 6. 熵奖励（鼓励探索）———
                entropy = dist.entropy().mean()

                # ——— 7. 总损失 ★ Pitfall #10：熵项必须减去 ———
                loss = (
                    policy_loss
                    + self.vf_coef * value_loss
                    - self.ent_coef * entropy
                )

                # ——— 8. 反向传播 ———
                self.optimizer.zero_grad()
                loss.backward()

                # ——— 9. ★ Pitfall #9：全局梯度裁剪 ———
                nn.utils.clip_grad_norm_(
                    self.network.parameters(), self.max_grad_norm
                )

                self.optimizer.step()

                # 累积统计
                total_policy_loss += policy_loss.item()
                total_value_loss += value_loss.item()
                total_entropy += entropy.item()
                n_updates += 1

        # 返回平均损失
        return {
            'policy_loss': total_policy_loss / n_updates,
            'value_loss': total_value_loss / n_updates,
            'entropy': total_entropy / n_updates,
            'total_loss': (total_policy_loss + total_value_loss + total_entropy)
            / n_updates,
        }

    def save(self, path):
        """保存模型 state_dict"""
        torch.save(self.network.state_dict(), path)

    def load(self, path):
        """加载模型 state_dict"""
        self.network.load_state_dict(
            torch.load(path, map_location='cpu', weights_only=True)
        )
        self.network.eval()
