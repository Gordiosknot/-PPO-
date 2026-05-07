import torch
import numpy as np


class RolloutBuffer:
    """PPO Rollout 缓冲区（存储向量化环境的轨迹数据）"""
    
    def __init__(self, n_steps, num_envs, obs_dim):
        self.n_steps = n_steps
        self.num_envs = num_envs
        self.obs_dim = obs_dim
        
        # 预分配存储
        self.obs = torch.zeros(n_steps, num_envs, obs_dim)
        self.actions = torch.zeros(n_steps, num_envs, dtype=torch.long)
        self.log_probs = torch.zeros(n_steps, num_envs)
        self.rewards = torch.zeros(n_steps, num_envs)
        self.values = torch.zeros(n_steps, num_envs)
        self.dones = torch.zeros(n_steps, num_envs)
        self.truncateds = torch.zeros(n_steps, num_envs)
        
        # GAE 结果
        self.advantages = None
        self.returns = None
        
        self.ptr = 0  # 当前写入位置
    
    def store(self, obs, action, log_prob, reward, value, done, truncated):
        """存储一步数据（所有并行环境同时存储）"""
        self.obs[self.ptr] = obs
        self.actions[self.ptr] = action
        self.log_probs[self.ptr] = log_prob
        self.rewards[self.ptr] = reward
        self.values[self.ptr] = value
        self.dones[self.ptr] = done.float()
        self.truncateds[self.ptr] = truncated.float()
        self.ptr += 1
    
    def compute_gae_and_returns(self, gamma, gae_lambda, last_value=None):
        """计算 GAE 优势和 returns
        - last_value: 最后一步之后的状态价值（用于 bootstrap），None 则用 0
        """
        from utils import compute_gae
        
        if last_value is None:
            last_value = torch.zeros(self.num_envs)
        
        self.advantages, self.returns = compute_gae(
            self.rewards, self.values, self.dones,
            self.truncateds, gamma, gae_lambda,
            last_value
        )
        return self.advantages, self.returns
    
    def get_minibatches(self, batch_size):
        """生成 minibatch 迭代器（每批内独立归一化 advantage）
        
        Yields:
            dict with keys: obs, actions, log_probs, advantages, returns, values
        """
        # 展平 [n_steps, num_envs, ...] → [n_steps * num_envs, ...]
        total = self.n_steps * self.num_envs
        
        flat_data = {
            'obs': self.obs.reshape(total, self.obs_dim),
            'actions': self.actions.reshape(total),
            'log_probs': self.log_probs.reshape(total),
            'advantages': self.advantages.reshape(total, 1),
            'returns': self.returns.reshape(total, 1),
            'values': self.values.reshape(total),
        }
        
        # 随机打乱索引
        indices = torch.randperm(total)
        
        # 按 batch_size 分块
        for start in range(0, total, batch_size):
            end = min(start + batch_size, total)
            batch_idx = indices[start:end]
            
            mb = {k: v[batch_idx] for k, v in flat_data.items()}
            
            # ★ 关键：minibatch 级别归一化 advantage ★
            mb['advantages'] = (mb['advantages'] - mb['advantages'].mean()) / (mb['advantages'].std() + 1e-8)
            
            yield mb
    
    def reset(self):
        """重置缓冲区指针"""
        self.ptr = 0
