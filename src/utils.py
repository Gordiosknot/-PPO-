import torch


def compute_gae(rewards, values, dones, truncateds, gamma, gae_lambda, last_value=None):
    """计算 Generalized Advantage Estimation（反向迭代）
    
    Args:
        rewards:   [n_steps, num_envs]  每步奖励
        values:    [n_steps, num_envs]  状态价值估计
        dones:     [n_steps, num_envs]  True = 环境终止（如 pole 倒下）
        truncateds:[n_steps, num_envs]  True = 步数截断（达到 max_steps）
        gamma:     折扣因子
        gae_lambda:GAE lambda 参数
        last_value: [num_envs] 最后一步之后的状态价值（bootstrap 用），None 则用 0
    
    Returns:
        advantages: [n_steps, num_envs]  GAE 优势估计
        returns:    [n_steps, num_envs]  目标价值 = advantage + value
    """
    n_steps, num_envs = rewards.shape
    
    if last_value is None:
        last_value = torch.zeros(num_envs)
    
    advantages = torch.zeros_like(rewards)
    
    # ★ 反向迭代（从最后一步向前）★
    last_advantage = 0.0
    for t in reversed(range(n_steps)):
        if t == n_steps - 1:
            next_value = last_value
            # 最后一步：done 或 truncated 都不影响 next_value（已经用 last_value）
            next_non_terminal = 1.0 - dones[t].float()
        else:
            next_value = values[t + 1]
            # ★ 关键区分：done（真实终止）→ 停止 bootstrap；truncated（截断）→ 继续 bootstrap ★
            # truncated 不是真实终止，所以 (1 - truncated) = 0 但我们用 dones 来控制
            next_non_terminal = 1.0 - dones[t].float()
        
        # TD 误差: δ_t = r_t + γ * V(s_{t+1}) * (1 - done_t) - V(s_t)
        delta = rewards[t] + gamma * next_value * next_non_terminal - values[t]
        
        # GAE: A_t = δ_t + γ * λ * (1 - done_t) * A_{t+1}
        advantages[t] = delta + gamma * gae_lambda * next_non_terminal * last_advantage
        last_advantage = advantages[t]
    
    # Returns = advantage + value
    returns = advantages + values
    
    return advantages, returns


def normalize_advantages(advantages):
    """归一化优势: (x - mean) / (std + eps)"""
    return (advantages - advantages.mean()) / (advantages.std() + 1e-8)


def explained_variance(y_pred, y_true):
    """计算解释方差（衡量价值函数拟合质量）
    
    explained_variance = 1 - Var(y_true - y_pred) / Var(y_true)
    值越接近 1 表示拟合越好，负值表示比预测均值还差
    """
    var_residual = torch.var(y_true - y_pred)
    var_true = torch.var(y_true)
    if var_true < 1e-8:
        return torch.tensor(0.0)
    return 1.0 - var_residual / var_true
