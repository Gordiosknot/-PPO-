# 单智能体 PPO 复现

> 从零手写实现 PPO (Proximal Policy Optimization) 强化学习算法，在 CartPole-v1 环境上训练并收敛。

## 📖 简介

本项目完全从零实现了 PPO 算法（不依赖 TorchRL、Stable-Baselines3 等高层 RL 库），包含：

- **Actor-Critic 神经网络**（共享特征提取 + 正交初始化）
- **GAE (Generalized Advantage Estimation)** 优势估计
- **PPO Clip 目标函数**（含 Value Loss Clipping）
- **向量化环境并行训练**（Gymnasium SyncVectorEnv）
- **TensorBoard 可视化**、**YAML 超参数配置**、**模型保存/加载**

训练环境为 [CartPole-v1](https://gymnasium.farama.org/environments/classic_control/cart_pole/)，目标是在 100 个评估 episode 中达到平均奖励 ≥ 475。

## 🔧 环境要求

- Python 3.8+
- PyTorch 2.0+
- Gymnasium 0.29+
- NumPy, PyYAML, TensorBoard

## 📦 安装

```bash
pip install -r requirements.txt
```

## 🚀 快速开始

### 训练

```bash
python scripts/train.py
```

训练过程会自动：
- 使用 4 个并行环境收集数据
- 在 TensorBoard 中记录训练曲线（`runs/` 目录）
- 每 10000 步保存 checkpoint 到 `checkpoints/`
- 训练结束后保存 `checkpoints/best.pt`（最高奖励）和 `checkpoints/final.pt`

查看 TensorBoard：
```bash
tensorboard --logdir runs
```

### 评估

```bash
# 评估最佳模型（100 个 episode）
python scripts/evaluate.py --checkpoint checkpoints/best.pt --episodes 100

# 带渲染的演示（5 个 episode）
python scripts/evaluate.py --checkpoint checkpoints/best.pt --episodes 5 --render true
```

## 📁 项目结构

```
├── config.yaml              # 超参数配置文件
├── requirements.txt         # Python 依赖
├── README.md                # 项目说明
├── src/
│   ├── __init__.py
│   ├── network.py           # Actor-Critic 网络定义
│   ├── buffer.py            # Rollout 缓冲区
│   ├── utils.py             # GAE 计算 & 工具函数
│   └── ppo.py               # PPO 核心算法
├── scripts/
│   ├── train.py             # 训练脚本
│   └── evaluate.py          # 评估/演示脚本
├── tests/
│   └── test_convergence.py  # 收敛性验证
├── checkpoints/             # 模型保存目录
└── runs/                    # TensorBoard 日志
```

## ⚙️ 超参数

| 参数 | 值 | 说明 |
|------|------|------|
| `gamma` | 0.99 | 折扣因子 |
| `gae_lambda` | 0.95 | GAE lambda |
| `clip_epsilon` | 0.2 | PPO clip 范围 |
| `n_steps` | 2048 | 每次 rollout 步数 |
| `batch_size` | 64 | Minibatch 大小 |
| `n_epochs` | 10 | 每批数据训练轮数 |
| `vf_coef` | 0.5 | 价值损失系数 |
| `ent_coef` | 0.0 | 熵正则系数 |
| `lr` | 3e-4 | 学习率 |
| `adam_eps` | 1e-5 | Adam ε（非 PyTorch 默认值!） |
| `max_grad_norm` | 0.5 | 梯度裁剪阈值 |
| `total_timesteps` | 50000 | 总训练步数 |
| `num_envs` | 4 | 并行环境数 |
| 隐藏层 | [64, 64] Tanh | 网络结构 |

> ⚠️ **重要**：`adam_eps=1e-5` 而非 PyTorch 默认的 `1e-8`。使用默认值会显著损害 PPO 的收敛性能（ICLR 2022 论文验证）。

## 🧠 算法说明

### PPO (Proximal Policy Optimization)

PPO 是一种策略梯度方法，核心思想是通过 **裁剪 (clipping)** 限制策略更新的幅度，避免过大的策略变化导致训练不稳定。

**PPO Clip 目标函数**：

```
L^CLIP(θ) = E[min(r_t(θ) · A_t, clip(r_t(θ), 1-ε, 1+ε) · A_t)]
```

其中 `r_t(θ) = π_θ(a_t|s_t) / π_θold(a_t|s_t)` 是新旧策略的概率比，`A_t` 是优势函数，`ε` 是裁剪范围。

### GAE (Generalized Advantage Estimation)

GAE 通过平衡偏差和方差来计算优势估计：

```
A_t^GAE = δ_t + (γλ)δ_{t+1} + (γλ)^2δ_{t+2} + ...
δ_t = r_t + γV(s_{t+1}) - V(s_t)
```

### 关键实现细节

本项目严格遵循 ICLR 2022 论文 ["The 37 Implementation Details of Proximal Policy Optimization"](https://iclr-blogposts.github.io/2022/blog/2022-03-25-ppo-implementation-details/) 中的建议，包括：

- 正交权重初始化
- Adam ε = 1e-5
- 全局梯度裁剪 (`max_grad_norm=0.5`)
- Minibatch 级别 advantage 归一化
- Value loss clipping
- 正确区分 `terminated` vs `truncated` 用于 GAE bootstrap

## 📊 结果

> 训练完成后，此处将补充训练曲线截图和评估结果。

## 📚 参考

- [PPO 原始论文](https://arxiv.org/abs/1707.06347) — Schulman et al., 2017
- [GAE 论文](https://arxiv.org/abs/1506.02438) — Schulman et al., 2016
- [37 Implementation Details of PPO](https://iclr-blogposts.github.io/2022/blog/2022-03-25-ppo-implementation-details/) — Huang et al., ICLR 2022
- [Stable-Baselines3 PPO](https://stable-baselines3.readthedocs.io/) — 参考超参数默认值
- [Gymnasium CartPole-v1](https://gymnasium.farama.org/environments/classic_control/cart_pole/)
