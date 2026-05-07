#!/usr/bin/env python
"""PPO 训练脚本 —— 单智能体 CartPole-v1"""

import sys
import os
import argparse
import yaml
import numpy as np
import torch
import gymnasium as gym
from torch.utils.tensorboard import SummaryWriter

# 添加 src 到路径
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

from ppo import PPO
from buffer import RolloutBuffer


def parse_args():
    parser = argparse.ArgumentParser(description='PPO 训练脚本')
    parser.add_argument('--config', type=str, default='config.yaml', help='配置文件路径')
    parser.add_argument('--total-timesteps', type=int, default=None, help='覆盖总训练步数')
    parser.add_argument('--seed', type=int, default=None, help='覆盖随机种子')
    return parser.parse_args()


def main():
    args = parse_args()

    # 加载配置
    config_path = args.config
    if not os.path.isabs(config_path):
        config_path = os.path.join(os.path.dirname(__file__), '..', config_path)

    with open(config_path, 'r', encoding='utf-8') as f:
        config = yaml.safe_load(f)

    # 命令行覆盖
    if args.total_timesteps is not None:
        config['total_timesteps'] = args.total_timesteps
    if args.seed is not None:
        config['seed'] = args.seed

    # 随机种子
    torch.manual_seed(config['seed'])
    np.random.seed(config['seed'])

    # 创建环境
    envs = gym.make_vec(
        config['env_name'],
        num_envs=config['num_envs'],
        vectorization_mode='sync'
    )

    # 获取环境信息
    obs_dim = envs.single_observation_space.shape[0]
    act_dim = envs.single_action_space.n

    # 创建 PPO agent
    ppo = PPO(config, obs_dim=obs_dim, act_dim=act_dim)

    # 创建 Rollout 缓冲区
    buffer = RolloutBuffer(config['n_steps'], config['num_envs'], obs_dim)

    # TensorBoard
    writer = SummaryWriter(log_dir=config['log_dir'])

    # 确保 checkpoint 目录存在
    os.makedirs(config['checkpoint_dir'], exist_ok=True)

    # 训练循环
    total_timesteps = config['total_timesteps']
    n_steps = config['n_steps']
    num_envs = config['num_envs']
    save_interval = config['save_interval']

    global_step = 0
    iteration = 0
    best_mean_reward = -float('inf')

    # 初始化环境
    obs, _ = envs.reset(seed=config['seed'])

    print(f'Training PPO on {config["env_name"]}')
    print(f'Total timesteps: {total_timesteps}, n_steps: {n_steps}, num_envs: {num_envs}')
    print(f'Obs dim: {obs_dim}, Act dim: {act_dim}')
    print('-' * 60)

    while global_step < total_timesteps:
        iteration += 1
        buffer.reset()

        # 收集 rollout 数据
        episode_rewards = []
        episode_lengths = []
        current_ep_reward = np.zeros(num_envs)
        current_ep_length = np.zeros(num_envs, dtype=np.int32)

        for step in range(n_steps):
            # 选择动作
            with torch.no_grad():
                action, log_prob, value = ppo.select_action(obs)

            # 环境交互
            next_obs, reward, terminated, truncated, _ = envs.step(action.numpy())

            # 存储数据
            buffer.store(
                torch.FloatTensor(obs),
                action,
                log_prob,
                torch.FloatTensor(reward),
                value.squeeze(-1),
                torch.FloatTensor(terminated),
                torch.FloatTensor(truncated)
            )

            # 更新 episode 统计
            current_ep_reward += reward
            current_ep_length += 1

            # 检查 episode 结束
            done = np.logical_or(terminated, truncated)
            for i in range(num_envs):
                if done[i]:
                    episode_rewards.append(current_ep_reward[i])
                    episode_lengths.append(current_ep_length[i])
                    current_ep_reward[i] = 0.0
                    current_ep_length[i] = 0

            obs = next_obs
            global_step += num_envs

        # 计算最后状态的 value（用于 GAE bootstrap）
        with torch.no_grad():
            _, _, last_value = ppo.select_action(obs)
            last_value = last_value.squeeze(-1)

        # 计算 GAE
        buffer.compute_gae_and_returns(
            gamma=config['gamma'],
            gae_lambda=config['gae_lambda'],
            last_value=last_value
        )

        # PPO 更新
        losses = ppo.update(buffer)

        # 记录日志
        mean_reward = np.mean(episode_rewards) if episode_rewards else 0.0

        writer.add_scalar('train/mean_reward', mean_reward, global_step)
        writer.add_scalar('train/policy_loss', losses['policy_loss'], global_step)
        writer.add_scalar('train/value_loss', losses['value_loss'], global_step)
        writer.add_scalar('train/entropy', losses['entropy'], global_step)
        writer.add_scalar('train/total_loss', losses['total_loss'], global_step)

        print(f'Iter {iteration:4d} | Steps {global_step:7d} | '
              f'Mean Reward {mean_reward:7.2f} | '
              f'Policy Loss {losses["policy_loss"]:6.4f} | '
              f'Value Loss {losses["value_loss"]:6.2f} | '
              f'Entropy {losses["entropy"]:5.4f}')

        # 保存 checkpoint
        if global_step % save_interval == 0:
            ckpt_path = os.path.join(config['checkpoint_dir'], f'step_{global_step}.pt')
            ppo.save(ckpt_path)
            print(f'  -> Checkpoint saved: {ckpt_path}')

        # 更新最佳模型
        if mean_reward > best_mean_reward:
            best_mean_reward = mean_reward
            best_path = os.path.join(config['checkpoint_dir'], 'best.pt')
            ppo.save(best_path)
            print(f'  -> Best model updated! Mean reward: {best_mean_reward:.2f}')

    # 保存最终模型
    final_path = os.path.join(config['checkpoint_dir'], 'final.pt')
    ppo.save(final_path)
    print(f'\nFinal model saved: {final_path}')
    print(f'Best mean reward: {best_mean_reward:.2f}')

    writer.close()
    envs.close()
    print('Training complete!')


if __name__ == '__main__':
    main()
