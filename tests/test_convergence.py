#!/usr/bin/env python
"""收敛性验证测试 —— 验证 PPO 模型在 CartPole-v1 上达到 solved 标准"""

import sys
import os
import argparse
import yaml
import numpy as np
import torch
import gymnasium as gym

# 添加 src 到路径
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

from ppo import PPO


def parse_args():
    parser = argparse.ArgumentParser(description='PPO 收敛性验证')
    parser.add_argument('--config', type=str, default='../config.yaml', help='配置文件路径')
    parser.add_argument('--checkpoint', type=str, default='../checkpoints/best.pt', help='模型路径')
    parser.add_argument('--episodes', type=int, default=100, help='评估 episode 数')
    parser.add_argument('--threshold', type=float, default=475.0, help='达标阈值 (CartPole-v1: 475)')
    return parser.parse_args()


def main():
    args = parse_args()
    
    # 解析路径（相对于 tests/ 目录）
    script_dir = os.path.dirname(os.path.abspath(__file__))
    config_path = os.path.join(script_dir, args.config)
    checkpoint_path = os.path.join(script_dir, args.checkpoint)
    
    # 加载配置
    if not os.path.exists(config_path):
        print(f'ERROR: Config not found: {config_path}')
        sys.exit(1)
    
    with open(config_path, 'r', encoding='utf-8') as f:
        config = yaml.safe_load(f)
    
    # 检查模型
    if not os.path.exists(checkpoint_path):
        print(f'ERROR: Checkpoint not found: {checkpoint_path}')
        print('Please run training first: python scripts/train.py')
        sys.exit(1)
    
    print(f'Testing model: {checkpoint_path}')
    print(f'Solved threshold: {args.threshold} (mean reward over {args.episodes} episodes)')
    print('-' * 60)
    
    # 创建环境（无渲染）
    env = gym.make(config['env_name'], render_mode=None)
    obs_dim = env.observation_space.shape[0]
    act_dim = env.action_space.n
    
    # 加载模型
    ppo = PPO(config, obs_dim=obs_dim, act_dim=act_dim)
    ppo.load(checkpoint_path)
    
    # 评估
    episode_rewards = []
    seed = 42
    
    for ep in range(args.episodes):
        obs, _ = env.reset(seed=seed + ep)
        ep_reward = 0.0
        done = False
        
        while not done:
            obs_tensor = torch.FloatTensor(obs).unsqueeze(0)
            with torch.no_grad():
                action_logits, _ = ppo.network(obs_tensor)
                action = torch.argmax(action_logits, dim=-1).item()
            
            obs, reward, terminated, truncated, _ = env.step(action)
            ep_reward += reward
            done = terminated or truncated
        
        episode_rewards.append(ep_reward)
    
    env.close()
    
    # 统计
    rewards = np.array(episode_rewards)
    mean_reward = np.mean(rewards)
    std_reward = np.std(rewards)
    min_reward = np.min(rewards)
    max_reward = np.max(rewards)
    
    print(f'\nCONVERGENCE TEST RESULTS')
    print(f'Episodes tested:  {args.episodes}')
    print(f'Mean Reward:      {mean_reward:.2f}')
    print(f'Std Reward:       {std_reward:.2f}')
    print(f'Min Reward:       {min_reward:.1f}')
    print(f'Max Reward:       {max_reward:.1f}')
    print(f'Threshold:        {args.threshold}')
    print('-' * 60)
    
    if mean_reward >= args.threshold:
        print(f'PASS: Model SOLVED (mean {mean_reward:.2f} >= {args.threshold})')
        sys.exit(0)
    else:
        print(f'FAIL: Model NOT SOLVED (mean {mean_reward:.2f} < {args.threshold})')
        print(f'\nReward distribution:')
        print(f'  >= 500: {np.sum(rewards >= 500)} episodes')
        print(f'  400-499: {np.sum((rewards >= 400) & (rewards < 500))} episodes')
        print(f'  200-399: {np.sum((rewards >= 200) & (rewards < 400))} episodes')
        print(f'  < 200:   {np.sum(rewards < 200)} episodes')
        sys.exit(1)


if __name__ == '__main__':
    main()
