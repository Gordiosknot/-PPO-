#!/usr/bin/env python
"""PPO 评估/演示脚本 —— 加载训练好的模型并评估性能"""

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
    parser = argparse.ArgumentParser(description='PPO 模型评估')
    parser.add_argument('--config', type=str, default='config.yaml', help='配置文件路径')
    parser.add_argument('--checkpoint', type=str, default='checkpoints/best.pt', help='模型路径')
    parser.add_argument('--episodes', type=int, default=100, help='评估 episode 数')
    parser.add_argument('--render', type=str, default='false', help='是否渲染 (true/false)')
    parser.add_argument('--seed', type=int, default=42, help='随机种子')
    return parser.parse_args()


def main():
    args = parse_args()
    
    # 加载配置
    with open(args.config, 'r', encoding='utf-8') as f:
        config = yaml.safe_load(f)
    
    # 覆盖 seed
    config['seed'] = args.seed
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    
    # 检查模型文件
    if not os.path.exists(args.checkpoint):
        print(f'ERROR: Checkpoint not found: {args.checkpoint}')
        sys.exit(1)
    
    # 创建环境
    render_mode = 'human' if args.render.lower() == 'true' else None
    try:
        env = gym.make(config['env_name'], render_mode=render_mode)
    except Exception:
        print(f'Warning: render_mode={render_mode} not supported, using None')
        env = gym.make(config['env_name'], render_mode=None)
    
    obs_dim = env.observation_space.shape[0]
    act_dim = env.action_space.n
    
    # 创建 PPO agent 并加载模型
    ppo = PPO(config, obs_dim=obs_dim, act_dim=act_dim)
    ppo.load(args.checkpoint)
    
    # 评估循环
    SOLVED_THRESHOLD = 475  # CartPole-v1
    episode_rewards = []
    
    print(f'Evaluating model: {args.checkpoint}')
    print(f'Environment: {config["env_name"]}')
    print(f'Episodes: {args.episodes}')
    print(f'Solved threshold: {SOLVED_THRESHOLD}')
    print('-' * 60)
    
    for ep in range(args.episodes):
        obs, _ = env.reset(seed=args.seed + ep)
        ep_reward = 0.0
        done = False
        
        while not done:
            # 关键：评估时使用确定性 argmax，不采样
            obs_tensor = torch.FloatTensor(obs).unsqueeze(0)  # [1, obs_dim]
            with torch.no_grad():
                action_logits, _ = ppo.network(obs_tensor)
                action = torch.argmax(action_logits, dim=-1).item()
            
            obs, reward, terminated, truncated, _ = env.step(action)
            ep_reward += reward
            done = terminated or truncated
        
        episode_rewards.append(ep_reward)
        
        if args.render.lower() != 'true':
            if (ep + 1) % 10 == 0 or ep == 0:
                print(f'Episode {ep+1:3d}/{args.episodes} | Reward: {ep_reward:6.1f}')
    
    env.close()
    
    # 统计
    rewards = np.array(episode_rewards)
    mean_reward = np.mean(rewards)
    std_reward = np.std(rewards)
    min_reward = np.min(rewards)
    max_reward = np.max(rewards)
    
    print('\n' + '=' * 60)
    print('EVALUATION RESULTS')
    print('=' * 60)
    print(f'Episodes:     {args.episodes}')
    print(f'Mean Reward:  {mean_reward:.2f}')
    print(f'Std Reward:   {std_reward:.2f}')
    print(f'Min Reward:   {min_reward:.1f}')
    print(f'Max Reward:   {max_reward:.1f}')
    print('-' * 60)
    
    if mean_reward >= SOLVED_THRESHOLD:
        print(f'RESULT: SOLVED (mean {mean_reward:.2f} >= {SOLVED_THRESHOLD})')
    else:
        print(f'RESULT: NOT SOLVED (mean {mean_reward:.2f} < {SOLVED_THRESHOLD})')
    
    print('=' * 60)


if __name__ == '__main__':
    main()
