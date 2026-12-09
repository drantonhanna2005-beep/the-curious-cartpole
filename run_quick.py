import sys, json, time
sys.stdout.reconfigure(encoding='utf-8')
import gymnasium as gym
import numpy as np
from train_dqn import train_dqn, save_model, load_model

EPISODES = int(sys.argv[1]) if len(sys.argv) > 1 else 100
SEED = int(sys.argv[2]) if len(sys.argv) > 2 else 42
OUT = sys.argv[3] if len(sys.argv) > 3 else 'artifacts/quick'

env = gym.make('CartPole-v1')
res = train_dqn(env, episodes=EPISODES, seed=SEED, checkpoint_path=f'{OUT}/best.pth', val_interval=25, verbose=True)
env.close()

st = res['test_stats']
print('\nRESULT')
print('episodes', EPISODES, 'seed', SEED, 'time', round(res['train_time_sec'], 1), 's')
print('best_episode', res['best_episode'], 'best_val', res['best_val_reward'])
print('test mean %.2f std %.2f min %.0f max %.0f solved=%s' % (st['mean'], st['std'], st['min'], st['max'], st['solved']))
print('500-step episodes', sum(1 for r in st['rewards'] if r >= 500), '/', len(st['rewards']))
print('last 20 train mean', np.mean(res['training_rewards'][-20:]))
