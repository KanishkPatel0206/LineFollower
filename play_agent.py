"""
play_agent.py

Watch a trained Q-learning agent drive the line-follower robot in a
real-time pygame window, on a freshly-generated (unseen) track.

Usage:
    python play_agent.py --qtable qtable.pkl
    python play_agent.py --manual          # WASD/arrow keys, for debugging physics

Press N to generate a new random track. Press ESC / close window to quit.
"""

import argparse
import pickle

import numpy as np
import pygame

from line_follower_env import LineFollowerEnv
from train_qlearning import discretize, N_BINS


def load_qtable(path):
    with open(path, "rb") as f:
        data = pickle.load(f)
    Q = data["Q"]
    n_bins = data.get("n_bins", N_BINS)
    return Q, n_bins


def greedy_action(Q, state, n_actions):
    if state not in Q:
        return 0  # unseen state -> just go forward
    return int(np.argmax(Q[state]))


def manual_action(keys):
    # WASD / arrows -> the 5 discrete actions
    if keys[pygame.K_LEFT] or keys[pygame.K_a]:
        return 2  # hard left
    if keys[pygame.K_RIGHT] or keys[pygame.K_d]:
        return 4  # hard right
    return 0  # forward


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--qtable", type=str, default=None)
    ap.add_argument("--manual", action="store_true")
    ap.add_argument("--n_sensors", type=int, default=5)
    ap.add_argument("--seed", type=int, default=None)
    args = ap.parse_args()

    env = LineFollowerEnv(n_sensors=args.n_sensors, max_steps=100000,
                           render_mode="human", seed=args.seed)

    Q = n_bins = None
    if not args.manual:
        if args.qtable is None:
            raise SystemExit("Provide --qtable path.pkl or use --manual")
        Q, n_bins = load_qtable(args.qtable)

    obs = env.reset()
    running = True
    ep_reward = 0.0

    while running:
        running = env.render()
        if not running:
            break

        keys = pygame.key.get_pressed()
        if keys[pygame.K_ESCAPE]:
            break
        if keys[pygame.K_n]:
            obs = env.reset(new_track=True)
            ep_reward = 0.0

        if args.manual:
            action = manual_action(keys)
        else:
            state = discretize(obs, n_bins)
            action = greedy_action(Q, state, env.N_ACTIONS)

        obs, reward, terminated, truncated, info = env.step(action)
        ep_reward += reward

        if terminated or truncated:
            print(f"Episode ended (reward={ep_reward:.1f}). Starting new track.")
            obs = env.reset(new_track=True)
            ep_reward = 0.0

    env.close()


if __name__ == "__main__":
    main()
