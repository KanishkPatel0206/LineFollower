"""
eval_agent.py

Headless evaluation: run the greedy policy on N fresh random tracks and
report average reward, average episode length, and how often the robot
finishes a full lap without losing the line (crash rate) -- the kind of
sim metrics you'd want before flashing a policy to real hardware.

Usage:
    python eval_agent.py --qtable qtable.pkl --n_tracks 50
"""

import argparse
import pickle

import numpy as np

from line_follower_env import LineFollowerEnv
from train_qlearning import discretize, N_BINS


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--qtable", type=str, required=True)
    ap.add_argument("--n_tracks", type=int, default=50)
    ap.add_argument("--n_sensors", type=int, default=5)
    ap.add_argument("--max_steps", type=int, default=1200)
    args = ap.parse_args()

    with open(args.qtable, "rb") as f:
        data = pickle.load(f)
    Q, n_bins = data["Q"], data.get("n_bins", N_BINS)

    env = LineFollowerEnv(n_sensors=args.n_sensors, max_steps=args.max_steps)

    rewards, lengths, crashes = [], [], 0
    for i in range(args.n_tracks):
        obs = env.reset(new_track=True)
        ep_reward, steps, terminated, truncated = 0.0, 0, False, False
        while not (terminated or truncated):
            state = discretize(obs, n_bins)
            action = int(np.argmax(Q[state])) if state in Q else 0
            obs, reward, terminated, truncated, info = env.step(action)
            ep_reward += reward
            steps += 1
        rewards.append(ep_reward)
        lengths.append(steps)
        crashes += int(terminated)

    env.close()
    print(f"Tracks evaluated : {args.n_tracks}")
    print(f"Avg reward       : {np.mean(rewards):.1f} (+/- {np.std(rewards):.1f})")
    print(f"Avg episode len  : {np.mean(lengths):.1f} steps")
    print(f"Crash rate       : {crashes}/{args.n_tracks} "
          f"({100*crashes/args.n_tracks:.1f}%)")


if __name__ == "__main__":
    main()
