"""
train_qlearning.py

Trains a tabular Q-learning agent on LineFollowerEnv.

Why tabular Q-learning here (not a deep net)?
The whole point of this task is that it's LOW-DIMENSIONAL: a handful of
sensor readings -> one of a few motor commands. We discretize each
sensor to a few bins, which keeps the state space tiny (a few hundred
states) and lets the agent train to convergence in seconds on a CPU,
with a Q-table you can literally print out and read (or port to an
Arduino as a lookup table).

Usage:
    python train_qlearning.py --episodes 800 --out qtable.npy
"""

import argparse
import pickle
import time
from collections import defaultdict

import numpy as np

from line_follower_env import LineFollowerEnv


N_BINS = 3  # per-sensor discretization: off / partial / on


def discretize(obs, n_bins=N_BINS):
    """Map each continuous sensor reading in [0,1] to an integer bin, then
    pack the whole sensor vector into a single hashable state id."""
    bins = np.clip((obs * n_bins).astype(int), 0, n_bins - 1)
    state = 0
    for b in bins:
        state = state * n_bins + int(b)
    return state


def train(episodes=800, alpha=0.2, gamma=0.95, eps_start=1.0, eps_end=0.05,
          eps_decay_episodes=600, n_sensors=5, max_steps=1200, seed=0,
          new_track_every=1, log_every=25):
    env = LineFollowerEnv(n_sensors=n_sensors, max_steps=max_steps, seed=seed)
    n_actions = env.N_ACTIONS

    Q = defaultdict(lambda: np.zeros(n_actions, dtype=np.float32))

    rewards_history = []
    t0 = time.time()

    for ep in range(episodes):
        frac = min(1.0, ep / eps_decay_episodes)
        eps = eps_start + frac * (eps_end - eps_start)

        new_track = (ep % new_track_every == 0)
        obs = env.reset(new_track=new_track)
        state = discretize(obs)

        ep_reward = 0.0
        terminated = truncated = False

        while not (terminated or truncated):
            if np.random.rand() < eps:
                action = np.random.randint(n_actions)
            else:
                action = int(np.argmax(Q[state]))

            next_obs, reward, terminated, truncated, info = env.step(action)
            next_state = discretize(next_obs)

            best_next = np.max(Q[next_state])
            td_target = reward + (0.0 if terminated else gamma * best_next)
            Q[state][action] += alpha * (td_target - Q[state][action])

            state = next_state
            ep_reward += reward

        rewards_history.append(ep_reward)

        if (ep + 1) % log_every == 0:
            recent = np.mean(rewards_history[-log_every:])
            print(f"episode {ep+1:5d}/{episodes}  eps={eps:.3f}  "
                  f"avg_reward(last{log_every})={recent:7.2f}  "
                  f"states_seen={len(Q)}  elapsed={time.time()-t0:5.1f}s")

    env.close()
    return Q, rewards_history


def save_qtable(Q, path):
    plain = {k: v for k, v in Q.items()}
    with open(path, "wb") as f:
        pickle.dump({"Q": plain, "n_bins": N_BINS}, f)
    print(f"Saved Q-table ({len(plain)} states) to {path}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--episodes", type=int, default=800)
    ap.add_argument("--n_sensors", type=int, default=5)
    ap.add_argument("--max_steps", type=int, default=1200)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=str, default="qtable.pkl")
    args = ap.parse_args()

    np.random.seed(args.seed)
    Q, hist = train(episodes=args.episodes, n_sensors=args.n_sensors,
                     max_steps=args.max_steps, seed=args.seed)
    save_qtable(Q, args.out)
