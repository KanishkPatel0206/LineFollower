# Line Follower — Pygame RL Sim

A minimal, dependency-light (`pygame` + `numpy` only) simulator for a
differential-drive line-following robot, wrapped in a Gym-style RL API,
trained with tabular Q-learning.

Why tabular Q-learning instead of deep RL? The appeal of this task
is that it's **low-dimensional** — a handful of IR sensor
readings in, two wheel speeds out. Discretizing each sensor into 3 bins
(off / partial / on) gives a state space of at most `3^n_sensors` states
(243 for 5 sensors, but only ~50–60 are ever visited). That converges in
under a minute on a CPU and produces a Q-table small enough to print,
inspect, or hard-code as a lookup table on an Arduino — no ONNX export,
no neural net inference library on the microcontroller needed.

![The trained robot following a track it has not seen before](assets/demo.gif)

## Results

The included Q-table was tested on 50 new random tracks: **0 crashes in 50 runs**, each lasting the full 1,200 steps. To repeat it: `python eval_agent.py --qtable qtable.pkl --n_tracks 50`

## Files

| File | Purpose |
|---|---|
| `line_follower_env.py` | Track generation, robot physics, IR sensor model, `reset`/`step`/`render` env |
| `train_qlearning.py` | Trains the Q-table, saves to `.pkl` |
| `eval_agent.py` | Headless evaluation over many random unseen tracks (reward, crash rate) |
| `play_agent.py` | Real-time pygame visualization of a trained agent, or manual WASD control |

## Quickstart

```bash
pip install -r requirements.txt

# Train (≈1000 episodes, ~60-90s on CPU)
python train_qlearning.py --episodes 1000 --out qtable.pkl

# Headless eval on 50 fresh random tracks
python eval_agent.py --qtable qtable.pkl --n_tracks 50

# Watch it drive
python play_agent.py --qtable qtable.pkl
# Press N for a new random track, ESC to quit

# Sanity-check the physics yourself
python play_agent.py --manual
```

On a fresh training run you should see the agent go from losing the
line almost immediately (`avg_reward` deeply negative) to holding the
line for the full episode (`avg_reward` near the max attainable) within
a few hundred episodes, and a 0% crash rate on held-out tracks in eval.

## The model, and why the sim-to-real gap is small

**Observation.** `n_sensors` (default 5) IR sensors are mounted in a row
on the front of the chassis, `sensor_offset` px ahead of the robot
center, spanning `sensor_span` px side to side — exactly like a real IR
sensor bar (e.g. a TCRT5000 array or a QTR-8A reflectance sensor board).
Each sensor returns a float in `[0, 1]` (fraction "dark" under the
sensor footprint), matching an analog reflectance reading. If your real
sensors are digital (on/off), just threshold this value — the training
code already discretizes to 3 bins per sensor, so an even simpler 2-bin
(binary) version of the same state representation works directly.

**Action.** 5 discrete motor commands (forward / soft-left / hard-left /
soft-right / hard-right), each mapping to a `(left_speed, right_speed)`
pair. This mirrors a simple differential-drive controller: you don't
need continuous PWM control to line-follow well, a handful of speed
presets is enough, and it keeps the action space small enough for
tabular Q-learning.

**Physics.** Standard differential-drive kinematics
(`v = (v_l + v_r)/2`, `omega = (v_r - v_l)/wheelbase`), no slip model.
Real robots have wheel slip, motor deadband, and sensor noise the sim
doesn't — the usual sim-to-real gaps. Because the *policy* here only
depends on a coarse discretization of sensor readings (not exact pixel
values or exact physics), it's fairly robust to these mismatches. The
things worth tuning when moving to hardware:

1. **`sensor_offset` / `sensor_span`** — measure these on your actual
   chassis (distance from wheel axle to sensor bar, physical sensor
   spacing) and set them in the same units/scale you use for
   `wheelbase` and `max_speed`, so turning radius and lookahead "feel"
   the same as sim.
2. **Sensor thresholding** — calibrate your real sensors' white/black
   readings (most IR boards have a calibration routine) so "on line"
   corresponds to the same bin boundaries used in `discretize()`.
3. **Loop rate** — sim runs at `dt = 1/30s`; run your control loop on
   the microcontroller at a similar rate (30-50 Hz) so the same
   Q-table timing assumptions roughly hold.
4. **Porting the policy** — the trained Q-table is just a
   `dict[state_id] -> action`. On an Arduino this becomes a `switch`
   statement or a small lookup array indexed by
   `state = sum(bin_i * 3^i)`, with no floating-point matrix math
   required at inference time.

## Extending

- Swap `train_qlearning.py`'s tabular Q-table for a small MLP (e.g. a
  2-layer network in PyTorch/NumPy) if you want continuous sensor
  inputs without discretization — the env API doesn't change.
- Add sensor noise (`+= np.random.normal(0, sigma)`) and/or wheel-speed
  noise to `line_follower_env.py` during training to harden the policy
  before deploying to real hardware (domain randomization).
- Add intersections/branches to `generate_track()` if your real course
  has junctions the robot needs to navigate.
