"""
line_follower_env.py

A lightweight, dependency-free (just pygame + numpy) simulation of a
differential-drive line-following robot, wrapped in a Gym-like RL API
(reset / step / render / close).

Designed so the observation model matches cheap real hardware:
    - N discrete/analog IR reflectance sensors mounted in a row on the
      front of the chassis, each returning a value in [0, 1] where
      1.0 = fully on the (dark) line, 0.0 = fully on background.
    - Two motors (left/right wheel), differential drive kinematics.

Because the state is just "a few sensor readings" and the action is
"two motor speeds", this sim-to-real gap is small: swap the pixel-based
sensor sampling for real analog IR readings (calibrated to 0..1) and
the same policy / Q-table should transfer with only threshold tuning.
"""

import math
import random
import numpy as np
import pygame


# --------------------------------------------------------------------------- #
# Track generation
# --------------------------------------------------------------------------- #

def _catmull_rom(points, samples_per_segment=20):
    """Smoothly interpolate a closed loop of control points."""
    pts = np.array(points, dtype=float)
    n = len(pts)
    out = []
    for i in range(n):
        p0 = pts[(i - 1) % n]
        p1 = pts[i % n]
        p2 = pts[(i + 1) % n]
        p3 = pts[(i + 2) % n]
        for t in np.linspace(0, 1, samples_per_segment, endpoint=False):
            t2, t3 = t * t, t * t * t
            x = 0.5 * ((2 * p1[0]) + (-p0[0] + p2[0]) * t +
                       (2 * p0[0] - 5 * p1[0] + 4 * p2[0] - p3[0]) * t2 +
                       (-p0[0] + 3 * p1[0] - 3 * p2[0] + p3[0]) * t3)
            y = 0.5 * ((2 * p1[1]) + (-p0[1] + p2[1]) * t +
                       (2 * p0[1] - 5 * p1[1] + 4 * p2[1] - p3[1]) * t2 +
                       (-p0[1] + 3 * p1[1] - 3 * p2[1] + p3[1]) * t3)
            out.append((x, y))
    return out


def generate_track(width, height, n_control_points=8, margin=90, rng=None):
    """Generate a random smooth closed-loop track as a list of (x, y) points."""
    rng = rng or random
    cx, cy = width / 2, height / 2
    rx, ry = width / 2 - margin, height / 2 - margin
    pts = []
    for i in range(n_control_points):
        ang = 2 * math.pi * i / n_control_points
        r_jitter = rng.uniform(0.55, 1.0)
        pts.append((cx + math.cos(ang) * rx * r_jitter,
                    cy + math.sin(ang) * ry * r_jitter))
    return _catmull_rom(pts, samples_per_segment=24)


# --------------------------------------------------------------------------- #
# Environment
# --------------------------------------------------------------------------- #

class LineFollowerEnv:
    """
    Observation: np.array of shape (n_sensors,), each in [0, 1]
                 (1.0 = fully on line).
    Action (discrete):
        0 = forward       (both wheels fast)
        1 = soft left
        2 = hard left
        3 = soft right
        4 = hard right
    Reward: encourages forward progress while centered on the line,
            penalizes losing the line, big penalty + episode end if
            the line is lost for too long.
    """

    ACTION_NAMES = ["forward", "soft_left", "hard_left", "soft_right", "hard_right"]
    N_ACTIONS = 5

    def __init__(self, width=900, height=600, n_sensors=5, sensor_span=44,
                 sensor_offset=22, sensor_radius=5, line_width=14,
                 max_speed=90.0, wheelbase=26.0, dt=1.0 / 30.0,
                 max_steps=1500, lost_line_grace=25, render_mode=None,
                 seed=None):
        self.width, self.height = width, height
        self.n_sensors = n_sensors
        self.sensor_span = sensor_span
        self.sensor_offset = sensor_offset
        self.sensor_radius = sensor_radius
        self.line_width = line_width
        self.max_speed = max_speed
        self.wheelbase = wheelbase
        self.dt = dt
        self.max_steps = max_steps
        self.lost_line_grace = lost_line_grace
        self.render_mode = render_mode

        self.rng = random.Random(seed)
        self._track_surface = None  # pygame.Surface holding the rendered line
        self._track_points = None
        self._screen = None
        self._clock = None

        # sensor lateral offsets, symmetric around 0
        if n_sensors == 1:
            self._sensor_offsets = [0.0]
        else:
            self._sensor_offsets = [
                -sensor_span / 2 + i * sensor_span / (n_sensors - 1)
                for i in range(n_sensors)
            ]

        self.reset()

    # ------------------------------------------------------------------- #
    def _build_track_surface(self):
        surf = pygame.Surface((self.width, self.height))
        surf.fill((255, 255, 255))
        pts = [(int(x), int(y)) for x, y in self._track_points]
        if len(pts) > 1:
            pygame.draw.lines(surf, (20, 20, 20), True, pts, self.line_width)
            for p in pts:
                pygame.draw.circle(surf, (20, 20, 20), p, self.line_width // 2)
        self._track_surface = surf
        self._track_array = pygame.surfarray.array3d(surf)  # (W, H, 3)

    def _sample_darkness(self, x, y, r):
        """Average darkness (0=white .. 1=black) in a small square around (x, y)."""
        x0, x1 = int(x - r), int(x + r)
        y0, y1 = int(y - r), int(y + r)
        x0c, x1c = max(0, x0), min(self.width, x1)
        y0c, y1c = max(0, y0), min(self.height, y1)
        if x1c <= x0c or y1c <= y0c:
            return 0.0  # off the playing field -> treated as background
        patch = self._track_array[x0c:x1c, y0c:y1c, :]
        brightness = patch.mean() / 255.0
        return float(1.0 - brightness)

    # ------------------------------------------------------------------- #
    def reset(self, new_track=True):
        if new_track or self._track_points is None:
            self._track_points = generate_track(self.width, self.height, rng=self.rng)
            self._build_track_surface()

        # Place robot at the first track point, heading toward the second.
        p0 = np.array(self._track_points[0])
        p1 = np.array(self._track_points[3])
        heading = math.atan2(p1[1] - p0[1], p1[0] - p0[0])

        self.x, self.y = float(p0[0]), float(p0[1])
        self.theta = heading
        self.steps = 0
        self.lost_line_steps = 0
        self._last_error = 0.0
        self._path_walked = [(self.x, self.y)]

        return self._get_obs()

    # ------------------------------------------------------------------- #
    def _sensor_positions(self):
        """World-space (x, y) of each sensor, mounted ahead of the robot."""
        fwd = np.array([math.cos(self.theta), math.sin(self.theta)])
        right = np.array([-math.sin(self.theta), math.cos(self.theta)])
        center = np.array([self.x, self.y]) + fwd * self.sensor_offset
        return [center + right * off for off in self._sensor_offsets]

    def _get_obs(self):
        obs = np.zeros(self.n_sensors, dtype=np.float32)
        for i, (sx, sy) in enumerate(self._sensor_positions()):
            obs[i] = self._sample_darkness(sx, sy, self.sensor_radius)
        return obs

    def _line_error(self, obs):
        """Weighted-centroid error in [-1, 1]; None if no sensor sees the line."""
        weights = np.array(self._sensor_offsets, dtype=np.float32)
        total = obs.sum()
        if total < 1e-3:
            return None
        centroid = float((obs * weights).sum() / total)
        max_off = max(abs(w) for w in self._sensor_offsets) or 1.0
        return centroid / max_off

    # ------------------------------------------------------------------- #
    def _action_to_wheel_speeds(self, action):
        fast, mid, slow = self.max_speed, self.max_speed * 0.55, self.max_speed * 0.05
        table = {
            0: (fast, fast),    # forward
            1: (mid, fast),     # soft left
            2: (slow, fast),    # hard left
            3: (fast, mid),     # soft right
            4: (fast, slow),    # hard right
        }
        return table[action]

    def step(self, action):
        assert 0 <= action < self.N_ACTIONS
        vl, vr = self._action_to_wheel_speeds(action)

        v = (vl + vr) / 2.0
        omega = (vr - vl) / self.wheelbase

        self.theta += omega * self.dt
        self.x += v * math.cos(self.theta) * self.dt
        self.y += v * math.sin(self.theta) * self.dt
        self._path_walked.append((self.x, self.y))

        self.steps += 1
        obs = self._get_obs()
        error = self._line_error(obs)

        out_of_bounds = not (0 <= self.x <= self.width and 0 <= self.y <= self.height)

        if error is None:
            self.lost_line_steps += 1
            reward = -1.0
            error_for_state = 1.0 if self._last_error >= 0 else -1.0
        else:
            self.lost_line_steps = 0
            self._last_error = error
            error_for_state = error
            forward_progress = v / self.max_speed
            centering = 1.0 - min(abs(error), 1.0)
            reward = forward_progress * centering - 0.02 * abs(omega)

        terminated = self.lost_line_steps > self.lost_line_grace or out_of_bounds
        if terminated:
            reward -= 5.0
        truncated = self.steps >= self.max_steps

        info = {"error": error_for_state, "lost_line": error is None}
        return obs, reward, terminated, truncated, info

    # ------------------------------------------------------------------- #
    def render(self):
        if self._screen is None:
            pygame.init()
            self._screen = pygame.display.set_mode((self.width, self.height))
            pygame.display.set_caption("Line Follower RL")
            self._clock = pygame.time.Clock()
            self._font = pygame.font.SysFont("consolas", 16)

        self._screen.blit(self._track_surface, (0, 0))

        if len(self._path_walked) > 1:
            pygame.draw.lines(self._screen, (120, 180, 255), False,
                               self._path_walked[-400:], 2)

        # robot body
        fwd = np.array([math.cos(self.theta), math.sin(self.theta)])
        right = np.array([-math.sin(self.theta), math.cos(self.theta)])
        center = np.array([self.x, self.y])
        body = [center + fwd * 14, center + right * 10 - fwd * 10,
                center - right * 10 - fwd * 10]
        pygame.draw.polygon(self._screen, (220, 60, 60), body)

        # sensors
        obs = self._get_obs()
        for (sx, sy), v in zip(self._sensor_positions(), obs):
            color = (30, 200, 30) if v > 0.5 else (150, 150, 150)
            pygame.draw.circle(self._screen, color, (int(sx), int(sy)), 4)

        hud = f"step {self.steps}  sensors {np.round(obs, 2).tolist()}"
        self._screen.blit(self._font.render(hud, True, (0, 0, 0)), (8, 8))

        pygame.display.flip()
        self._clock.tick(60)

        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                self.close()
                return False
        return True

    def close(self):
        if self._screen is not None:
            pygame.quit()
            self._screen = None
