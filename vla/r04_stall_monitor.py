"""Approved R04 v2 stall predicate, using only timestamps and arm encoders."""
from collections import deque

import numpy as np


class StallMonitor:
    def __init__(self, start_time, initial_q, *, error_rad=.02, after_s=.2,
                 window_s=.1, movement_rad=.001):
        self.start_time = float(start_time)
        self.error_rad, self.after_s = error_rad, after_s
        self.window_s, self.movement_rad = window_s, movement_rad
        self.history = deque([(float(start_time), np.asarray(initial_q).copy())])

    def observe(self, time_s, actual_q, desired_q):
        actual_q, desired_q = np.asarray(actual_q), np.asarray(desired_q)
        if (actual_q.shape != (6,) or desired_q.shape != (6,) or
                not np.isfinite(actual_q).all() or not np.isfinite(desired_q).all()):
            raise ValueError('Expected finite six-joint encoder/command vectors')
        if time_s <= self.history[-1][0]:
            raise ValueError('Nonincreasing encoder timestamp')
        self.history.append((float(time_s), actual_q.copy()))
        while len(self.history) > 1 and self.history[1][0] <= time_s-self.window_s+1e-10:
            self.history.popleft()
        window_start, before = self.history[0]
        residual = float(np.max(np.abs(desired_q-actual_q)))
        movement = float(np.max(np.abs(actual_q-before)))
        full_window = time_s-window_start >= self.window_s-1e-9
        stalled = bool(time_s-self.start_time > self.after_s and full_window and
                       residual > self.error_rad and movement < self.movement_rad)
        return dict(stalled=stalled, error_rad=residual, window_movement_rad=movement,
                    window_start_s=window_start, window_start_q_rad=before.tolist())
