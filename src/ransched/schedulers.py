"""Classic downlink schedulers (baselines).

All schedulers map a SchedState to a user index. Users without data are never
chosen (unless nobody has data, then user 0 gets an idle slot).

    Round robin   : cycle through users with data; channel-blind, delay-blind.
    Max C/I       : argmax r_i            -> maximises sum throughput, unfair.
    Proportional  : argmax r_i / R_i      -> greedy gradient step on sum_i log R_i.
    M-LWDF        : argmax a_i W_i r_i/R_i for deadline users, r_i/R_i for
                    full-buffer users; a_i = -log(delta)/T (Andrews et al. 2001).
                    Max-weight (Lyapunov-drift) policy on the delays:
                    throughput-optimal, but not deadline-optimal.
"""

from __future__ import annotations

import numpy as np

from .env import SchedState


def _masked_argmax(metric: np.ndarray, has_data: np.ndarray) -> int:
    if not has_data.any():
        return 0
    m = np.where(has_data, metric, -np.inf)
    return int(np.argmax(m))


class RoundRobin:
    name = "RR"

    def __init__(self):
        self.last = -1

    def reset(self):
        self.last = -1

    def __call__(self, s: SchedState) -> int:
        n = len(s.has_data)
        for j in range(1, n + 1):
            i = (self.last + j) % n
            if s.has_data[i]:
                self.last = i
                return i
        return 0


class MaxCI:
    name = "MaxCI"

    def reset(self):
        pass

    def __call__(self, s: SchedState) -> int:
        return _masked_argmax(s.reported_rate, s.has_data)


class ProportionalFair:
    name = "PF"

    def reset(self):
        pass

    def __call__(self, s: SchedState) -> int:
        return _masked_argmax(s.reported_rate / s.avg_tput, s.has_data)


class MLWDF:
    name = "M-LWDF"

    def __init__(self, delta: float = 0.01):
        self.delta = delta   # target deadline-violation probability

    def reset(self):
        pass

    def __call__(self, s: SchedState) -> int:
        a = -np.log(self.delta) / s.deadline
        # HOL delay counts the slot itself: a packet that just arrived has W = 0,
        # use W + 1 so fresh packets still get weight.
        weight = np.where(s.full_buffer, 1.0, a * (s.hol_delay + 1.0))
        return _masked_argmax(weight * s.reported_rate / s.avg_tput, s.has_data)


ALL_BASELINES = [RoundRobin, MaxCI, ProportionalFair, MLWDF]
