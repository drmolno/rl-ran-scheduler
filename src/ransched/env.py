"""Single-cell downlink scheduling as a Gymnasium environment.

One slot (TTI, 1 ms) per step. Each slot the scheduler gives the single
resource to one user (action = user index).

Order of events within step(t):
    1. Scheduler acts on the observation of slot t (delayed CQI, queues, HOL
       delay, average throughput).
    2. Link adaptation: rate chosen from the *reported* SNR plus an OLLA
       back-off. If it exceeds what the actual SNR supports, the block fails
       and nothing is delivered (no HARQ retransmission in v1).
    3. Buffer of the scheduled user is served; PF averages R_i are updated.
    4. Channel evolves to t+1; new packets arrive; expired packets are dropped.
    5. Reward for the transition is returned with the observation of t+1.

Reward (per slot)
-----------------
    r_t = sum_{i in full-buffer} log( R_i(t+1) / R_i(0) )
          - drop_penalty * (# deadline packets dropped in this slot)

The return divided by the episode length is the time-averaged proportional-
fair utility of the full-buffer (elastic) users minus drop_penalty times the
drop rate of the deadline (inelastic) users. The deadline users carry no
throughput utility of their own: they only have to be served on time.
drop_penalty is the exchange rate between the two terms and a modelling
choice; we sweep it to trace a throughput/miss trade-off curve.
Dividing by R_i(0) (a fair share at mean SNR) only shifts the reward by a
constant, which keeps values near 0 and does not change the optimal policy.

Design note: a first version rewarded the *increment*
(1/eps) * [log R_i(t+1) - log R_i(t)]. That telescopes: summed over an
episode only log R_i(T) - log R_i(0) survives, so throughput mattered only
at the end of the episode while drops counted in every slot, and the large
per-step increments were noise that hid the delayed drop signal.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import gymnasium as gym
import numpy as np

from .channel import FadingChannel, doppler_hz, spectral_efficiency
from .traffic import UserBuffer


@dataclass
class CellConfig:
    # Users: mean SNR (path loss) and traffic class.
    mean_snr_db: tuple = (20.0, 10.0, 0.0, 17.0, 7.0, -3.0)
    full_buffer: tuple = (True, True, True, False, False, False)

    # Radio
    bandwidth_hz: float = 5e6
    tti_s: float = 1e-3
    speed_kmh: float = 30.0
    carrier_hz: float = 3.5e9
    cqi_delay: int = 0          # slots
    max_se: float = 5.55        # bit/s/Hz cap

    # Outer-loop link adaptation (OLLA): per-user SNR back-off in dB, driven by
    # ACK/NACK so the block error rate converges to bler_target. NACK: -step;
    # ACK: +step * bler/(1-bler). At equilibrium P(NACK)*step = P(ACK)*step*bler/(1-bler)
    # => P(NACK) = bler. Clamped at <= 0 dB (never more optimistic than the CQI).
    olla: bool = True
    bler_target: float = 0.1
    olla_step_db: float = 0.5

    # Deadline traffic
    arrival_rate: float = 0.3   # packets/slot per deadline user
    packet_bits: float = 2000.0
    deadline: int = 5           # slots

    # PF averaging time constant (slots); eps = 1 / pf_window
    pf_window: float = 100.0

    # Reward / episode
    drop_penalty: float = 5.0
    episode_len: int = 2000

    @property
    def n_users(self) -> int:
        return len(self.mean_snr_db)

    @property
    def bits_per_se(self) -> float:
        """Bits per slot per unit spectral efficiency (B * T)."""
        return self.bandwidth_hz * self.tti_s


@dataclass
class SchedState:
    """Everything a (heuristic) scheduler may look at in slot t."""
    t: int
    reported_rate: np.ndarray   # bits/slot if scheduled, from (delayed) CQI
    queue_bits: np.ndarray      # inf for full-buffer users
    hol_delay: np.ndarray       # slots
    avg_tput: np.ndarray        # PF average R_i, bits/slot
    has_data: np.ndarray        # bool
    full_buffer: np.ndarray     # bool
    deadline: int
    reported_snr: np.ndarray = field(default=None)


class SchedulerEnv(gym.Env):
    metadata = {"render_modes": []}

    N_FEATURES = 5  # per user, see _obs()

    def __init__(self, config: CellConfig | None = None):
        super().__init__()
        self.cfg = config or CellConfig()
        n = self.cfg.n_users
        self.action_space = gym.spaces.Discrete(n)
        self.observation_space = gym.spaces.Box(0.0, 1.0, shape=(n * self.N_FEATURES,), dtype=np.float32)
        self.eps = 1.0 / self.cfg.pf_window
        self.max_rate = self.cfg.max_se * self.cfg.bits_per_se
        self.fb_mask = np.array(self.cfg.full_buffer, dtype=bool)
        self.channel: FadingChannel | None = None

    # ------------------------------------------------------------------ gym API
    def reset(self, *, seed: int | None = None, options: dict | None = None):
        super().reset(seed=seed)
        c = self.cfg
        self.channel = FadingChannel(
            c.mean_snr_db, doppler_hz(c.speed_kmh, c.carrier_hz), c.tti_s, c.cqi_delay, rng=self.np_random
        )
        self.buffers = [
            UserBuffer(full_buffer=fb, arrival_rate=c.arrival_rate, packet_bits=c.packet_bits, deadline=c.deadline)
            for fb in c.full_buffer
        ]
        # Initialise R_i at a fair share of the rate at mean SNR, so log R is finite.
        mean_rate = spectral_efficiency(self.channel.mean_snr, c.max_se) * c.bits_per_se
        self.R = np.maximum(mean_rate / c.n_users, 1.0)
        self.R0 = self.R.copy()
        self.olla_db = np.zeros(c.n_users)
        self.t = 0
        for b in self.buffers:
            b.arrive(self.t, self.np_random)
        return self._obs(), {}

    def step(self, action: int):
        c = self.cfg
        k = int(action)

        # 2. Link adaptation with (possibly stale) CQI and OLLA back-off.
        rate_reported = self._link_rate()
        rate_actual = spectral_efficiency(self.channel.snr, c.max_se) * c.bits_per_se
        tx_ok = rate_reported[k] <= rate_actual[k] + 1e-9
        delivered = np.zeros(c.n_users)
        completed = np.zeros(c.n_users, dtype=int)
        had_data = self.buffers[k].has_data()
        if had_data and tx_ok:
            delivered[k] = self.buffers[k].serve(rate_reported[k])
            completed[k] = self.buffers[k].completed
        if had_data and c.olla:
            bler = c.bler_target
            self.olla_db[k] += c.olla_step_db * (bler / (1 - bler) if tx_ok else -1.0)
            self.olla_db[k] = min(self.olla_db[k], 0.0)

        # 3. PF averages.
        self.R = (1.0 - self.eps) * self.R + self.eps * delivered
        self.R = np.maximum(self.R, 1e-3)  # keep log finite for long-idle users

        # 4. Next slot: channel, arrivals, drops.
        self.channel.step()
        self.t += 1
        arrived = np.zeros(c.n_users, dtype=int)
        dropped = np.zeros(c.n_users, dtype=int)
        for i, b in enumerate(self.buffers):
            b.arrive(self.t, self.np_random)
            b.drop_expired(self.t)
            arrived[i], dropped[i] = b.arrived, b.dropped

        # 5. Reward.
        utility = np.sum(np.log(self.R[self.fb_mask] / self.R0[self.fb_mask]))
        reward = float(utility - c.drop_penalty * dropped.sum())

        truncated = self.t >= c.episode_len
        info = {
            "delivered": delivered,
            "arrived": arrived,
            "dropped": dropped,
            "completed": completed,
            "scheduled": k,
            "tx_failed": bool(had_data and not tx_ok),
        }
        return self._obs(), reward, False, truncated, info

    def action_masks(self) -> np.ndarray:
        """Valid actions: users with data (used by MaskablePPO). Scheduling an
        empty buffer wastes the slot; the heuristics never do it, so the agent
        should not have to learn it either. If nobody has data, all are valid."""
        m = np.array([b.has_data() for b in self.buffers])
        return m if m.any() else np.ones_like(m)

    # ------------------------------------------------------------- observables
    def _link_rate(self) -> np.ndarray:
        """Rate (bits/slot) the base station would use for each user now:
        reported (delayed) SNR plus the OLLA offset, mapped through the MCS table."""
        c = self.cfg
        snr_est = self.channel.reported_snr * 10.0 ** (self.olla_db / 10.0)
        return spectral_efficiency(snr_est, c.max_se) * c.bits_per_se

    def sched_state(self) -> SchedState:
        c = self.cfg
        rep_snr = self.channel.reported_snr
        return SchedState(
            t=self.t,
            reported_rate=self._link_rate(),
            queue_bits=np.array([b.queue_bits() for b in self.buffers]),
            hol_delay=np.array([b.hol_delay(self.t) for b in self.buffers], dtype=float),
            avg_tput=self.R.copy(),
            has_data=np.array([b.has_data() for b in self.buffers]),
            full_buffer=self.fb_mask.copy(),
            deadline=c.deadline,
            reported_snr=rep_snr.copy(),
        )

    def _obs(self) -> np.ndarray:
        """Per-user features, all scaled to [0, 1]:

        0. reported spectral efficiency / max
        1. queue length in packets / 10 (clipped); 1 for full buffer
        2. HOL delay / deadline
        3. PF average throughput / max rate
        4. traffic class flag (1 = full buffer)
        """
        s = self.sched_state()
        c = self.cfg
        q = np.where(self.fb_mask, 1.0, np.minimum(np.nan_to_num(s.queue_bits, posinf=0) / (10 * c.packet_bits), 1.0))
        feats = np.stack(
            [
                s.reported_rate / self.max_rate,
                q,
                np.minimum(s.hol_delay / c.deadline, 1.0),
                np.minimum(s.avg_tput / self.max_rate, 1.0),
                self.fb_mask.astype(float),
            ],
            axis=1,
        )
        return feats.astype(np.float32).ravel()
