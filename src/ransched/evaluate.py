"""Run a policy on the env and compute the metrics we report.

Metrics (kept separate on purpose; the reward is one weighting of them):
    fb_tput_mbps    mean throughput per full-buffer user [Mbit/s]
    sum_tput_mbps   total delivered throughput, all users [Mbit/s]
    jain_fb         Jain's fairness index over full-buffer user throughputs
                    (1 = equal, 1/N = one user takes everything)
    pf_utility      sum_i log(throughput_i [Mbit/s]) over full-buffer users
    miss_rate       deadline packets dropped / (dropped + completed)
    tx_fail_rate    fraction of transmissions lost to stale CQI
    return          sum of rewards (the RL objective)
"""

from __future__ import annotations

from typing import Callable

import numpy as np

from .env import CellConfig, SchedulerEnv

# A policy maps (env, obs) -> action. Baselines use env.sched_state(),
# learned agents use obs.
Policy = Callable[[SchedulerEnv, np.ndarray], int]


def baseline_policy(scheduler) -> Policy:
    scheduler.reset()
    return lambda env, obs: scheduler(env.sched_state())


def jain(x: np.ndarray) -> float:
    x = np.asarray(x, dtype=float)
    return float(x.sum() ** 2 / (len(x) * (x**2).sum())) if (x**2).sum() > 0 else 0.0


def run_episode(cfg: CellConfig, policy: Policy, seed: int) -> dict:
    env = SchedulerEnv(cfg)
    obs, _ = env.reset(seed=seed)
    n = cfg.n_users
    delivered = np.zeros(n)
    dropped = np.zeros(n)
    completed = np.zeros(n)
    tx = fails = 0
    ret = 0.0
    done = False
    while not done:
        a = policy(env, obs)
        obs, r, term, trunc, info = env.step(a)
        delivered += info["delivered"]
        dropped += info["dropped"]
        completed += info["completed"]
        tx += 1
        fails += info["tx_failed"]
        ret += r
        done = term or trunc

    tput_mbps = delivered / env.t / cfg.tti_s / 1e6
    fb = env.fb_mask
    n_dl = dropped[~fb].sum() + completed[~fb].sum()
    return {
        "fb_tput_mbps": float(tput_mbps[fb].mean()),
        "sum_tput_mbps": float(tput_mbps.sum()),
        "jain_fb": jain(tput_mbps[fb]),
        "pf_utility": float(np.sum(np.log(np.maximum(tput_mbps[fb], 1e-6)))),
        "miss_rate": float(dropped[~fb].sum() / n_dl) if n_dl > 0 else 0.0,
        "tx_fail_rate": fails / tx,
        "return": ret,
        "per_user_tput_mbps": tput_mbps,
    }


def evaluate(cfg: CellConfig, make_policy: Callable[[], Policy], seeds=range(5)) -> dict:
    """Mean and standard error of each scalar metric over fixed seeds."""
    runs = [run_episode(cfg, make_policy(), s) for s in seeds]
    out = {}
    for key in runs[0]:
        vals = np.array([r[key] for r in runs])
        out[key] = vals.mean(axis=0)
        out[key + "_se"] = vals.std(axis=0, ddof=1) / np.sqrt(len(runs)) if len(runs) > 1 else 0.0
    return out
