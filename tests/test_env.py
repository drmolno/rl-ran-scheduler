import numpy as np

from ransched.env import CellConfig, SchedulerEnv
from ransched.evaluate import baseline_policy, run_episode
from ransched.schedulers import ALL_BASELINES
from ransched.traffic import UserBuffer


def test_deadline_drop():
    b = UserBuffer(full_buffer=False, arrival_rate=0, packet_bits=100, deadline=3)
    b.queue.append(__import__("ransched.traffic", fromlist=["Packet"]).Packet(0, 100))
    for t in (1, 2):
        b.drop_expired(t)
        assert b.dropped == 0
    b.drop_expired(3)
    assert b.dropped == 1 and not b.queue


def test_partial_service():
    from ransched.traffic import Packet
    b = UserBuffer(full_buffer=False, deadline=10)
    b.queue.extend([Packet(0, 100), Packet(0, 100)])
    assert b.serve(150) == 150 and b.completed == 1 and b.queue[0].bits == 50


def test_env_runs_and_obs_in_box():
    env = SchedulerEnv(CellConfig(episode_len=200))
    obs, _ = env.reset(seed=0)
    for _ in range(200):
        assert env.observation_space.contains(obs)
        obs, r, term, trunc, info = env.step(env.action_space.sample())
        assert np.isfinite(r)
    assert trunc


def test_no_tx_failures_with_fresh_cqi():
    cfg = CellConfig(episode_len=300, cqi_delay=0)
    for S in ALL_BASELINES:
        m = run_episode(cfg, baseline_policy(S()), seed=0)
        assert m["tx_fail_rate"] == 0.0


def test_reproducible():
    cfg = CellConfig(episode_len=300)
    from ransched.schedulers import ProportionalFair
    a = run_episode(cfg, baseline_policy(ProportionalFair()), seed=3)
    b = run_episode(cfg, baseline_policy(ProportionalFair()), seed=3)
    assert a["return"] == b["return"]


def test_olla_hits_bler_target_with_stale_cqi():
    from ransched.schedulers import ProportionalFair
    cfg = CellConfig(episode_len=3000, cqi_delay=2, bler_target=0.1)
    m = run_episode(cfg, baseline_policy(ProportionalFair()), seed=0)
    assert 0.06 < m["tx_fail_rate"] < 0.16
