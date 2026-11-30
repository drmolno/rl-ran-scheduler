"""Train a PPO scheduler (stable-baselines3) and compare it with the baselines.

Usage:
    python scripts/train_ppo.py --timesteps 300000
    python scripts/train_ppo.py --cqi-delay 2 --timesteps 300000

PPO setup (defaults of SB3 unless noted):
  * policy: MLP 64-64 on the flat 30-dim observation, softmax over the N users
  * action masking (MaskablePPO): users with empty buffers get probability 0
  * gamma = 0.99  -> effective horizon ~100 slots (deadlines are 5 slots,
    the PF averaging window is 100 slots)
  * 8 parallel envs, each 2000-slot episodes with different random seeds
  * rewards scaled by VecNormalize (running std of the return); this changes
    the scale, not the optimal policy, and keeps the critic's targets O(1)
    when the drop penalty is large
  * exploration comes from sampling the stochastic policy, kept alive by an
    entropy bonus (ent_coef); evaluation uses the greedy (argmax) action
Evaluation seeds (0..4) are never used for training (training seeds start at 1000).
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from sb3_contrib import MaskablePPO
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.logger import configure
from stable_baselines3.common.vec_env import VecNormalize

from ransched.env import CellConfig, SchedulerEnv
from ransched.evaluate import baseline_policy, evaluate
from ransched.schedulers import ALL_BASELINES

ROOT = Path(__file__).resolve().parents[1]
KEYS = ["fb_tput_mbps", "jain_fb", "miss_rate", "tx_fail_rate", "return"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--timesteps", type=int, default=300_000)
    ap.add_argument("--arrival-rate", type=float, default=0.3)
    ap.add_argument("--cqi-delay", type=int, default=0)
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--ent-coef", type=float, default=0.01)
    ap.add_argument("--drop-penalty", type=float, default=5.0)
    args = ap.parse_args()

    cfg = CellConfig(arrival_rate=args.arrival_rate, cqi_delay=args.cqi_delay, drop_penalty=args.drop_penalty)
    tag = f"ppo_load{args.arrival_rate}_cqid{args.cqi_delay}_c{args.drop_penalty}"
    out_dir = ROOT / "runs" / tag
    out_dir.mkdir(parents=True, exist_ok=True)

    venv = make_vec_env(lambda: SchedulerEnv(cfg), n_envs=8, seed=1000)
    # Scale rewards by a running std of the discounted return (standard for PPO).
    # Observations are already in [0, 1], so they are left as they are.
    venv = VecNormalize(venv, norm_obs=False, norm_reward=True, gamma=0.99)
    model = MaskablePPO(
        "MlpPolicy", venv,
        gamma=0.99, n_steps=512, batch_size=512, learning_rate=3e-4,
        ent_coef=args.ent_coef, verbose=0, seed=0,
        tensorboard_log=None,
    )
    # Training curves (entropy, value loss, approx. KL, ...) -> runs/<tag>/progress.csv
    model.set_logger(configure(str(out_dir), ["csv"]))
    print(f"Training {tag} for {args.timesteps} steps ...")
    model.learn(total_timesteps=args.timesteps, progress_bar=False)
    model.save(out_dir / "model")

    def ppo_policy():
        return lambda env, obs: int(model.predict(obs, deterministic=True, action_masks=env.action_masks())[0])

    seeds = range(args.seeds)
    rows = {"PPO": evaluate(cfg, ppo_policy, seeds)}
    for S in ALL_BASELINES:
        rows[S.name] = evaluate(cfg, lambda S=S: baseline_policy(S()), seeds)

    header = f"{'policy':<8}" + "".join(f"{k:>16}" for k in KEYS)
    lines = [f"Scenario: load={args.arrival_rate} pkts/slot, cqi_delay={args.cqi_delay}, "
             f"drop_penalty={args.drop_penalty}, {args.timesteps} PPO steps, {args.seeds} eval seeds (mean +- s.e.)", header]
    for name, m in rows.items():
        lines.append(f"{name:<8}" + "".join(f"{m[k]:>9.3f} +-{m[k + '_se']:5.3f}" for k in KEYS))
    report = "\n".join(lines)
    print(report)
    (out_dir / "results.txt").write_text(report + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
