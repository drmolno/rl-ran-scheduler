"""Utility / deadline-miss trade-off: PPO (one point per drop penalty) vs
baselines (M-LWDF traced over its delta parameter).

Left panel: PF utility of the full-buffer users, sum_i log(throughput_i [Mbit/s]),
i.e. the elastic part of the objective (it rewards throughput AND fairness).
Right panel: mean full-buffer throughput, which ignores fairness.

Usage: python scripts/tradeoff_plot.py [--arrival-rate 0.3] [--cqi-delay 0]
Expects models trained by train_ppo.py in runs/ppo_load{L}_cqid{D}_c{C}/model.zip.
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path

import matplotlib.pyplot as plt
from sb3_contrib import MaskablePPO

from ransched.env import CellConfig
from ransched.evaluate import baseline_policy, evaluate
from ransched.schedulers import MLWDF, MaxCI, ProportionalFair, RoundRobin

ROOT = Path(__file__).resolve().parents[1]


def fmt(m: dict) -> str:
    return (f"miss={m['miss_rate']:.3f} utility={m['pf_utility']:+.2f} "
            f"tput={m['fb_tput_mbps']:.2f} jain={m['jain_fb']:.2f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arrival-rate", type=float, default=0.3)
    ap.add_argument("--cqi-delay", type=int, default=0)
    ap.add_argument("--seeds", type=int, default=5)
    args = ap.parse_args()
    cfg = CellConfig(arrival_rate=args.arrival_rate, cqi_delay=args.cqi_delay)
    seeds = range(args.seeds)

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    Y = [("pf_utility", "PF utility: Σ log(throughput [Mbit/s]), full-buffer users"),
         ("fb_tput_mbps", "Mean full-buffer throughput / user [Mbit/s]")]

    # M-LWDF curve over delta (smaller delta -> more weight on deadline users)
    pts = []
    for delta in [0.5, 0.3, 0.1, 0.01, 1e-4, 1e-8]:
        m = evaluate(cfg, lambda d=delta: baseline_policy(MLWDF(delta=d)), seeds)
        pts.append((m, delta))
        print(f"M-LWDF delta={delta:<7g} " + fmt(m))
    for ax, (k, _) in zip(axes, Y):
        ax.plot([p[0]["miss_rate"] for p in pts], [p[0][k] for p in pts], "s-", color="tab:red", label="M-LWDF (δ sweep)")
        for m, d in pts:
            ax.annotate(f"δ={d:g}", (m["miss_rate"], m[k]), textcoords="offset points", xytext=(5, 3), fontsize=7, color="tab:red")

    for S, col in [(RoundRobin, "tab:blue"), (MaxCI, "tab:orange"), (ProportionalFair, "tab:green")]:
        m = evaluate(cfg, lambda S=S: baseline_policy(S()), seeds)
        for ax, (k, _) in zip(axes, Y):
            ax.plot(m["miss_rate"], m[k], "o", color=col, ms=8, label=S.name)
        print(f"{S.name:<15} " + fmt(m))

    # PPO points, one per drop penalty
    pts = []
    for d in sorted((ROOT / "runs").glob(f"ppo_load{args.arrival_rate}_cqid{args.cqi_delay}_c*")):
        if not (d / "model.zip").exists():
            continue
        c = float(re.search(r"_c([\d.]+)$", d.name).group(1))
        model = MaskablePPO.load(d / "model")
        pol = lambda: (lambda env, obs: int(model.predict(obs, deterministic=True, action_masks=env.action_masks())[0]))
        m = evaluate(cfg, pol, seeds)
        pts.append((m, c))
        print(f"PPO c={c:<9g} " + fmt(m))
    pts.sort(key=lambda p: p[1])
    for ax, (k, label) in zip(axes, Y):
        if pts:
            ax.plot([p[0]["miss_rate"] for p in pts], [p[0][k] for p in pts], "^-", color="tab:purple", ms=8,
                    label="PPO (drop-penalty sweep)")
            for m, c in pts:
                ax.annotate(f"c={c:g}", (m["miss_rate"], m[k]), textcoords="offset points", xytext=(5, -10),
                            fontsize=7, color="tab:purple")
        ax.set_xscale("log")
        ax.set_xlabel("Deadline miss rate (log)")
        ax.set_ylabel(label)
        ax.grid(alpha=0.3, which="both")
    axes[0].legend(fontsize=8)
    fig.suptitle(f"Trade-off, load {args.arrival_rate} pkts/slot, CQI delay {args.cqi_delay} (up and to the left is better)")
    fig.tight_layout()
    out = ROOT / "figures" / f"tradeoff_load{args.arrival_rate}_cqid{args.cqi_delay}.png"
    fig.savefig(out, dpi=130)
    print("saved", out)


if __name__ == "__main__":
    main()
