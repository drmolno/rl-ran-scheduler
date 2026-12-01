"""Compare the four classic schedulers across load and CQI delay.

Usage:  python scripts/baselines_sweep.py [--seeds 5] [--slots 2000]
Writes figures/baselines_load.png and figures/baselines_cqi_delay.png.
"""

from __future__ import annotations

import argparse
from dataclasses import replace
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np

from ransched.env import CellConfig
from ransched.evaluate import baseline_policy, evaluate
from ransched.schedulers import ALL_BASELINES

METRICS = [
    ("fb_tput_mbps", "Full-buffer throughput / user [Mbit/s]"),
    ("jain_fb", "Jain index (full-buffer users)"),
    ("miss_rate", "Deadline miss rate"),
    ("tx_fail_rate", "Block error rate"),
]
FIG_DIR = Path(__file__).resolve().parents[1] / "figures"


def sweep(base: CellConfig, param: str, values, seeds) -> dict:
    res = {S.name: {k: [] for k, _ in METRICS} | {k + "_se": [] for k, _ in METRICS} for S in ALL_BASELINES}
    for v in values:
        cfg = replace(base, **{param: v})
        for S in ALL_BASELINES:
            m = evaluate(cfg, lambda S=S: baseline_policy(S()), seeds)
            for k, _ in METRICS:
                res[S.name][k].append(m[k])
                res[S.name][k + "_se"].append(m[k + "_se"])
            print(f"{param}={v:<6} {S.name:<7} " + "  ".join(f"{k}={m[k]:.3f}" for k, _ in METRICS))
    return res


def plot(res: dict, values, xlabel: str, title: str, path: Path, metrics=METRICS):
    fig, axes = plt.subplots(1, len(metrics), figsize=(4.5 * len(metrics), 4))
    for ax, (k, label) in zip(axes, metrics):
        for name, r in res.items():
            ax.errorbar(values, r[k], yerr=r[k + "_se"], marker="o", ms=4, capsize=2, label=name)
        ax.set_xlabel(xlabel)
        ax.set_ylabel(label)
        ax.grid(alpha=0.3)
    for ax, (k, _) in zip(axes, metrics):
        if k == "miss_rate":
            ax.set_yscale("symlog", linthresh=1e-3)
            ax.set_yticks([0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1.0])
            ax.yaxis.set_major_formatter(mticker.FormatStrFormatter("%g"))
            ax.yaxis.set_minor_locator(mticker.NullLocator())
    axes[0].legend()
    fig.suptitle(title)
    fig.tight_layout()
    path.parent.mkdir(exist_ok=True)
    fig.savefig(path, dpi=130)
    print("saved", path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--slots", type=int, default=2000)
    args = ap.parse_args()
    seeds = range(args.seeds)
    base = CellConfig(episode_len=args.slots)

    loads = [0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6]
    res = sweep(base, "arrival_rate", loads, seeds)
    plot(res, loads, "Arrival rate per deadline user [packets/slot]",
         f"Load sweep ({base.speed_kmh:.0f} km/h, fresh CQI, deadline {base.deadline} slots)",
         FIG_DIR / "baselines_load.png",
         # With fresh CQI no block can fail, so the BLER panel would be all zeros.
         metrics=[m for m in METRICS if m[0] != "tx_fail_rate"])

    delays = [0, 1, 2, 4, 8]
    res = sweep(base, "cqi_delay", delays, seeds)
    plot(res, delays, "CQI delay [slots]",
         f"CQI delay sweep ({base.speed_kmh:.0f} km/h, load {base.arrival_rate} packets/slot)",
         FIG_DIR / "baselines_cqi_delay.png")


if __name__ == "__main__":
    main()
