"""
Plot training curves of an mjlab/rsl-rl run from its console log (logs/train/<name>.log).

Usage: .venv/bin/python tools/plot_train.py logs/train/E002_brazil_default_s42.log --out videos/E002_training_curves.png
Panels: mean reward, episode length, tracking errors (body pos, joint pos, anchor rot), early terminations
(falls/tracking failures per iteration), action std. Raw values light, rolling mean (window --smooth) dark.
"""
import re
import argparse
from collections import defaultdict

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def parse(path):
    txt = re.sub(r"\x1b\[[0-9;]*m", "", open(path, errors="ignore").read().replace("\r", "\n"))
    rows, cur = [], None
    for ln in txt.split("\n"):
        m = re.match(r"\s*Learning iteration (\d+)/\d+", ln)
        if m:
            cur = {"it": int(m.group(1))}
            rows.append(cur)
            continue
        m = re.match(r"\s*([A-Za-z_/ ]+[A-Za-z_]):\s*(-?[0-9.]+(?:e-?\d+)?)\s*$", ln)
        if m and cur is not None:
            cur[m.group(1).strip()] = float(m.group(2))
    s = defaultdict(list)
    for r in rows:
        for k, v in r.items():
            s[k].append(v)
    return {k: np.asarray(v) for k, v in s.items() if len(v) == len(rows)}, rows


def smooth(y, w):
    if len(y) < w:
        return y
    c = np.convolve(y, np.ones(w) / w, mode="valid")
    return np.concatenate([np.full(w - 1, np.nan), c])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("log")
    ap.add_argument("--out", required=True)
    ap.add_argument("--smooth", type=int, default=200)
    a = ap.parse_args()
    s, rows = parse(a.log)
    it = s["it"]
    falls = sum(s.get(k, 0) for k in ("Episode_Termination/anchor_pos", "Episode_Termination/anchor_ori",
                                      "Episode_Termination/ee_body_pos"))
    panels = [
        ("Mean reward (higher = better)", [("reward", s["Mean reward"])]),
        ("Mean episode length (500 = max)", [("steps", s["Mean episode length"])]),
        ("Body position error [m] (lower = better)", [("body pos", s["Metrics/motion/error_body_pos"])]),
        ("Joint position error [rad, sum] (lower = better)", [("joint pos", s["Metrics/motion/error_joint_pos"])]),
        ("Early terminations per iteration (falls / lost tracking)", [("count", falls)]),
        ("Action std (exploration noise)", [("std", s["Mean action std"])]),
    ]
    fig, axs = plt.subplots(3, 2, figsize=(13, 10), sharex=True)
    for ax, (title, series) in zip(axs.flat, panels):
        for lab, y in series:
            ax.plot(it, y, color="#9ab", lw=0.5, alpha=0.6)
            ax.plot(it, smooth(y, a.smooth), color="#1f4e79", lw=1.8, label=f"{lab} (rolling {a.smooth})")
        ax.set_title(title, fontsize=11)
        ax.grid(alpha=0.3)
        last = series[0][1][-a.smooth:]
        ax.text(0.99, 0.04, f"last {len(last)} it mean: {np.mean(last):.4g}", transform=ax.transAxes,
                ha="right", fontsize=9, color="#333")
    for ax in axs[-1]:
        ax.set_xlabel("training iteration")
    # zoom panels where the first iterations dwarf the rest
    for ax, (_, series) in zip(axs.flat, panels):
        y = series[0][1]
        tail = y[len(y) // 10:]
        if len(tail):
            lo, hi = np.nanmin(tail), np.nanmax(tail)
            pad = 0.1 * (hi - lo + 1e-9)
            ax.set_ylim(lo - pad, hi + pad)
    fig.suptitle(f"{a.log}  (iterations {int(it[0])}-{int(it[-1])}; y-axes zoomed to last 90%)", fontsize=10)
    fig.tight_layout()
    fig.savefig(a.out, dpi=110)
    print(f"saved {a.out}  ({len(it)} iterations, last {int(it[-1])})")


if __name__ == "__main__":
    main()
