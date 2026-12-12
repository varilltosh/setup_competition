"""Success rate in the dr condition, split by latency and by tertiles of each DR factor.
Usage: .venv/bin/python eval/dr_breakdown.py eval/runs/<run>   (writes <run>/dr_breakdown.md)"""
import sys, csv, os
import numpy as np

run = sys.argv[1]
rows = [r for r in csv.DictReader(open(os.path.join(run, "episodes.csv"))) if r["condition"] == "dr"]
ok = np.array([r["fell"] == "False" for r in rows])
L = [f"# DR breakdown: {run}", "", f"dr episodes (both protocols): {len(rows)}, success {ok.mean():.3f}", "",
     "| factor | bin | n | success |", "|---|---|---|---|"]
lat = np.array([int(r["latency"]) for r in rows])
for u in sorted(set(lat)):
    L.append(f"| latency (steps) | {u} | {int((lat == u).sum())} | {ok[lat == u].mean():.3f} |")
for k in ["friction", "mass_scale_mean", "kp_mean"]:
    v = np.array([float(r[k]) for r in rows])
    q = np.quantile(v, [0, 1 / 3, 2 / 3, 1])
    for i in range(3):
        sel = (v >= q[i]) & (v <= q[i + 1]) if i == 2 else (v >= q[i]) & (v < q[i + 1])
        L.append(f"| {k} | [{q[i]:.2f}, {q[i + 1]:.2f}{']' if i == 2 else ')'} | {int(sel.sum())} | {ok[sel].mean():.3f} |")
open(os.path.join(run, "dr_breakdown.md"), "w").write("\n".join(L) + "\n")
print("\n".join(L))
