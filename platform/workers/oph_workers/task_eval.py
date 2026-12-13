"""Pipeline 4 jobs (queue "eval", the sim-eval container):
  mode "stress"   (default) oph/eval/stress.py: nominal / dr_v1 / dr_v2 / custom domains / latency sweep, scores,
                  champion gate, best/median/worst videos
  mode "standard" oph/eval/evaluate.py exactly as the E00x reports (start_zero + grid protocols, nominal + dr_v1)
"""
import os
import sys
import json

from oph_common import config, paths, s3sync
from . import subproc


def _policy_dir(proj, rel):
    if rel.startswith("artifacts/"):                       # shipped baselines inside oph/ (e.g. E002)
        return paths.safe_join(config.OPH_ROOT, rel)
    return paths.safe_join(proj, rel)


def run_eval(ctx, job):
    p = job["params"]
    pid = job["project_id"]
    proj = paths.project_dir(pid)
    out = paths.project_dir(pid, "eval", p["eval_id"])
    os.makedirs(out, exist_ok=True)
    policy = _policy_dir(proj, p["policy"])
    motion = paths.safe_join(proj, p["motion"]) if p.get("motion") else None
    workers = config.EVAL_WORKERS or os.cpu_count() or 2
    with open(os.path.join(out, "request.json"), "w") as f:
        json.dump(p, f, indent=1)

    if p.get("mode") == "standard":
        cmd = [sys.executable, os.path.join(config.OPH_ROOT, "eval", "evaluate.py"), "--policy", policy,
               "--out", out, "--n-zero", str(p.get("episodes", 100)), "--grid-reps", str(p.get("grid_reps", 5)),
               "--workers", str(workers), "--seed", str(p.get("seed", 1000)), "--name", p["eval_id"]]
        if motion:
            cmd += ["--motion", motion]
        total = [0]

        def on_line(ln):
            if " episodes, " in ln and "workers" in ln:
                total[0] = int(ln.split()[0])
            elif ln.strip().endswith("s)") and "/" in ln and total[0]:
                done = int(ln.split("/")[0])
                ctx.progress(95 * done / total[0], "episodes")
        code = subproc.run(ctx, cmd, cwd=config.OPH_ROOT, on_line=on_line)
        if code != 0:
            raise RuntimeError(f"evaluate.py exited with {code}")
        subproc.run(ctx, [sys.executable, os.path.join(config.OPH_ROOT, "eval", "dr_breakdown.py"), out],
                    cwd=config.OPH_ROOT)
        s3sync.upload([os.path.join(out, f) for f in ("report.md", "metrics.csv", "meta.json")], pid,
                      f"eval/{p['eval_id']}", ctx.log)
        return dict(mode="standard", dir=f"eval/{p['eval_id']}")

    sys.path.insert(0, os.path.join(config.OPH_ROOT, "eval"))
    import stress as ST            # sets the headless GL backend, imports evaluate (chdir to oph root)
    conds = ST.build_conditions(p.get("conditions", ["nominal", "dr_v1"]), p.get("custom"),
                                p.get("latency_sweep_ms"))
    baseline = None
    if p.get("baseline"):
        b = p["baseline"]
        baseline = paths.safe_join(config.OPH_ROOT, b) if b.startswith("artifacts/") else paths.safe_join(proj, b)
    video = paths.safe_join(proj, p["video"]) if p.get("video") else None
    if video and not os.path.exists(video):
        video = None
    rep = ST.run_stress(policy, out, motion, conds, int(p.get("episodes", 20)), int(p.get("seed", 1000)), workers,
                        p.get("weights"), p.get("condition_weights"), baseline, bool(p.get("videos", True)), video,
                        p.get("video_condition"),
                        progress=lambda d, t: (ctx.check_cancel(), ctx.progress(90 * d / t, "episodes")),
                        log=ctx.log, cancel_check=ctx.check_cancel)
    s3sync.upload([os.path.join(out, f) for f in ("report.json", "report.md", "episodes.csv")], pid,
                  f"eval/{p['eval_id']}", ctx.log)
    return dict(mode="stress", dir=f"eval/{p['eval_id']}", overall_score=rep["overall_score"],
                gate=rep.get("champion_gate", {}).get("pass_"),
                scores={k: v["scores"] for k, v in rep["conditions"].items()})
