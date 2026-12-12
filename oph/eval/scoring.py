"""
Scores of the platform evaluation (sim-eval). Raw metrics come from eval/evaluate.py (aggregate) + eval/stress.py
(extra balance/continuity metrics). Every sub-score is in [0, 100]; the formulas below are copied verbatim into
report.json ("formulas") so a report is self-describing.

Accuracy (A):
  A = 100 * ( 0.35 * exp(-Empjpe_mrad / 150) + 0.35 * exp(-Empbpe_mm / 100)
            + 0.15 * exp(-Eg_mpbpe_mm / 250) + 0.15 * exp(-keybody_mm / 120) )
Continuity / smoothness (C):
  C = 100 * ( 0.25 * min(1, jerk_ref_rms / jerk_rms) + 0.15 * min(1, ref_vel_rms / act_rate_rms)
            + 0.15 * exp(-Evel_rad_s / 1.5) + 0.20 * longest_track_frac + 0.25 * completion )
  longest_track_frac = mean over episodes of (longest run of steps with root-relative body error < 100 mm) / clip steps
Balance (B):
  B = 100 * ( 0.45 * (1 - fall_rate) + 0.20 * exp(-tilt_mean_rad / 0.15)
            + 0.20 * com_inside_frac + 0.15 * (1 - min(1, torque_sat_frac / 0.02)) )
  com_inside_frac = fraction of steps with ground contact whose CoM ground projection lies inside the contact
  support polygon (static-stability proxy; dancing is dynamic so ~0.3-0.6 is normal; ZMP is not computed).
  The signed margin itself (mean, p10) is reported as a raw metric.
Overall:
  S = (wA * A + wC * C + wB * B) / (wA + wC + wB), default weights wA = 0.4, wC = 0.3, wB = 0.3 (editable in the UI)
Condition summary: the overall report score is the mean of S over conditions, each weighted by its "weight"
  (default 1; nominal 0.5 so robustness counts more than the easy case).
Champion gate (vs a baseline report.json on the SAME reference clip and the same conditions/seeds):
  pass iff S_candidate >= S_baseline + margin  AND  fall_rate_candidate <= fall_rate_baseline + fall_tol
  on every condition both reports share (default margin 0.0, fall_tol 0.02).
"""
import math

DEFAULT_WEIGHTS = dict(accuracy=0.4, continuity=0.3, balance=0.3)
FORMULAS = __doc__


def _e(x, s):
    return math.exp(-float(x) / s) if x is not None and math.isfinite(float(x)) else 0.0


def sub_scores(m, weights=None):
    """m: aggregated metrics of one condition (evaluate.aggregate + stress extras). Returns dict of scores."""
    w = dict(DEFAULT_WEIGHTS, **(weights or {}))
    acc = 100 * (0.35 * _e(m["Empjpe_mrad"], 150) + 0.35 * _e(m["Empbpe_mm"], 100)
                 + 0.15 * _e(m["Eg_mpbpe_mm"], 250) + 0.15 * _e(m.get("keybody_mm", float("inf")), 120))
    jr = min(1.0, m["jerk_ref_rms"] / max(m["jerk_rms"], 1e-9))
    vr = min(1.0, m["ref_vel_rms"] / max(m["act_rate_rms"], 1e-9))
    con = 100 * (0.25 * jr + 0.15 * vr + 0.15 * _e(m["Evel_rad_s"], 1.5)
                 + 0.20 * float(m.get("longest_track_frac", 0.0)) + 0.25 * float(m["completion"]))
    fall_rate = 1.0 - float(m["success"])
    out = m.get("com_outside_frac")
    com_term = 0.0 if out is None else 1.0 - float(out)
    bal = 100 * (0.45 * (1 - fall_rate) + 0.20 * _e(m.get("tilt_mean_rad", float("inf")), 0.15)
                 + 0.20 * com_term + 0.15 * (1 - min(1.0, float(m["torque_sat_frac"]) / 0.02)))
    tot = (w["accuracy"] * acc + w["continuity"] * con + w["balance"] * bal) / max(sum(w.values()), 1e-9)
    return dict(accuracy=acc, continuity=con, balance=bal, overall=tot, fall_rate=fall_rate, weights=w)


def overall(per_condition, cond_weights=None):
    """per_condition: {name: sub_scores dict}. Weighted mean of 'overall' (nominal weight 0.5 by default)."""
    cw = cond_weights or {}
    num = den = 0.0
    for name, s in per_condition.items():
        wt = float(cw.get(name, 0.5 if name == "nominal" else 1.0))
        num += wt * s["overall"]
        den += wt
    return num / den if den else 0.0


def champion_gate(cand, base, margin=0.0, fall_tol=0.02):
    """cand/base: report.json dicts of eval/stress.py. Returns dict(pass_, reasons, per_condition)."""
    reasons, rows = [], {}
    if cand.get("motion_sha256") and base.get("motion_sha256") and cand["motion_sha256"] != base["motion_sha256"]:
        reasons.append("different reference motions: scores are not comparable (smoothness is reference-relative)")
    shared = [c for c in cand["conditions"] if c in base["conditions"]]
    if not shared:
        reasons.append("no shared conditions")
    for c in shared:
        sc, sb = cand["conditions"][c]["scores"], base["conditions"][c]["scores"]
        ok_s = sc["overall"] >= sb["overall"] + margin
        ok_f = sc["fall_rate"] <= sb["fall_rate"] + fall_tol
        rows[c] = dict(candidate=sc["overall"], baseline=sb["overall"], fall_candidate=sc["fall_rate"],
                       fall_baseline=sb["fall_rate"], pass_=ok_s and ok_f)
        if not ok_s:
            reasons.append(f"{c}: score {sc['overall']:.1f} < baseline {sb['overall']:.1f} + {margin}")
        if not ok_f:
            reasons.append(f"{c}: fall rate {sc['fall_rate']:.2f} > baseline {sb['fall_rate']:.2f} + {fall_tol}")
    return dict(pass_=not reasons, reasons=reasons, per_condition=rows, margin=margin, fall_tol=fall_tol,
                rule="S_cand >= S_base + margin and fall_cand <= fall_base + fall_tol on every shared condition")
