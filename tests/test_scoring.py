"""Score formulas of oph/eval/scoring.py (values documented in its docstring / report.json "formulas")."""
import math

import pytest

import scoring as S


def perfect():
    return dict(Empjpe_mrad=0.0, Empbpe_mm=0.0, Eg_mpbpe_mm=0.0, keybody_mm=0.0, jerk_rms=10.0, jerk_ref_rms=10.0,
                act_rate_rms=1.0, ref_vel_rms=1.0, Evel_rad_s=0.0, longest_track_frac=1.0, completion=1.0,
                success=1.0, tilt_mean_rad=0.0, com_outside_frac=0.0, torque_sat_frac=0.0)


def test_perfect_is_100():
    s = S.sub_scores(perfect())
    for k in ("accuracy", "continuity", "balance", "overall"):
        assert s[k] == pytest.approx(100.0)
    assert s["fall_rate"] == 0.0


def test_known_values():
    m = perfect()
    m.update(Empjpe_mrad=150.0, Empbpe_mm=100.0, Eg_mpbpe_mm=250.0, keybody_mm=120.0)   # each term = e^-1
    assert S.sub_scores(m)["accuracy"] == pytest.approx(100 * math.exp(-1))
    m = perfect()
    m.update(jerk_rms=20.0, act_rate_rms=2.0)               # robot twice as jerky / fast as the reference
    assert S.sub_scores(m)["continuity"] == pytest.approx(100 * (0.25 * 0.5 + 0.15 * 0.5 + 0.15 + 0.20 + 0.25))
    m = perfect()
    m.update(success=0.5, torque_sat_frac=0.04, com_outside_frac=None)
    assert S.sub_scores(m)["balance"] == pytest.approx(100 * (0.45 * 0.5 + 0.20 * 1 + 0.20 * 0 + 0.15 * 0))


def test_weights_and_condition_mean():
    m = perfect()
    m["success"] = 0.0
    s = S.sub_scores(m, dict(accuracy=1, continuity=0, balance=0))
    assert s["overall"] == pytest.approx(100.0)
    o = S.overall({"nominal": dict(overall=100.0), "dr_v1": dict(overall=40.0)})
    assert o == pytest.approx((0.5 * 100 + 1.0 * 40) / 1.5)


def test_champion_gate():
    def rep(score, fall, sha="a"):
        return dict(motion_sha256=sha, conditions={"dr_v1": dict(scores=dict(overall=score, fall_rate=fall))})
    assert S.champion_gate(rep(70, 0.1), rep(60, 0.1))["pass_"]
    assert not S.champion_gate(rep(55, 0.1), rep(60, 0.1))["pass_"]
    assert not S.champion_gate(rep(70, 0.3), rep(60, 0.1))["pass_"]            # better score but falls more
    g = S.champion_gate(rep(70, 0.1, "a"), rep(60, 0.1, "b"))
    assert not g["pass_"] and "not comparable" in g["reasons"][0]
