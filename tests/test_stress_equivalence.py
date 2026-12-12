"""eval/stress.py must reproduce eval/evaluate.py exactly for nominal and dr_v1 (same seeds -> same episodes)."""
import os

import numpy as np
import pytest

from conftest import OPH

pytest.importorskip("onnxruntime")
POLICY = os.path.join(OPH, "artifacts", "E002_brazil_default_s42_it30000")
KEYS = ["fell", "steps", "sum_gpos", "sum_rpos", "sum_jpos", "sum_jvel", "sumsq_jerk", "sumsq_crate",
        "torque_ratio_max", "latency", "friction", "mass_scale_mean", "kp_mean"]


@pytest.mark.skipif(not os.path.exists(POLICY), reason="E002 baseline not shipped")
@pytest.mark.parametrize("cond", ["nominal", "dr_v1"])
@pytest.mark.parametrize("seed", [1000, 1003])
def test_same_episode(cond, seed):
    import stress as ST
    import evaluate as E
    ad = E.make_adapter(POLICY)
    # both randomizers snapshot the nominal model before any episode (a dr_v1 episode leaves the model perturbed
    # until the next sample/restore, exactly as in evaluate.py)
    r_eval, r_stress = E.Randomizer(ad.env.model), ST.StressRandomizer(ad.env.model)
    a = E.run_episode(ad, r_eval, 0.0, seed, cond == "dr_v1")
    b = ST.run_episode_ext(ad, r_stress, 0.0, seed, ST.DR_SETS[cond])
    for k in KEYS:
        assert a[k] == b[k], k
    assert np.array_equal(a["sat_substeps"], b["sat_substeps"])


def test_dr_v1_is_frozen():
    import evaluate as E
    assert E.DR_NAME == "dr_v1"
    assert E.DR == dict(friction=(0.3, 1.6), mass_scale=(0.9, 1.2), torso_com=(0.025, 0.05, 0.05),
                        kp_scale=(0.85, 1.15), kd_scale=(0.85, 1.15), joint_offset=0.01, latency_steps=(0, 2),
                        obs_noise=dict(qpos=0.01, qvel=0.5, gravity=0.05, lin_vel=0.1, ang_vel=0.2, height=0.02))


def test_support_margin():
    import stress as ST
    sq = [(0, 0), (1, 0), (1, 1), (0, 1)]
    assert ST.support_margin((0.5, 0.5), sq) == pytest.approx(0.5)
    assert ST.support_margin((2.0, 0.5), sq) == pytest.approx(-1.0)
    assert ST.support_margin((0.5, 2.0), [(0, 0), (1, 0)]) == pytest.approx(-2.0)
