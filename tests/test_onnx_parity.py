"""SB3 -> ONNX export (oph/tools/sb3_export_onnx.py): torch vs onnxruntime parity and the sb3_onnx eval adapter."""
import os
import sys
import json

import numpy as np
import pytest

from conftest import OPH

pytest.importorskip("stable_baselines3")
pytest.importorskip("onnxruntime")


@pytest.fixture(scope="module")
def sb3_run(tmp_path_factory):
    from stable_baselines3 import PPO
    from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize
    from g1_dance_env import G1DanceEnv
    d = tmp_path_factory.mktemp("sb3")
    motion = os.path.join(OPH, "motions", "dance_g1_14s.npz")
    kw = dict(motion_file=motion, action_scale=0.4, max_seconds=10.0, heading_obs=True, max_yaw_err=60.0)
    env = VecNormalize(DummyVecEnv([lambda: G1DanceEnv(**kw)]), norm_obs=True, norm_reward=True, clip_obs=10.0)
    model = PPO("MlpPolicy", env, n_steps=64, batch_size=64, n_epochs=1, device="cpu", seed=0,
                policy_kwargs=dict(net_arch=dict(pi=[64, 32], vf=[64, 32])))
    model.learn(128)                                  # also fills the VecNormalize statistics
    (d / "final").mkdir()
    model.save(str(d / "final" / "model.zip"))
    env.save(str(d / "final" / "vecnormalize.pkl"))
    for f in (d / "config.json", d / "final" / "config.json"):    # evaluate.SB3ResidualAdapter reads final/config.json
        f.write_text(json.dumps(dict(env_kwargs=kw)))
    return d


def test_export_parity(sb3_run, tmp_path):
    sys.path.insert(0, os.path.join(OPH, "tools"))
    import sb3_export_onnx as X
    out = tmp_path / "policy"
    res = X.export(str(sb3_run / "final"), str(out), n_parity=100)
    assert res["pass_"] and res["max_abs_diff"] < 1e-5, res
    pj = json.loads((out / "policy.json").read_text())
    assert pj["type"] == "sb3_onnx" and pj["obs_dim"] > 0
    import onnx
    m = onnx.load(str(out / "policy.onnx"))
    assert max(o.version for o in m.opset_import if o.domain in ("", "ai.onnx")) >= 17


def test_sb3_onnx_adapter_matches_sb3_adapter(sb3_run, tmp_path):
    sys.path.insert(0, os.path.join(OPH, "tools"))
    import sb3_export_onnx as X
    import evaluate as E
    out = tmp_path / "policy"
    X.export(str(sb3_run / "final"), str(out), n_parity=20)
    a = E.make_adapter(str(out))
    assert type(a).__name__ == "SB3OnnxAdapter"
    b = E.SB3ResidualAdapter(str(sb3_run / "final"))
    rng = np.random.default_rng(0)
    for _ in range(20):
        o = a.env._get_obs().astype(np.float64) + rng.normal(0, 0.1, a.info["obs_dim"])
        assert np.abs(a.act(o) - b.act(o)).max() < 1e-5
