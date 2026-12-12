"""
Export an SB3 PPO policy (train.py: model.zip + vecnormalize.pkl + config.json) to a self-contained ONNX policy folder
that eval/evaluate.py runs with the "sb3_onnx" adapter (onnxruntime only: no torch / SB3 needed at evaluation).

Graph (opset >= 17), input "obs" = RAW G1DanceEnv observation (float32, [N, obs_dim]):
    obs_n  = clip((obs - mean) / sqrt(var + eps), -clip_obs, clip_obs)      VecNormalize, baked in
    action = clip(action_net(mlp_extractor.policy_net(obs_n)), -1, 1)        deterministic actor mean (as predict())
Output "actions" [N, 29]; the motor target is q_ref(t+dt) + action_scale * action (residual, see g1_dance_env.py).

Folder written to --out:
    policy.onnx, policy.json {"type": "sb3_onnx", env_kwargs, obs_dim, action_scale, motion, model_xml, source},
    parity.json / parity.md (torch SB3 predict vs onnxruntime on real rollout observations; expect ~1e-6),
    SHA256SUMS

Usage:
  python tools/sb3_export_onnx.py --policy models/<run>/final --out artifacts/<name>
  python tools/sb3_export_onnx.py --policy models/<run>/checkpoints/ppo_4000000_steps.zip --out artifacts/<name>
"""
import os
import sys
import json
import pickle
import hashlib
import argparse

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)
OPSET = 17


def _sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        h.update(f.read())
    return h.hexdigest()


def policy_files(path):
    """final/ folder or checkpoints/ppo_<n>_steps.zip -> (model.zip, vecnormalize.pkl, config.json)."""
    if path.endswith(".zip"):
        folder, name = os.path.split(path)
        vec = os.path.join(folder, name.replace("ppo_", "ppo_vecnormalize_").replace(".zip", ".pkl"))
        run = os.path.dirname(os.path.normpath(folder))
        return path, vec, os.path.join(run, "config.json")
    for cfg in (os.path.join(path, "config.json"), os.path.join(os.path.dirname(os.path.normpath(path)), "config.json")):
        if os.path.exists(cfg):
            break
    return os.path.join(path, "model.zip"), os.path.join(path, "vecnormalize.pkl"), cfg


def build_module(model, vn):
    import torch

    class Exported(torch.nn.Module):
        def __init__(self):
            super().__init__()
            p = model.policy
            self.mlp = p.mlp_extractor.policy_net
            self.action_net = p.action_net
            self.register_buffer("mean", torch.tensor(vn.obs_rms.mean, dtype=torch.float32))
            self.register_buffer("std", torch.tensor(np.sqrt(vn.obs_rms.var + vn.epsilon), dtype=torch.float32))
            self.clip_obs = float(vn.clip_obs)

        def forward(self, obs):
            x = torch.clamp((obs - self.mean) / self.std, -self.clip_obs, self.clip_obs)
            return torch.clamp(self.action_net(self.mlp(x)), -1.0, 1.0)

    return Exported().eval()


def export(policy, out, motion=None, n_parity=500, overwrite=False):
    import torch
    from stable_baselines3 import PPO
    import onnxruntime as ort

    model_zip, vec_pkl, cfg_json = policy_files(policy)
    for p in (model_zip, vec_pkl, cfg_json):
        if not os.path.exists(p):
            raise FileNotFoundError(p)
    if os.path.exists(os.path.join(out, "policy.onnx")) and not overwrite:
        raise FileExistsError(f"{out} already has a policy.onnx (policy folders are read-only)")
    os.makedirs(out, exist_ok=True)
    with open(cfg_json) as f:
        cfg = json.load(f)
    model = PPO.load(model_zip, device="cpu")
    with open(vec_pkl, "rb") as f:
        vn = pickle.load(f)
    mod = build_module(model, vn)
    obs_dim = int(vn.obs_rms.mean.shape[0])
    onnx_path = os.path.join(out, "policy.onnx")
    dummy = torch.zeros(1, obs_dim, dtype=torch.float32)
    kw = dict(input_names=["obs"], output_names=["actions"], opset_version=OPSET,
              dynamic_axes={"obs": {0: "batch"}, "actions": {0: "batch"}})
    try:
        torch.onnx.export(mod, (dummy,), onnx_path, dynamo=False, **kw)
    except TypeError:            # older torch without the dynamo flag
        torch.onnx.export(mod, (dummy,), onnx_path, **kw)

    # ---- parity on real observations: roll the env with the torch policy (deterministic) + noise states
    from g1_dance_env import G1DanceEnv
    kw_env = dict(cfg["env_kwargs"])
    if motion:
        kw_env["motion_file"] = motion
    kw_env.update(random_start=True, max_yaw_err=None)
    env = G1DanceEnv(**kw_env)
    sess = ort.InferenceSession(onnx_path, providers=["CPUExecutionProvider"])
    rng = np.random.default_rng(0)
    obs, _ = env.reset(seed=0)
    raw = []
    for k in range(n_parity):
        raw.append(obs.astype(np.float64))
        on = np.clip((obs - vn.obs_rms.mean) / np.sqrt(vn.obs_rms.var + vn.epsilon), -vn.clip_obs, vn.clip_obs)
        a, _ = model.predict(on[None].astype(np.float32), deterministic=True)
        obs, _, term, trunc, _ = env.step(a[0])
        if term or trunc:
            obs, _ = env.reset(seed=int(rng.integers(1 << 30)))
    raw = np.asarray(raw)
    raw_noisy = raw + rng.normal(0, 0.05, raw.shape) * np.sqrt(vn.obs_rms.var + vn.epsilon)
    X = np.concatenate([raw, raw_noisy]).astype(np.float32)
    on = np.clip((X - vn.obs_rms.mean) / np.sqrt(vn.obs_rms.var + vn.epsilon), -vn.clip_obs, vn.clip_obs)
    a_torch, _ = model.predict(on.astype(np.float32), deterministic=True)       # what SB3ResidualAdapter.act does
    a_torch = np.clip(a_torch, -1, 1)
    a_onnx = sess.run(None, {"obs": X})[0]
    diff = float(np.abs(a_onnx - a_torch).max())
    res = dict(samples=int(len(X)), max_abs_diff=diff, mean_abs_diff=float(np.abs(a_onnx - a_torch).mean()),
               pass_=diff < 1e-4, threshold=1e-4, opset=OPSET, obs_dim=obs_dim)

    rel = lambda p: os.path.relpath(os.path.abspath(p), REPO) if os.path.abspath(p).startswith(REPO + os.sep) \
        else os.path.abspath(p)
    pj = dict(type="sb3_onnx", obs_dim=obs_dim, action_scale=float(kw_env.get("action_scale", 0.4)),
              env_kwargs={k: (rel(v) if k == "motion_file" else v) for k, v in cfg["env_kwargs"].items()},
              motion=rel(motion or cfg["env_kwargs"]["motion_file"]),
              model_xml="menagerie unitree_g1/scene.xml (oph_paths.G1_SCENE)",
              source=dict(model_zip=os.path.abspath(model_zip), model_sha256=_sha(model_zip),
                          vecnormalize_sha256=_sha(vec_pkl)))
    with open(os.path.join(out, "policy.json"), "w") as f:
        json.dump(pj, f, indent=1)
    with open(os.path.join(out, "parity.json"), "w") as f:
        json.dump(res, f, indent=1)
    md = ["# Parity: SB3 (torch) vs ONNX (onnxruntime)", "",
          f"- policy: `{model_zip}`", f"- samples: {res['samples']} (rollout observations + noisy copies)",
          f"- max abs action diff: {diff:.2e} -> {'PASS' if res['pass_'] else 'FAIL'} (< 1e-4)",
          f"- mean abs action diff: {res['mean_abs_diff']:.2e}", f"- opset {OPSET}, obs_dim {obs_dim}"]
    with open(os.path.join(out, "parity.md"), "w") as f:
        f.write("\n".join(md) + "\n")
    with open(os.path.join(out, "SHA256SUMS"), "w") as f:
        for fn in ("policy.onnx", "policy.json", "parity.json"):
            f.write(f"{_sha(os.path.join(out, fn))}  {fn}\n")
    print("\n".join(md))
    return res


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="SB3 PPO (+VecNormalize) -> policy.onnx + policy.json + parity report")
    ap.add_argument("--policy", required=True, help="final/ folder or checkpoints/ppo_<n>_steps.zip")
    ap.add_argument("--out", required=True)
    ap.add_argument("--motion", default=None, help="reference npz (default: the one in config.json)")
    ap.add_argument("--samples", type=int, default=500)
    ap.add_argument("--overwrite", action="store_true")
    a = ap.parse_args()
    r = export(a.policy, a.out, a.motion, a.samples, a.overwrite)
    sys.exit(0 if r["pass_"] else 1)
