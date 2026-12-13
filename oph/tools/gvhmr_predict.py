"""
GVHMR inference without the demo's mesh rendering: video (30 fps) -> hmr4d_results.pt (world-grounded SMPL params).

Runs inside GVHMR's own Python env (worker-gvhmr image: $GVHMR_PYTHON, cwd $GVHMR_HOME, NVIDIA GPU required).
Called by oph_extract.GvhmrGmrBackend. It reuses tools/demo/demo.py of GVHMR (preprocess = YOLO tracking, ViTPose,
HMR2 features, optional visual odometry; then the GVHMR model) and skips its render_incam/render_global steps.
GVHMR assumes 30 fps input: pass a video that was re-encoded at 30 fps.
Prints "STAGE <name>" lines that the caller turns into progress.

  python gvhmr_predict.py --video v30.mp4 --out-dir /data/.../gvhmr [--moving-cam] [--f-mm 24]
"""
import os
import sys
import shutil
import argparse
from pathlib import Path


def stage(name):
    print(f"STAGE {name}", flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--video", required=True, help="input video, 30 fps")
    ap.add_argument("--out-dir", required=True, help="work folder (preprocess caches + hmr4d_results.pt)")
    ap.add_argument("--moving-cam", action="store_true",
                    help="camera moves: estimate its rotation with GVHMR's SimpleVO (default: static camera)")
    ap.add_argument("--f-mm", type=int, default=None, help="full-frame focal length in mm (default: GVHMR's estimate)")
    a = ap.parse_args()

    home = os.environ.get("GVHMR_HOME", "/opt/GVHMR")
    os.chdir(home)                                   # GVHMR's hydra config uses inputs/checkpoints relative paths
    sys.path.insert(0, os.path.join(home, "tools", "demo"))
    import torch
    if not torch.cuda.is_available():
        sys.exit("GVHMR needs an NVIDIA GPU (torch.cuda.is_available() is False in this container)")
    import hydra
    from hydra import initialize_config_module, compose
    from hmr4d.configs import register_store_gvhmr
    from hmr4d.utils.net_utils import detach_to_cpu
    import demo                                      # GVHMR tools/demo/demo.py (functions only; main is guarded)

    out_dir = Path(a.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    overrides = [f"video_name={out_dir.name}", f"static_cam={not a.moving_cam}", "verbose=False", "use_dpvo=False",
                 f"output_root={out_dir.parent}"]
    if a.f_mm:
        overrides.append(f"f_mm={a.f_mm}")
    with initialize_config_module(version_base="1.3", config_module="hmr4d.configs"):
        register_store_gvhmr()
        cfg = compose(config_name="demo", overrides=overrides)
    Path(cfg.preprocess_dir).mkdir(parents=True, exist_ok=True)
    shutil.copyfile(a.video, cfg.video_path)
    print(f"GPU: {torch.cuda.get_device_name()}  output: {cfg.output_dir}", flush=True)

    stage("preprocess")                              # YOLO track -> ViTPose -> HMR2 features (-> SimpleVO)
    demo.run_preprocess(cfg)
    data = demo.load_data_dict(cfg)
    stage("predict")
    model = hydra.utils.instantiate(cfg.model, _recursive_=False)
    model.load_pretrained_model(cfg.ckpt_path)
    model = model.eval().cuda()
    with torch.no_grad():
        pred = detach_to_cpu(model.predict(data, static_cam=cfg.static_cam))
    torch.save(pred, cfg.paths.hmr4d_results)
    print(f"RESULT {cfg.paths.hmr4d_results}", flush=True)


if __name__ == "__main__":
    main()
