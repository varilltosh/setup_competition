"""Tests run inside the images (scripts/smoke_test.sh runs them):
  api image:          test_schema.py test_scoring.py test_api.py test_editor.py
  sim-eval image:     test_stress_equivalence.py
  worker-train image: test_onnx_parity.py test_mjlab_motion.py test_watchdogs.py
  worker-extract / worker-gvhmr images: test_gvhmr.py (the real extraction runs only in worker-gvhmr with a GPU)
Tests that need a package or file not present in the current image are skipped."""
import os
import sys

OPH = os.environ.get("OPH_ROOT", os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "oph"))
for p in (OPH, os.path.join(OPH, "eval")):
    if p not in sys.path:
        sys.path.insert(0, p)
os.environ.setdefault("MUJOCO_GL", "osmesa")
