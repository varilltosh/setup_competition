"""
Where things live. Every former hard-coded path (~/Downloads/..., ~/mujoco_menagerie/..., ~/rl/...) comes from here.

Inside the containers the defaults point at baked-in locations; on a laptop the old home-folder locations still
work. Override any of them with environment variables:

  OPH_G1_SCENE     MuJoCo scene of the menagerie G1 (retargeting + SB3 env).
                   default: $MENAGERIE_DIR/unitree_g1/scene.xml
  MENAGERIE_DIR    mujoco_menagerie checkout (pinned at image build). default: /opt/mujoco_menagerie,
                   falls back to ~/mujoco_menagerie
  OPH_VIDEO        default dancer video for the CLIs. default: oph/data/dancevideo.mp4
  MJLAB_REPO       unitree_rl_mjlab checkout (imports `src.tasks`). default: /opt/unitree_rl_mjlab,
                   falls back to ~/rl/unitree_rl_mjlab
  DATA_ROOT        platform data root (projects, jobs). default: /data
"""
import os

OPH_ROOT = os.path.dirname(os.path.abspath(__file__))


def _first_existing(*paths):
    for p in paths:
        if p and os.path.exists(p):
            return p
    return paths[0]


MENAGERIE_DIR = os.environ.get("MENAGERIE_DIR") or _first_existing(
    "/opt/mujoco_menagerie", os.path.expanduser("~/mujoco_menagerie"))
G1_SCENE = os.environ.get("OPH_G1_SCENE") or os.path.join(MENAGERIE_DIR, "unitree_g1", "scene.xml")
MJLAB_G1_SCENE = os.path.join(OPH_ROOT, "eval", "models", "mjlab_g1", "scene.xml")
DEFAULT_VIDEO = os.environ.get("OPH_VIDEO") or os.path.join(OPH_ROOT, "data", "dancevideo.mp4")
MJLAB_REPO = os.environ.get("MJLAB_REPO") or _first_existing(
    "/opt/unitree_rl_mjlab", os.path.expanduser("~/rl/unitree_rl_mjlab"))
DATA_ROOT = os.environ.get("DATA_ROOT", "/data")


def setup_headless_gl():
    """Pick an offscreen OpenGL backend for mujoco.Renderer before mujoco is imported.
    EGL (GPU) when it can be initialised, else OSMesa (software). An explicit MUJOCO_GL wins."""
    if os.environ.get("MUJOCO_GL"):
        os.environ.setdefault("PYOPENGL_PLATFORM", os.environ["MUJOCO_GL"])
        return os.environ["MUJOCO_GL"]
    backend = "osmesa"
    has_gpu_dev = any(os.path.exists(p) for p in ("/dev/nvidia0", "/dev/dri/renderD128"))
    try:
        if not has_gpu_dev:
            raise OSError("no GPU device node")
        import ctypes
        egl = ctypes.CDLL("libEGL.so.1")
        egl.eglGetDisplay.restype = ctypes.c_void_p
        disp = egl.eglGetDisplay(ctypes.c_void_p(0))
        if disp and egl.eglInitialize(ctypes.c_void_p(disp), None, None):
            backend = "egl"
    except OSError:
        pass
    os.environ["MUJOCO_GL"] = backend
    os.environ["PYOPENGL_PLATFORM"] = backend
    return backend
