"""Hardware info (GPU via NVML, CPU, RAM, disk of /data). The train worker publishes it to Redis every few seconds
(key oph:sysinfo, read by GET /api/gpu); also used by the VRAM watchdog of training jobs."""
import os
import json
import time
import shutil
import threading

from oph_common import config


def gpu_info():
    try:
        import pynvml as N
        N.nvmlInit()
    except Exception as e:
        return dict(available=False, reason=f"NVML not available ({e.__class__.__name__}: {e})", gpus=[])
    try:
        drv = N.nvmlSystemGetDriverVersion()
        cuda = N.nvmlSystemGetCudaDriverVersion_v2()
        gpus = []
        for i in range(N.nvmlDeviceGetCount()):
            h = N.nvmlDeviceGetHandleByIndex(i)
            mem = N.nvmlDeviceGetMemoryInfo(h)
            util = N.nvmlDeviceGetUtilizationRates(h)
            try:
                cc = N.nvmlDeviceGetCudaComputeCapability(h)
            except Exception:
                cc = (None, None)
            try:
                temp = N.nvmlDeviceGetTemperature(h, N.NVML_TEMPERATURE_GPU)
            except Exception:
                temp = None
            try:
                power = N.nvmlDeviceGetPowerUsage(h) / 1000.0
            except Exception:
                power = None
            gpus.append(dict(index=i, name=N.nvmlDeviceGetName(h), memory_total_gb=mem.total / 2**30,
                             memory_used_gb=mem.used / 2**30, memory_free_gb=mem.free / 2**30,
                             utilization_pct=util.gpu, memory_util_pct=util.memory, temperature_c=temp,
                             power_w=power, compute_capability=f"{cc[0]}.{cc[1]}" if cc[0] is not None else None))
        return dict(available=bool(gpus), driver_version=drv, cuda_driver_version=f"{cuda // 1000}.{(cuda % 1000) // 10}",
                    gpus=gpus, reason="" if gpus else "no GPU visible to the container")
    except Exception as e:
        return dict(available=False, reason=f"NVML error: {e}", gpus=[])
    finally:
        try:
            N.nvmlShutdown()
        except Exception:
            pass


def host_info():
    import psutil
    vm = psutil.virtual_memory()
    du = shutil.disk_usage(config.DATA_ROOT if os.path.exists(config.DATA_ROOT) else "/")
    try:
        cpu_limit = int(open("/sys/fs/cgroup/cpu.max").read().split()[0]) / 100000
    except Exception:
        cpu_limit = None
    return dict(cpu_cores=psutil.cpu_count(logical=True), cpu_physical=psutil.cpu_count(logical=False),
                cpu_limit=cpu_limit, cpu_percent=psutil.cpu_percent(interval=None),
                ram_total_gb=vm.total / 2**30, ram_available_gb=vm.available / 2**30,
                disk_total_gb=du.total / 2**30, disk_free_gb=du.free / 2**30, disk_path=config.DATA_ROOT)


def software_info():
    out = {}
    try:
        import torch
        out.update(torch=torch.__version__, torch_cuda=torch.version.cuda)
    except Exception:
        pass
    try:
        import mujoco
        out["mujoco"] = mujoco.__version__
    except Exception:
        pass
    for f, k in (("/opt/unitree_rl_mjlab/COMMIT", "unitree_rl_mjlab"), ("/opt/mujoco_menagerie/COMMIT", "menagerie"),
                 (os.path.join(config.OPH_ROOT, "SOURCE_COMMIT"), "oph_v2")):
        try:
            out[k] = open(f).read().strip()
        except OSError:
            pass
    return out


def snapshot(role):
    return dict(role=role, ts=time.time(), gpu=gpu_info(), host=host_info())


def start_publisher(role="train", every=5.0):
    """Background thread: SET oph:sysinfo <json> EX 30 (stale -> the API reports the worker as offline)."""
    from oph_common.events import r
    soft = software_info()

    def loop():
        while True:
            try:
                s = snapshot(role)
                s["software"] = soft
                r().set("oph:sysinfo", json.dumps(s, default=str), ex=30)
            except Exception:
                pass
            time.sleep(every)
    threading.Thread(target=loop, daemon=True, name="sysinfo").start()
