"""RAM limit of training is enforced (RamWatchdog, worker-train image): a child process above the limit stops the job."""
import sys
import subprocess

import pytest

pytest.importorskip("psutil")
tt = pytest.importorskip("oph_workers.task_train")


def test_ram_limit_is_enforced():
    p = subprocess.Popen([sys.executable, "-c", "import time; x = bytearray(400 * 2**20); x[::4096] = b'1' * len(x[::4096]); "
                          "time.sleep(60)"])
    try:
        import time
        time.sleep(1.5)
        w = tt.RamWatchdog(0.1, margin_gb=0.0)             # limit 0.1 GB, the child holds ~0.4 GB
        w.sample(); w.sample()
        with pytest.raises(RuntimeError, match="RAM limit exceeded"):
            w.sample()
        ok = tt.RamWatchdog(4.0)                              # a generous limit never trips
        for _ in range(5):
            ok.sample()
        assert ok.peak > 0.3
    finally:
        p.kill()


def test_no_limit_never_stops():
    w = tt.RamWatchdog(None)
    for _ in range(5):
        w.sample()
