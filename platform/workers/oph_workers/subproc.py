"""Run a child process for a job: stream its output into the job log, stop it on cancel, kill it with the worker.

The child gets its own process group (so the whole tree can be signalled) and PR_SET_PDEATHSIG=SIGTERM (so it dies
if the RQ work-horse is killed, e.g. by `send_stop_job_command` or a container stop)."""
import os
import re
import time
import signal
import ctypes
import threading
import subprocess

ANSI = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")


def _preexec():
    os.setsid()
    try:
        ctypes.CDLL("libc.so.6").prctl(1, signal.SIGTERM)     # PR_SET_PDEATHSIG
    except OSError:
        pass


def run(ctx, cmd, cwd=None, env=None, on_line=None, poll=None, poll_every=5.0, grace_s=30.0):
    """Returns the exit code. Raises events.Cancelled if the user cancelled.
    on_line(str) for every output line; poll() every poll_every seconds (metrics, watchdogs; may raise to abort)."""
    from oph_common.events import Cancelled
    ctx.log("$ " + " ".join(str(c) for c in cmd))
    p = subprocess.Popen([str(c) for c in cmd], cwd=cwd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                         text=True, bufsize=1, errors="replace", preexec_fn=_preexec)

    def reader():
        last = ""
        for raw in p.stdout:
            for part in raw.replace("\r", "\n").split("\n"):
                ln = ANSI.sub("", part).rstrip()
                if not ln or ln == last:
                    continue
                last = ln
                ctx.log(ln)
                if on_line:
                    try:
                        on_line(ln)
                    except Exception:
                        pass

    t = threading.Thread(target=reader, daemon=True)
    t.start()
    next_poll = time.time() + poll_every
    cancelled = False
    abort = None
    try:
        while p.poll() is None:
            time.sleep(0.5)
            if ctx.cancelled() and not cancelled:
                cancelled = True
                ctx.log("cancel requested: stopping the process (SIGINT, then SIGTERM/SIGKILL)")
                _stop(p, grace_s)
            if poll and time.time() >= next_poll:
                next_poll = time.time() + poll_every
                try:
                    poll()
                except Exception as e:          # watchdog asked to abort (e.g. VRAM budget)
                    abort = e
                    ctx.log(f"aborting: {e}")
                    _stop(p, grace_s)
    finally:
        if p.poll() is None:
            _stop(p, 5)
        t.join(timeout=10)
    if poll:
        try:
            poll()
        except Exception:
            pass
    if abort is not None:
        raise abort
    if cancelled:
        raise Cancelled("cancelled by user")
    return p.returncode


def _stop(p, grace_s):
    for sig, wait in ((signal.SIGINT, grace_s), (signal.SIGTERM, 10), (signal.SIGKILL, 5)):
        try:
            os.killpg(p.pid, sig)
        except ProcessLookupError:
            return
        t0 = time.time()
        while time.time() - t0 < wait:
            if p.poll() is not None:
                return
            time.sleep(0.5)
