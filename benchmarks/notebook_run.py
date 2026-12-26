"""How a notebook's shell steps run their commands (notebook_cells.Steps writes this file into every notebook, and
each shell step and patch cell calls ``run``): the command's output passed through line by line as it comes, each line
stamped with the time of day (UTC), less the known noise of the platforms' libraries; a heartbeat line whenever the
command has been silent for HEARTBEAT seconds (elapsed time, the command's CPU use, the GPU's); the diagnostics of
siann's GPU kernels on (DIAGNOSTICS); the exit code of the whole pipeline (pipefail); the command's processes killed
with the cell when it is interrupted, so that nothing is left running on the GPU. Only named, known noise is left
out; errors and every other line pass through.

    from notebook_run import run
    _exit_code = run("python -u nvidia_hnsw_cuvs.py compare")
"""
import os
import queue
import signal
import subprocess
import sys
import threading
import time

HEARTBEAT = 30           # seconds of silence before a heartbeat line
# set for every command unless already set: siann's GPU kernels count their work and dump a failing state (each
# costs nothing where nothing fails), and Python prints as it goes
DIAGNOSTICS = {"SIANN_TRITON_STATS": "1", "SIANN_TRITON_DUMP": "1", "PYTHONUNBUFFERED": "1"}

# Messages harmless on the platforms (each seen in a session), left out wherever they appear in a line: cuVS's
# shared memory policy the container refuses, a dataset-size note from building its own graphs, GPUDirect Storage's
# fallback warnings (2026-12-24, a cuVS installed apart on Kaggle)
NOISE = ("get_mempolicy: Operation not permitted", "does not match the index dimension (0)", "GDS is unavailable",
         "Further GDS fallback warnings are suppressed")
# cuVS's index objects freed at interpreter shutdown, after their module is torn down (2026-12-25, cuVS 26.06 on
# Kaggle): each prints the TypeError, then this line, then the TypeError again. A TypeError line is left out only
# beside such a line, so that a real TypeError still shows
DEALLOC = "Exception ignored in: 'cuvs."
SHUTDOWN = "TypeError: 'NoneType' object is not callable"


class Quiet:
    """The filter itself, a line at a time (``feed``, then ``end``), writing the lines kept to ``out``."""

    def __init__(self, out=None):
        self.out, self.held, self.after = out or sys.stdout, None, False     # the stdout of the moment (IPython's)

    def _emit(self, line):
        self.out.write(time.strftime("%H:%M:%S ", time.gmtime()) + line)    # each line with the time of day (UTC)
        self.out.flush()

    def feed(self, line):
        text = line.rstrip("\n")
        if any(n in text for n in NOISE):
            return
        if text.startswith(DEALLOC):
            self.held, self.after = None, True        # the TypeError before it was its own
            return
        if text == SHUTDOWN:
            if self.after:                            # the TypeError after it: its own too
                self.after = False
                return
            if self.held is not None:
                self._emit(self.held)
            self.held = line                          # kept unless a shutdown line follows
            return
        if self.held is not None:
            self._emit(self.held)
            self.held = None
        self.after = False
        self._emit(line)

    def end(self):
        if self.held is not None:
            self._emit(self.held)
            self.held = None


def gpu_line(csv: str) -> str:
    """nvidia-smi's "index, utilization, memory" rows as one line, each GPU named by its index ("GPU 0: 100 %,
    2375 MiB | GPU 1: 0 %, 3 MiB"), so that a run on several GPUs says which is which; "GPU -" where there is none."""
    rows = []
    for line in csv.splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) == 3:
            rows.append(f"GPU {parts[0]}: {parts[1]}, {parts[2]}")
    return " | ".join(rows) or "GPU -"


def _gpu() -> str:
    """The GPUs' utilization and memory in use, each named by its index, from nvidia-smi ("GPU -" where there is
    none)."""
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=index,utilization.gpu,memory.used", "--format=csv,noheader"],
                             capture_output=True, text=True, encoding="utf-8", timeout=10, check=False).stdout
    except (OSError, subprocess.SubprocessError):
        return "GPU -"
    return gpu_line(out)


def _cpu(group: int) -> float | None:
    """CPU seconds used so far by the processes of process group ``group`` (Linux's /proc; None elsewhere)."""
    if not os.path.isdir("/proc"):
        return None
    tick, total = os.sysconf("SC_CLK_TCK"), 0
    for pid in os.listdir("/proc"):
        if not pid.isdigit():
            continue
        try:
            with open(f"/proc/{pid}/stat", encoding="utf-8") as f:
                fields = f.read().rsplit(")", 1)[1].split()
        except OSError:
            continue
        if int(fields[2]) == group:                                 # pgrp, then utime and stime at 11 and 12
            total += int(fields[11]) + int(fields[12])
    return total / tick


def run(command: str, heartbeat: float = HEARTBEAT) -> int:
    """``command`` run by bash with pipefail in a process group of its own, DIAGNOSTICS in its environment, its output
    (stderr with stdout, in order) passed through Quiet as it comes, a heartbeat line after each ``heartbeat`` seconds
    of silence; its exit code. Interrupted (the cell stopped), its processes are killed before the interruption goes
    on."""
    q = Quiet()
    env = dict(os.environ)
    for k, v in DIAGNOSTICS.items():
        env.setdefault(k, v)
    p = subprocess.Popen(["bash", "-o", "pipefail", "-c", command], stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                         text=True, encoding="utf-8", bufsize=1, errors="replace", env=env, start_new_session=True)
    lines: queue.Queue = queue.Queue()

    def read():
        for line in p.stdout:
            lines.put(line)
        lines.put(None)
    threading.Thread(target=read, daemon=True).start()
    start = last = time.time()
    cpu_last = _cpu(p.pid) or 0.0
    try:
        while True:
            try:
                line = lines.get(timeout=1)
            except queue.Empty:
                if time.time() - last >= heartbeat:
                    cpu = _cpu(p.pid)
                    used = "" if cpu is None else f"; its CPU {cpu - cpu_last:.0f} s in {time.time() - last:.0f} s"
                    cpu_last = cpu if cpu is not None else cpu_last
                    q.feed(f". still running: {(time.time() - start) / 60:.1f} min in, {time.time() - last:.0f} s "
                           f"without a line{used}; {_gpu()}\n")
                    last = time.time()
                continue
            if line is None:
                break
            q.feed(line)
            last = time.time()
        q.end()
        return p.wait()
    except BaseException:
        try:
            os.killpg(p.pid, signal.SIGKILL)                        # nothing left running on the GPU
        except OSError:
            pass
        raise
