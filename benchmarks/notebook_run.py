"""How a notebook's shell steps run their commands (notebook_cells.Steps writes this file into every notebook, and
each shell step and patch cell calls ``run``): the command's output passed through line by line as it comes, each line
stamped with the time of day (UTC), less the known noise of the platforms' libraries; a heartbeat line whenever the
command has been silent for HEARTBEAT seconds (elapsed time, the command's CPU use, the GPU's); the diagnostics of
siann's GPU kernels on (DIAGNOSTICS); the exit code of the whole pipeline (pipefail); the command's processes killed
with the cell when it is interrupted, so that nothing is left running on the GPU. Only named, known noise is left
out; errors and every other line pass through. ``run_jobs`` runs several commands so, side by side, one per GPU
(Kaggle's sessions have two T4s), each pinned to its own, every line labeled with its job (a parallel step).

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
from pathlib import Path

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

    def __init__(self, out=None, label="", log=None):
        self.out, self.held, self.after = out or sys.stdout, None, False     # the stdout of the moment (IPython's)
        self.label = label                                                   # which job a line is from, if several
        self.logs = [f for f in (log if isinstance(log, list) else [log]) if f is not None]   # files lines go to too

    def _emit(self, line):
        text = time.strftime("%H:%M:%S ", time.gmtime()) + self.label + line     # with the time of day (UTC)
        self.out.write(text)
        self.out.flush()
        for f in self.logs:
            f.write(text if text.endswith("\n") else text + "\n")
            f.flush()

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
    """CPU seconds used so far by the processes of process group ``group``, with their children that have exited
    (Linux's /proc; None elsewhere). Live processes alone made the total drop as a step's per-width processes ended
    (a heartbeat read "its CPU -9 s in 30 s" on Kaggle, 2026-12-26): an exited child's time is in its parent's
    cutime and cstime."""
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
        if int(fields[2]) == group:              # pgrp; utime, stime, then the exited children's cutime, cstime
            total += int(fields[11]) + int(fields[12]) + int(fields[13]) + int(fields[14])
    return total / tick


# where each step's lines are also written (Kaggle keeps /kaggle/working as the session's output: downloadable, and
# readable when the notebook's display has frozen while its cells ran on, 2026-12-26)
LOGS = Path("/kaggle/working/logs") if os.path.isdir("/kaggle/working") else Path("logs")


def _log_file(name: str | None, label: str = ""):
    """The log file for a step (``name``, such as "step-07") or one of its jobs; None without a name."""
    if not name:
        return None
    LOGS.mkdir(parents=True, exist_ok=True)
    safe = "".join(c if c.isalnum() or c in "-_" else "_" for c in label)
    return open(LOGS / (f"{name}.{safe}.log" if label else f"{name}.log"), "a", encoding="utf-8")


def gpus() -> list:
    """The GPUs jobs are spread over: NB_GPUS (comma-separated indices, for stand-ins in tests) where set, else
    nvidia-smi's indices; [None] where there are none (one slot: the machine as it is, CUDA_VISIBLE_DEVICES untouched)."""
    given = os.environ.get("NB_GPUS")
    if given is None:
        try:
            given = subprocess.run(["nvidia-smi", "--query-gpu=index", "--format=csv,noheader"], capture_output=True,
                                   text=True, encoding="utf-8", timeout=10, check=False).stdout.replace("\n", ",")
        except (OSError, subprocess.SubprocessError):
            given = ""
    return [g.strip() for g in given.split(",") if g.strip()] or [None]


def run_jobs(jobs: list[tuple[str, str]], devices: list | None = None, heartbeat: float = HEARTBEAT,
             log: str | None = None, skip: tuple | None = None) -> dict[str, int]:
    """Shell commands run side by side, one per device (``devices``, default ``gpus()``): each ``(label, command)`` run
    as ``run`` runs one (bash with pipefail, a process group of its own, DIAGNOSTICS, Quiet), pinned to its GPU through
    CUDA_VISIBLE_DEVICES; the next started as soon as a device frees, in order. With several jobs every line is labeled
    with its job and GPU, and each job's start and end are printed; a heartbeat line after each ``heartbeat`` seconds
    in which no job printed. Returns each label's exit code, in the order given. With ``skip`` (a failed gate's
    step and title, notebook_cells.Steps), nothing runs: a line says so and every job's code is 0 (the step records
    itself as skipped). Interrupted (the cell stopped), every
    running job's processes are killed before the interruption goes on. With ``log`` (a step's name), every line
    shown is also written to LOGS/<log>.log (as shown, jobs interleaved), and with several jobs each job's lines
    to LOGS/<log>.<label>.log as well."""
    if not jobs or len({label for label, _ in jobs}) != len(jobs):
        raise ValueError("run_jobs needs jobs with distinct labels")
    if skip:
        print(f"skipped: step {skip[0]} ({skip[1]}) failed, and a failure there decides the run", flush=True)
        return {label: 0 for label, _ in jobs}
    devices = gpus() if devices is None else list(devices)
    several = len(jobs) > 1
    pending, running, codes = list(jobs), {}, {}       # running: device -> (label, process, Quiet, started, cpu)
    lines: queue.Queue = queue.Queue()
    files = [_log_file(log)]
    out = Quiet(log=files[0])

    def where(label, device):
        return f"{label}, GPU {device}" if device is not None else label

    def start(device):
        label, command = pending.pop(0)
        env = dict(os.environ)
        for k, v in DIAGNOSTICS.items():
            env.setdefault(k, v)
        if device is not None:
            env["CUDA_VISIBLE_DEVICES"] = str(device)
        p = subprocess.Popen(["bash", "-o", "pipefail", "-c", command], stdout=subprocess.PIPE,
                             stderr=subprocess.STDOUT, text=True, encoding="utf-8", bufsize=1, errors="replace",
                             env=env, start_new_session=True)

        def read():
            for line in p.stdout:
                lines.put((device, line))
            lines.put((device, None))
        threading.Thread(target=read, daemon=True).start()
        if several:
            out.feed(f"> {where(label, device)}: started\n")
        job_log = _log_file(log, label) if several else files[0]
        if several:
            files.append(job_log)
        running[device] = (label, p, Quiet(label=f"[{where(label, device)}] " if several else "",
                                           log=[files[0], job_log] if several else files[0]),
                           time.time(), _cpu(p.pid) or 0.0)

    begun = last = time.time()
    try:
        while pending or running:
            for device in devices:
                if pending and device not in running:
                    start(device)
            try:
                device, line = lines.get(timeout=1)
            except queue.Empty:
                if time.time() - last >= heartbeat:
                    parts = []
                    for d, (label, p, q, started, cpu_last) in list(running.items()):
                        cpu = _cpu(p.pid)
                        if cpu is not None:            # never below what was counted: a child orphaned to init
                            cpu = max(cpu, cpu_last)   # takes its time out of the group
                        used = "" if cpu is None else f"; its CPU {cpu - cpu_last:.0f} s in {time.time() - last:.0f} s"
                        running[d] = (label, p, q, started, cpu if cpu is not None else cpu_last)
                        parts.append(f"{where(label, d)} {(time.time() - started) / 60:.1f} min in{used}" if several
                                     else f"{(time.time() - begun) / 60:.1f} min in, {time.time() - last:.0f} s "
                                          f"without a line{used}")
                    gap = f"; {time.time() - last:.0f} s without a line" if several else ""
                    out.feed(f". still running: {' | '.join(parts)}{gap}; {_gpu()}\n")
                    last = time.time()
                continue
            label, p, q, started, _ = running[device]
            if line is not None:
                q.feed(line)
                last = time.time()
                continue
            q.end()
            codes[label] = p.wait()
            del running[device]
            if several:
                how = "ok" if codes[label] == 0 else f"FAILED (exit code {codes[label]})"
                out.feed(f"> {where(label, device)}: {how} in {(time.time() - started) / 60:.1f} min\n")
        return {label: codes[label] for label, _ in jobs}
    except BaseException:
        for _, p, _, _, _ in running.values():
            try:
                os.killpg(p.pid, signal.SIGKILL)                    # nothing left running on any GPU
            except OSError:
                pass
        raise
    finally:
        for f in files:
            if f is not None:
                f.close()


def run(command: str, heartbeat: float = HEARTBEAT, log: str | None = None, skip: tuple | None = None) -> int:
    """``command`` run by bash with pipefail in a process group of its own, DIAGNOSTICS in its environment, its output
    (stderr with stdout, in order) passed through Quiet as it comes, a heartbeat line after each ``heartbeat`` seconds
    of silence; its exit code. Interrupted (the cell stopped), its processes are killed before the interruption goes
    on. (run_jobs with one job, on the machine as it is.)"""
    return run_jobs([("", command)], [None], heartbeat, log, skip)[""]
