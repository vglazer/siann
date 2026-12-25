"""How a notebook's shell steps run their commands (notebook_cells.Steps writes this file into every notebook, and
each shell step calls ``run``): the command's output passed through line by line as it comes, each line stamped with
the time of day (UTC), less the known noise
of the platforms' libraries, its exit code returned. Only named, known noise is left out; errors and every other
line pass through.

    from notebook_run import run
    _exit_code = run("python -u nvidia_hnsw_cuvs.py compare")
"""
import subprocess
import sys
import time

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


def run(command: str) -> int:
    """``command`` run by the shell, its output (stderr with stdout, in order) passed through Quiet as it comes;
    its exit code."""
    q = Quiet()
    with subprocess.Popen(command, shell=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                          bufsize=1, errors="replace") as p:
        for line in p.stdout:
            q.feed(line)
    q.end()
    return p.returncode
