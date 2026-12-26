"""A pytest plugin every notebook's tests load (``-p gpu_skips``, added by notebook_cells.pytest_flags): where the
machine has an NVIDIA GPU (``nvidia-smi -L`` lists one), a test skipped for want of one fails the run, naming the tests,
their reasons and what PyTorch reports about CUDA. On 2026-12-26 every test of test_torch_nvidia.py skipped on a T4
("PyTorch's NVIDIA path is not active") and the step still passed. Skips for other reasons (no Apple GPU, a rule the
metric does not have) are left alone; on a machine without an NVIDIA GPU the plugin does nothing."""
import re
import shutil
import subprocess

# skip reasons that mean "no NVIDIA GPU here"
GPU_REASON = re.compile(r"NVIDIA path is not active|no CUDA|no NVIDIA|no GPU available|CUDA (is )?not available", re.IGNORECASE)
_skipped: list[tuple[str, str]] = []


def gpus() -> int:
    """How many GPUs nvidia-smi lists (0 where it is missing)."""
    if shutil.which("nvidia-smi") is None:
        return 0
    r = subprocess.run(["nvidia-smi", "-L"], capture_output=True, text=True, encoding="utf-8", check=False)
    return sum(1 for line in r.stdout.splitlines() if line.startswith("GPU "))


def _cuda() -> str:
    try:
        import torch
        return (f"PyTorch {torch.__version__} (CUDA build {torch.version.cuda}): torch.cuda.is_available() "
                f"{torch.cuda.is_available()}, {torch.cuda.device_count()} devices")
    except Exception as e:  # noqa: BLE001 (the report says what failed)
        return f"PyTorch fails to import: {type(e).__name__}: {e}"


def pytest_runtest_logreport(report):
    if report.skipped and not hasattr(report, "wasxfail"):
        reason = report.longrepr[2] if isinstance(report.longrepr, tuple) else str(report.longrepr)
        _skipped.append((report.nodeid, str(reason)))


def pytest_sessionfinish(session, exitstatus):
    n = gpus()
    bad = [(node, reason) for node, reason in _skipped if GPU_REASON.search(reason)]
    if not n or not bad:
        return
    tr = session.config.pluginmanager.get_plugin("terminalreporter")
    say = tr.write_line if tr is not None else print
    say(f"GPU TESTS SKIPPED ON A GPU MACHINE: nvidia-smi lists {n} GPU(s), yet {len(bad)} test(s) skipped for want "
        f"of one; {_cuda()}")
    for node, reason in bad[:10]:
        say(f"  {node}: {reason}")
    if len(bad) > 10:
        say(f"  ... and {len(bad) - 10} more")
    session.exitstatus = 1
