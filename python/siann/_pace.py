"""GPU calls sized by time as well as by memory. An operating system ends a GPU command that runs too long (macOS
after a few seconds), and a slow GPU, such as a virtual machine's, can take that long on a call a fast one
finishes in milliseconds. Each GPU search is split into calls of at most ``TARGET`` seconds, by the fastest rate
measured in this process for that kind of work; a kind's first call is small, so that no call is sized before a
rate is known. Splitting never changes results (each query's neighbors depend on it alone)."""
import threading
import time

TARGET = 0.5             # seconds a GPU call is sized for (macOS stops a command after several)
FIRST = 16               # items in a kind's first call, before its rate is known

_rates: dict = {}        # kind -> the fastest rate measured, units of work per second
_lock = threading.Lock()


def items(kind, per_item: float, most: int) -> int:
    """How many items (queries) the next call of ``kind`` should take: at most ``most``, and as many as fit in
    TARGET seconds at the fastest rate measured, ``per_item`` units of work each; FIRST before any rate."""
    rate = _rates.get(kind)
    if rate is None:
        return max(1, min(most, FIRST))
    return max(1, min(most, int(TARGET * rate / max(per_item, 1e-9))))


def record(kind, work: float, seconds: float) -> None:
    """A finished call of ``kind``: ``work`` units in ``seconds``; the fastest rate is kept, since a slow
    call (a kernel compiled, the GPU busy elsewhere) can only understate it."""
    if seconds <= 0:
        return
    with _lock:
        _rates[kind] = max(_rates.get(kind, 0.0), work / seconds)


def paced(kind, n_items: int, per_item: float, most: int, call) -> list:
    """``call(start, stop)`` over [0, n_items) in calls sized by ``items``, each timed and recorded; the
    calls' results in order. ``call`` must finish its GPU work before returning (evaluate, synchronize)."""
    out, start = [], 0
    while start < n_items:
        stop = min(n_items, start + items(kind, per_item, most))
        t = time.perf_counter()
        out.append(call(start, stop))
        record(kind, (stop - start) * per_item, time.perf_counter() - t)
        start = stop
    return out
