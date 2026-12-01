"""Arguments renamed in siann 1.0, refused under their old names with a message saying the new one."""
from __future__ import annotations

import functools


def renamed_gpu(fn):
    """Refuses ``gpu=``, the name ``backend=`` had before siann 1.0, with a message saying so."""
    @functools.wraps(fn)
    def call(*args, **kwargs):
        if "gpu" in kwargs:
            raise TypeError(f'{fn.__qualname__.removesuffix(".__init__")}() takes backend= ("auto", "mlx" or "torch"), which was called gpu= '
                            "before siann 1.0")
        return fn(*args, **kwargs)
    return call
