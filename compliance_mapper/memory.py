"""Measure memory so we can report peak usage of model runs on an 8 GB laptop."""

import resource
import sys


def peak_rss_mb() -> float:
    """Return this process's peak resident memory in MB.

    ru_maxrss is in bytes on macOS and in kilobytes on Linux, hence the branch.
    """
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    divisor = 1024 * 1024 if sys.platform == "darwin" else 1024
    return peak / divisor


def mps_allocated_mb() -> float | None:
    """Return memory currently held by PyTorch's MPS (Apple GPU) driver in MB, or None.

    On Apple Silicon the GPU shares RAM with the CPU, and this memory is not fully
    counted in RSS, so we report it separately.
    """
    try:
        import torch
    except ImportError:
        return None
    if not torch.backends.mps.is_available():
        return None
    return float(torch.mps.driver_allocated_memory()) / (1024 * 1024)
