"""Measure memory so we can report peak usage of model runs on an 8 GB laptop."""

import re
import resource
import subprocess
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


def parse_swapusage(text: str) -> float:
    """Read the 'used' MB out of macOS `sysctl -n vm.swapusage` output.

    Example input: 'total = 14336.00M  used = 13710.25M  free = 625.75M  (encrypted)'.
    """
    match = re.search(r"used = ([\d.]+)M", text)
    if match is None:
        raise ValueError(f"cannot read swap usage from {text!r}")
    return float(match.group(1))


def parse_vm_stat(text: str) -> dict[str, float]:
    """Read free and inactive (reclaimable) memory in MB from macOS `vm_stat` output."""
    page = re.search(r"page size of (\d+) bytes", text)
    size = int(page.group(1)) if page else 16384
    values = {}
    for key, label in (("free", "Pages free"), ("inactive", "Pages inactive")):
        found = re.search(rf"{label}:\s+(\d+)", text)
        values[key] = int(found.group(1)) * size / (1024 * 1024) if found else 0.0
    return values


def system_memory_mb() -> dict[str, float] | None:
    """Return {'swap_used', 'free', 'inactive'} in MB on macOS, or None elsewhere.

    Used as a safety gate before loading a second model on the 8 GB laptop.
    """
    if sys.platform != "darwin":
        return None
    swap = subprocess.run(
        ["sysctl", "-n", "vm.swapusage"], capture_output=True, text=True, check=True
    ).stdout
    vm = subprocess.run(["vm_stat"], capture_output=True, text=True, check=True).stdout
    return {"swap_used": parse_swapusage(swap), **parse_vm_stat(vm)}
