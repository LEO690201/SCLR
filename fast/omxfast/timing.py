"""CUDA-event based latency attribution.

Usage::

    timer = ModuleTimer(model).attach()
    with torch.inference_mode():
        model(batch)
    print(timer.report())

The reported ``ms`` is **exclusive self time**: when one profiled module is
nested inside another (e.g. a backbone block inside ``net.backbone``), the
child's time is subtracted from the parent's, so the numbers add up to the
total covered by the profiled set.
"""

from __future__ import annotations

import time
from collections import OrderedDict

import torch


class _Acc:
    __slots__ = ("exclusive_ms", "calls")

    def __init__(self):
        self.exclusive_ms = 0.0
        self.calls = 0


class ModuleTimer:
    DEFAULT_NAMES = [
        "net.backbone",
        "net.head",
        "net.cam_dec",
        "net.st_mod",
        "net.offset_head",
        "net.trajectory_mod",
    ]

    def __init__(self, root: torch.nn.Module, names: list[str] | None = None):
        self.root = root
        self.names = names or list(self.DEFAULT_NAMES)
        self._mods: OrderedDict[str, torch.nn.Module] = OrderedDict()
        self._handles = []
        self._acc: dict[str, _Acc] = OrderedDict()
        # stack of [name, start_event, child_ms, end_event]
        self._stack: list[list] = []
        self._pending: list[list] = []

    # -- lifecycle ---------------------------------------------------------
    def attach(self):
        for name in self.names:
            mod = self.root
            try:
                for p in name.split("."):
                    mod = getattr(mod, p)
            except AttributeError:
                continue
            self._mods[name] = mod
            self._acc[name] = _Acc()
            self._handles.append(mod.register_forward_pre_hook(self._pre(name), with_kwargs=True))
            self._handles.append(mod.register_forward_hook(self._post(name)))
        return self

    def detach(self):
        for h in self._handles:
            h.remove()
        self._handles.clear()

    # -- hooks -------------------------------------------------------------
    def _pre(self, name):
        def hook(module, args, kwargs):
            start = torch.cuda.Event(enable_timing=True)
            start.record()
            self._stack.append([name, start, 0.0, None])

        return hook

    def _post(self, name):
        def hook(module, args, output):
            if not self._stack:
                return
            entry = self._stack.pop()
            end = torch.cuda.Event(enable_timing=True)
            end.record()
            entry[3] = end
            self._pending.append(entry)

        return hook

    # -- reporting ---------------------------------------------------------
    def report(self, sync: bool = True) -> dict:
        if sync:
            torch.cuda.synchronize()
        # Replay in completion order to attribute nesting correctly.
        for entry in getattr(self, "_pending", []):
            name, start, child_ms, end = entry
            elapsed = start.elapsed_time(end)
            acc = self._acc.get(name)
            if acc is not None:
                acc.exclusive_ms += max(elapsed - child_ms, 0.0)
                acc.calls += 1
            if self._stack:
                self._stack[-1][2] += elapsed
        self._pending = []
        total = sum(v.exclusive_ms for v in self._acc.values())
        out = {}
        for k, v in self._acc.items():
            out[k] = {
                "ms": v.exclusive_ms,
                "pct_of_profiled": (100.0 * v.exclusive_ms / total) if total else 0.0,
                "calls": v.calls,
            }
        return out

    def reset(self):
        for k in self._acc:
            self._acc[k] = _Acc()
        self._pending = []
        self._stack = []


class WallClock:
    """CUDA-synchronised wall clock for end-to-end measurements."""

    def __init__(self):
        self.times: list[float] = []

    def __enter__(self):
        torch.cuda.synchronize()
        self._t0 = time.perf_counter()
        return self

    def __exit__(self, *exc):
        torch.cuda.synchronize()
        self.times.append(time.perf_counter() - self._t0)
        return False

    def stats(self) -> dict:
        import statistics

        if not self.times:
            return {}
        t = sorted(self.times)
        return {
            "n": len(t),
            "mean_ms": 1000.0 * statistics.fmean(t),
            "median_ms": 1000.0 * statistics.median(t),
            "min_ms": 1000.0 * t[0],
            "max_ms": 1000.0 * t[-1],
            "all_ms": [1000.0 * x for x in self.times],
        }


def peak_memory_gb() -> float:
    return torch.cuda.max_memory_allocated() / 1024**3
