"""omxfast: a clean benchmarking / research harness for OmniX inference acceleration.

Layout
------
omxfast.data        TAPVid-3D clip loading (DriveTrack / PStudio / ADT).
omxfast.model       OmniX release model construction (config + checkpoint).
omxfast.metrics     TAPVid-3D metrics + trajectory sampling.
omxfast.worldtrack  WorldTrack / 4RC protocol == the one OmniX reports.
omxfast.timing      CUDA-event based per-module latency attribution.
"""

__all__ = ["data", "model", "metrics", "worldtrack", "timing"]
