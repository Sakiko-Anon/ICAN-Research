"""Backend registry and interfaces."""

from motionbridge.backends.base import BackendCapabilities, MotionBackend
from motionbridge.backends.deterministic import DeterministicBackend
from motionbridge.backends.topx import TopXAdapter
from motionbridge.backends.unimate import UniMateAdapter

BACKENDS: dict[str, type[MotionBackend]] = {
    "deterministic": DeterministicBackend,
    "unimate": UniMateAdapter,
    "topx": TopXAdapter,
}


def get_backend(name: str) -> MotionBackend:
    key = name.lower()
    if key not in BACKENDS:
        raise ValueError(f"Unknown backend {name!r}; available: {sorted(BACKENDS.keys())}")
    return BACKENDS[key]()


__all__ = [
    "BackendCapabilities",
    "MotionBackend",
    "DeterministicBackend",
    "UniMateAdapter",
    "TopXAdapter",
    "BACKENDS",
    "get_backend",
]
