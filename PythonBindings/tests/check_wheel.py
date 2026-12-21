"""Verify the installed extension and its backend without creating a GPU device."""

import ctypes
import sys
from pathlib import Path

import lcs_py


def main():
    root = Path(lcs_py.__file__).resolve().parent
    backend = "metal" if sys.platform == "darwin" else "vk"
    suffix = ".dll" if sys.platform == "win32" else ".so"
    modules = list(root.glob(f"*luisa-backend-{backend}{suffix}"))
    if len(modules) != 1:
        raise RuntimeError(f"Expected one {backend} module in {root}, found {modules}")
    ctypes.CDLL(str(modules[0]))
    print(f"Loaded {lcs_py.NewtonSolver.__name__} and {modules[0].name}")


if __name__ == "__main__":
    main()
