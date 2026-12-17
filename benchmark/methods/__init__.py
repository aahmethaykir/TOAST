"""Dehazing methods used by the benchmark harness.

Each module exposes a ``build(device)`` factory that returns a callable taking a
BGR ``np.uint8`` image and returning a dehazed BGR ``np.uint8`` image.
"""
