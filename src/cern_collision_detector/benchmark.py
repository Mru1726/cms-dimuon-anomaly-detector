"""Simple performance benchmark: pure-Python loop vs. vectorized NumPy."""

import time
import numpy as np
import pandas as pd

from cern_collision_detector.kinematics import (
    compute_invariant_mass,
    compute_invariant_mass_loop,
)


def benchmark_invariant_mass(df: pd.DataFrame) -> dict:
    """Times pure-Python loop vs. vectorized NumPy invariant mass computation."""
    t0 = time.perf_counter()
    loop_masses = compute_invariant_mass_loop(df)
    loop_sec = time.perf_counter() - t0

    t1 = time.perf_counter()
    vec_masses = compute_invariant_mass(df)
    vec_sec = time.perf_counter() - t1

    max_diff = float(np.max(np.abs(loop_masses - vec_masses)))
    speedup = loop_sec / vec_sec if vec_sec > 0 else float("inf")

    return {
        "n_events": len(df),
        "loop_seconds": loop_sec,
        "numpy_seconds": vec_sec,
        "speedup": speedup,
        "max_abs_diff": max_diff,
    }
