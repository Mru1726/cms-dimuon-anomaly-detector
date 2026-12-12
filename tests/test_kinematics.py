import numpy as np
import pandas as pd

from cern_collision_detector.kinematics import (
    add_kinematic_features,
    compute_invariant_mass,
    compute_invariant_mass_loop,
    wrap_delta_phi,
)


def test_wrap_delta_phi_across_boundary():
    dphi = wrap_delta_phi(np.array([3.1 - (-3.1), -3.1 - 3.1, 0.0]))
    assert np.all(dphi >= -np.pi) and np.all(dphi <= np.pi)
    assert np.isclose(abs(dphi[0]), 2 * np.pi - 6.2, atol=1e-9)
    assert np.isclose(abs(dphi[1]), 2 * np.pi - 6.2, atol=1e-9)
    assert np.isclose(dphi[2], 0.0)


def test_compute_invariant_mass_back_to_back():
    df = pd.DataFrame(
        {
            "pt1": [45.0],
            "eta1": [0.0],
            "phi1": [0.0],
            "pt2": [45.0],
            "eta2": [0.0],
            "phi2": [np.pi],
        }
    )
    mass = compute_invariant_mass(df)
    assert np.isclose(mass[0], 90.0, atol=1e-9)


def test_loop_matches_vectorized():
    rng = np.random.default_rng(42)
    n = 200
    df = pd.DataFrame(
        {
            "pt1": rng.uniform(2.0, 80.0, n),
            "eta1": rng.uniform(-2.4, 2.4, n),
            "phi1": rng.uniform(-np.pi, np.pi, n),
            "pt2": rng.uniform(2.0, 80.0, n),
            "eta2": rng.uniform(-2.4, 2.4, n),
            "phi2": rng.uniform(-np.pi, np.pi, n),
        }
    )
    vec = compute_invariant_mass(df)
    loop = compute_invariant_mass_loop(df)
    assert np.allclose(vec, loop, atol=1e-12)


def test_add_kinematic_features():
    df = pd.DataFrame(
        {
            "pt1": [30.0, 20.0],
            "eta1": [0.0, 1.0],
            "phi1": [0.0, 3.0],
            "pt2": [30.0, 40.0],
            "eta2": [0.0, 1.0],
            "phi2": [np.pi, -3.0],
        }
    )
    out = add_kinematic_features(df)
    assert np.isclose(out.loc[0, "pt_pair"], 0.0, atol=1e-9)
    assert np.isclose(out.loc[0, "pt_ratio"], 1.0)
    assert np.isclose(out.loc[0, "delta_phi"], np.pi)
    assert np.isclose(out.loc[1, "pt_ratio"], 0.5)
    assert np.isclose(out.loc[1, "delta_phi"], 2 * np.pi - 6.0, atol=1e-9)
    assert np.isclose(out.loc[1, "delta_R"], out.loc[1, "delta_phi"], atol=1e-9)
