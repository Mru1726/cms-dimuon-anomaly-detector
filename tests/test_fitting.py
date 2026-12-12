import numpy as np

from cern_collision_detector.fitting import fit_resonance_peak


def test_fit_resonance_peak_recovers_synthetic_peak():
    rng = np.random.default_rng(123)
    signal = rng.normal(loc=91.2, scale=2.0, size=6000)
    background = rng.uniform(80.0, 102.0, size=2000)
    masses = np.concatenate([signal, background])

    res = fit_resonance_peak(
        masses, fit_range=(80.0, 102.0), initial_mean=91.0, initial_sigma=2.5, bins=44
    )
    assert abs(res["mean"] - 91.2) < 0.2
    assert abs(res["sigma"] - 2.0) < 0.2
    assert res["chi2_ndf"] > 0.0
