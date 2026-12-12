"""CERN CMS dimuon collision analysis and anomaly detection package."""

from cern_collision_detector.anomaly import (
    MASS_AWARE_FEATURES,
    TOPOLOGY_FEATURES,
    detect_anomalies,
)
from cern_collision_detector.data import download_data, load_events, split_by_charge
from cern_collision_detector.fitting import (
    RESONANCE_SPECS,
    fit_resonance_peak,
    gaussian_plus_linear,
)
from cern_collision_detector.kinematics import (
    add_kinematic_features,
    compute_invariant_mass,
    compute_invariant_mass_loop,
    wrap_delta_phi,
)
from cern_collision_detector.plotting import plot_spectrum_and_anomalies

__all__ = [
    "MASS_AWARE_FEATURES",
    "RESONANCE_SPECS",
    "TOPOLOGY_FEATURES",
    "add_kinematic_features",
    "compute_invariant_mass",
    "compute_invariant_mass_loop",
    "detect_anomalies",
    "download_data",
    "fit_resonance_peak",
    "gaussian_plus_linear",
    "load_events",
    "plot_spectrum_and_anomalies",
    "split_by_charge",
    "wrap_delta_phi",
]
