"""Relativistic kinematics and periodicity-safe dimuon feature engineering."""

import math
import numpy as np
import pandas as pd


def wrap_delta_phi(dphi: np.ndarray | float) -> np.ndarray | float:
    """Wraps azimuthal angle difference into [-pi, pi]."""
    return (dphi + np.pi) % (2 * np.pi) - np.pi


def compute_invariant_mass(df: pd.DataFrame) -> np.ndarray:
    """
    Computes relativistic invariant mass M of two muons in natural units (GeV/c^2):
    M = sqrt( 2 * pt1 * pt2 * (cosh(eta1 - eta2) - cos(phi1 - phi2)) )
    """
    pt1, eta1, phi1 = df["pt1"].values, df["eta1"].values, df["phi1"].values
    pt2, eta2, phi2 = df["pt2"].values, df["eta2"].values, df["phi2"].values

    deta = eta1 - eta2
    dphi = wrap_delta_phi(phi1 - phi2)

    m2 = 2.0 * pt1 * pt2 * (np.cosh(deta) - np.cos(dphi))
    m2 = np.maximum(m2, 0.0)
    return np.sqrt(m2)


def compute_invariant_mass_loop(df: pd.DataFrame) -> np.ndarray:
    """
    Pure-Python loop implementation of dimuon invariant mass.
    Used as a baseline for benchmarking against vectorized NumPy.
    """
    pt1 = df["pt1"].tolist()
    eta1 = df["eta1"].tolist()
    phi1 = df["phi1"].tolist()
    pt2 = df["pt2"].tolist()
    eta2 = df["eta2"].tolist()
    phi2 = df["phi2"].tolist()

    masses = np.empty(len(pt1), dtype=np.float64)
    for i in range(len(pt1)):
        deta = eta1[i] - eta2[i]
        dphi = (phi1[i] - phi2[i] + math.pi) % (2.0 * math.pi) - math.pi
        m2 = 2.0 * pt1[i] * pt2[i] * (math.cosh(deta) - math.cos(dphi))
        masses[i] = math.sqrt(m2 if m2 > 0.0 else 0.0)
    return masses


def add_kinematic_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Adds physically meaningful, periodicity-safe dimuon kinematic features:
      - delta_eta: |eta1 - eta2|
      - delta_phi: wrapped |phi1 - phi2| in [0, pi]
      - delta_R: angular separation sqrt(delta_eta^2 + delta_phi^2)
      - pt_pair: transverse momentum of the dimuon system
      - pt_ratio: min(pt1, pt2) / max(pt1, pt2) in [0, 1]
    """
    out = df.copy()
    deta = out["eta1"].values - out["eta2"].values
    dphi = wrap_delta_phi(out["phi1"].values - out["phi2"].values)

    out["delta_eta"] = np.abs(deta)
    out["delta_phi"] = np.abs(dphi)
    out["delta_R"] = np.sqrt(deta**2 + dphi**2)

    px_pair = out["pt1"].values * np.cos(out["phi1"].values) + out["pt2"].values * np.cos(out["phi2"].values)
    py_pair = out["pt1"].values * np.sin(out["phi1"].values) + out["pt2"].values * np.sin(out["phi2"].values)
    out["pt_pair"] = np.sqrt(px_pair**2 + py_pair**2)

    pt_max = np.maximum(out["pt1"].values, out["pt2"].values)
    pt_min = np.minimum(out["pt1"].values, out["pt2"].values)
    out["pt_ratio"] = np.where(pt_max > 0, pt_min / pt_max, 0.0)
    return out
