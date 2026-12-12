"""Resonance peak fitting against PDG reference masses."""

import numpy as np
from scipy.optimize import curve_fit

# (display_name, fit_range_gev, initial_mean_gev, initial_sigma_gev, pdg_mass_gev)
RESONANCE_SPECS = [
    ("J/psi Meson", (2.85, 3.35), 3.097, 0.05, 3.0969),
    ("Upsilon Meson", (9.00, 10.00), 9.460, 0.15, 9.4603),
    ("Z Boson", (80.0, 102.0), 91.19, 2.50, 91.1876),
]


def gaussian_plus_linear(x: np.ndarray, amp: float, mean: float, sigma: float, c0: float, c1: float) -> np.ndarray:
    """Gaussian resonance peak on top of a linear combinatorial background."""
    return amp * np.exp(-0.5 * ((x - mean) / sigma) ** 2) + c0 + c1 * x


def fit_resonance_peak(
    masses: np.ndarray,
    fit_range: tuple[float, float],
    initial_mean: float,
    initial_sigma: float,
    bins: int = 50,
) -> dict:
    """
    Fits a Gaussian + linear background to binned invariant mass data.
    Returns fitted mass, width, parameter uncertainties, and reduced chi-squared.
    """
    low, high = fit_range
    window_masses = masses[(masses >= low) & (masses <= high)]
    counts, edges = np.histogram(window_masses, bins=bins, range=(low, high))
    centers = 0.5 * (edges[:-1] + edges[1:])
    errors = np.sqrt(np.maximum(counts, 1.0))

    p0 = [float(counts.max()), initial_mean, initial_sigma, float(np.min(counts)), 0.0]
    bounds = (
        [0.0, low, 0.01, -np.inf, -np.inf],
        [np.inf, high, (high - low), np.inf, np.inf],
    )

    popt, pcov = curve_fit(
        gaussian_plus_linear,
        centers,
        counts,
        p0=p0,
        sigma=errors,
        absolute_sigma=True,
        bounds=bounds,
        maxfev=10000,
    )
    perr = np.sqrt(np.diag(pcov))
    residuals = (counts - gaussian_plus_linear(centers, *popt)) / errors
    ndf = max(len(counts) - len(popt), 1)
    chi2_ndf = float(np.sum(residuals**2) / ndf)

    return {
        "mean": float(popt[1]),
        "mean_err": float(perr[1]),
        "sigma": float(popt[2]),
        "sigma_err": float(perr[2]),
        "chi2_ndf": chi2_ndf,
        "centers": centers,
        "fitted_curve": gaussian_plus_linear(centers, *popt),
    }
