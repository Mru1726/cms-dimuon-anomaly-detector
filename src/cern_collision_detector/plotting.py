"""Visualization helpers for dimuon invariant mass spectra and anomalies."""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


def plot_spectrum_and_anomalies(
    opp_sign_df: pd.DataFrame,
    same_sign_df: pd.DataFrame,
    topo_anom: pd.DataFrame,
    mass_anom: pd.DataFrame,
    fit_results: dict,
    output_plot: str = "cms_dimuon_spectrum.png",
) -> str:
    """Generates a 2-panel log-log plot comparing spectrum/background and anomaly models."""
    fig, (ax1, ax2) = plt.subplots(
        2, 1, figsize=(10, 9), sharex=True, gridspec_kw={"height_ratios": [1.3, 1.0]}
    )
    bins = np.logspace(0, 2.2, 200)

    ax1.hist(
        opp_sign_df["InvariantMass"],
        bins=bins,
        histtype="stepfilled",
        color="#1f77b4",
        alpha=0.65,
        label=r"Opposite-Sign ($\mu^+\mu^-$)",
    )
    if len(same_sign_df) > 0:
        ax1.hist(
            same_sign_df["InvariantMass"],
            bins=bins,
            histtype="step",
            color="#7f7f7f",
            linewidth=1.3,
            label=r"Same-Sign Control ($\mu^\pm\mu^\pm$)",
        )
    ax1.set_yscale("log")
    ax1.set_ylabel("Event Count (Log Scale)", fontsize=11)
    ax1.set_title(
        "CERN CMS Open Data: Dimuon Spectrum, Background Control & Anomaly Comparison",
        fontsize=13,
        fontweight="bold",
    )
    ax1.grid(True, which="both", ls="--", alpha=0.4)
    ax1.legend(frameon=True, fontsize=10)

    ax1.annotate(
        rf"$J/\psi$ ({fit_results['J/psi Meson']['mean']:.2f} GeV)",
        xy=(3.1, 800),
        xytext=(1.8, 3500),
        arrowprops=dict(facecolor="black", shrink=0.05, width=1, headwidth=5),
        fontsize=9,
        fontweight="bold",
    )
    ax1.annotate(
        rf"$\Upsilon$ ({fit_results['Upsilon Meson']['mean']:.2f} GeV)",
        xy=(9.5, 300),
        xytext=(12, 1500),
        arrowprops=dict(facecolor="black", shrink=0.05, width=1, headwidth=5),
        fontsize=9,
        fontweight="bold",
    )
    ax1.annotate(
        rf"$Z$ ({fit_results['Z Boson']['mean']:.2f} GeV)",
        xy=(91.2, 400),
        xytext=(45, 1800),
        arrowprops=dict(facecolor="black", shrink=0.05, width=1, headwidth=5),
        fontsize=9,
        fontweight="bold",
    )

    ax2.hist(
        topo_anom["InvariantMass"],
        bins=bins,
        histtype="step",
        color="#2ca02c",
        linewidth=1.6,
        label="Topology-Only Anomalies (no mass feature)",
    )
    ax2.hist(
        mass_anom["InvariantMass"],
        bins=bins,
        histtype="step",
        color="#d62728",
        linewidth=1.6,
        linestyle="--",
        label=r"Mass-Aware Anomalies (includes $M_{\mu\mu}$)",
    )
    ax2.set_xscale("log")
    ax2.set_yscale("log")
    ax2.set_xlabel(r"Dimuon Invariant Mass $M_{\mu\mu}$ [GeV/$c^2$] (Log Scale)", fontsize=11)
    ax2.set_ylabel("Anomaly Count (Log Scale)", fontsize=11)
    ax2.grid(True, which="both", ls="--", alpha=0.4)
    ax2.legend(frameon=True, fontsize=10)

    plt.tight_layout()
    plt.savefig(output_plot, dpi=300)
    plt.close(fig)
    return output_plot
