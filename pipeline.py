"""
CERN CMS Open Data - Muon Collision Event Processing & Anomaly Detection CLI
Dataset: Official CERN Open Data - CMS Dimuon Events (http://opendata.cern.ch/record/545)
"""

import argparse
import os
import sys

# Allow running directly without editable install
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "src"))

from cern_collision_detector.anomaly import (  # noqa: E402
    MASS_AWARE_FEATURES,
    TOPOLOGY_FEATURES,
    detect_anomalies,
)
from cern_collision_detector.benchmark import benchmark_invariant_mass  # noqa: E402
from cern_collision_detector.data import (  # noqa: E402
    DEFAULT_DATA_FILE,
    download_data,
    load_events,
    split_by_charge,
)
from cern_collision_detector.fitting import RESONANCE_SPECS, fit_resonance_peak  # noqa: E402
from cern_collision_detector.kinematics import (  # noqa: E402
    add_kinematic_features,
    compute_invariant_mass,
)
from cern_collision_detector.plotting import plot_spectrum_and_anomalies  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="CERN CMS Dimuon Collision Analysis & Anomaly Detection Pipeline"
    )
    parser.add_argument(
        "--data-file",
        default=DEFAULT_DATA_FILE,
        help="Path to CMS dimuon CSV file (downloaded automatically if missing).",
    )
    parser.add_argument(
        "--output-plot",
        default="cms_dimuon_spectrum.png",
        help="Output path for the invariant mass & anomaly spectrum plot.",
    )
    parser.add_argument(
        "--contamination",
        type=float,
        default=0.01,
        help="IsolationForest outlier fraction (default: 0.01).",
    )
    parser.add_argument(
        "--benchmark",
        action="store_true",
        help="Run pure-Python loop vs. vectorized NumPy invariant-mass benchmark.",
    )
    return parser.parse_args()


def run_pipeline(
    data_file: str = DEFAULT_DATA_FILE,
    output_plot: str = "cms_dimuon_spectrum.png",
    contamination: float = 0.01,
    run_benchmark: bool = False,
) -> None:
    download_data(data_file=data_file)
    print("Loading collision event records...")
    df = load_events(data_file=data_file)
    print(f"Total raw events loaded: {len(df):,}")

    if run_benchmark:
        bench = benchmark_invariant_mass(df)
        print("\n--- Invariant Mass Computation Benchmark ---")
        print(f"  • Events processed : {bench['n_events']:,}")
        print(f"  • Pure-Python loop : {bench['loop_seconds']:.4f} s")
        print(f"  • Vectorized NumPy : {bench['numpy_seconds']:.4f} s")
        print(f"  • Speedup          : {bench['speedup']:.1f}x (max diff: {bench['max_abs_diff']:.2e})")

    df["InvariantMass"] = compute_invariant_mass(df)
    df = add_kinematic_features(df)

    opp_sign_df, same_sign_df = split_by_charge(df)
    opp_sign_df = opp_sign_df.dropna(subset=MASS_AWARE_FEATURES).reset_index(drop=True)

    print(f"Opposite-charge dimuon events (Q1*Q2 == -1): {len(opp_sign_df):,}")
    if len(same_sign_df) > 0:
        print(f"Same-charge control events   (Q1*Q2 == +1): {len(same_sign_df):,}")

    print("\n--- Fitted CERN Physical Particle Peaks vs. PDG Reference ---")
    fit_results = {}
    for name, m_range, init_m, init_s, pdg_m in RESONANCE_SPECS:
        res = fit_resonance_peak(opp_sign_df["InvariantMass"].values, m_range, init_m, init_s)
        fit_results[name] = res
        print(
            f"  • {name:14s}: M = {res['mean']:.3f} ± {res['mean_err']:.3f} GeV "
            f"(PDG: {pdg_m:.3f} GeV), width σ = {res['sigma']:.3f} GeV, χ²/ndf = {res['chi2_ndf']:.2f}"
        )

    print(f"\nTraining Isolation Forest Anomaly Detectors ({contamination * 100:.1f}% contamination)...")
    topo_labels, topo_scores = detect_anomalies(
        opp_sign_df, TOPOLOGY_FEATURES, contamination=contamination
    )
    mass_labels, mass_scores = detect_anomalies(
        opp_sign_df, MASS_AWARE_FEATURES, contamination=contamination
    )

    opp_sign_df["anomaly_topo"] = topo_labels
    opp_sign_df["score_topo"] = topo_scores
    opp_sign_df["anomaly_mass"] = mass_labels
    opp_sign_df["score_mass"] = mass_scores

    topo_anom = opp_sign_df[opp_sign_df["anomaly_topo"] == -1]
    mass_anom = opp_sign_df[opp_sign_df["anomaly_mass"] == -1]
    both_anom = opp_sign_df[
        (opp_sign_df["anomaly_topo"] == -1) & (opp_sign_df["anomaly_mass"] == -1)
    ]

    overlap_pct = 100.0 * len(both_anom) / max(len(topo_anom), 1)
    print(f"  • Topology-only anomalies : {len(topo_anom):,} (median M = {topo_anom['InvariantMass'].median():.2f} GeV)")
    print(f"  • Mass-aware anomalies    : {len(mass_anom):,} (median M = {mass_anom['InvariantMass'].median():.2f} GeV)")
    print(f"  • Overlap between models  : {len(both_anom):,} events ({overlap_pct:.1f}%)")

    print("\nGenerating invariant mass spectrum & anomaly comparison plot...")
    saved_path = plot_spectrum_and_anomalies(
        opp_sign_df, same_sign_df, topo_anom, mass_anom, fit_results, output_plot=output_plot
    )
    print(f"Saved spectrum plot to {saved_path}")
    print("\nPipeline execution completed successfully.")


if __name__ == "__main__":
    args = parse_args()
    run_pipeline(
        data_file=args.data_file,
        output_plot=args.output_plot,
        contamination=args.contamination,
        run_benchmark=args.benchmark,
    )
