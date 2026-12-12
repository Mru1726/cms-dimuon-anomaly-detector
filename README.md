# CMS Dimuon Anomaly Detector

[![CI](https://github.com/Mru1726/cms-dimuon-anomaly-detector/actions/workflows/ci.yml/badge.svg)](https://github.com/Mru1726/cms-dimuon-anomaly-detector/actions/workflows/ci.yml)

A modular Python pipeline that analyzes **475,465 real proton-proton collision events** from the **CERN CMS Detector** (`DoubleMuRun2011A` Open Data), verifies known particle resonances, and compares unsupervised ML anomaly detection models.

![CMS Dimuon Invariant Mass Spectrum](cms_dimuon_spectrum.png)

## What This Project Does

1. **Reconstructs Particle Masses**: Computes the relativistic dimuon invariant mass $M_{\mu\mu}$ from muon transverse momentum ($p_T$), pseudorapidity ($\eta$), and azimuthal angle ($\phi$) using vectorized NumPy ($8.2\times$ faster than a pure-Python loop on 475k events).
2. **Fits Known CERN Resonances**: Uses `scipy.optimize.curve_fit` (Gaussian peak + linear background) to measure the $J/\psi$, $\Upsilon$, and $Z$ boson masses and compare them against Particle Data Group (PDG) values:
   - **$J/\psi$ Meson**: $3.085 \pm 0.000\text{ GeV}$ (PDG: $3.097\text{ GeV}$)
   - **$\Upsilon$ Meson**: $9.441 \pm 0.002\text{ GeV}$ (PDG: $9.460\text{ GeV}$)
   - **$Z$ Boson**: $90.814 \pm 0.016\text{ GeV}$ (PDG: $91.188\text{ GeV}$)
3. **Compares ML Anomaly Detectors**: Trains `IsolationForest` (1% outlier rate) on periodicity-safe kinematic features (`delta_eta`, wrapped `delta_phi`, `delta_R`, `pt_pair`, `pt_ratio`, `pt1`, `pt2`) **with** and **without** `InvariantMass` to separate genuine topological outliers from high-mass tail events (77.8% overlap).

## Project Structure

```text
├── src/cern_collision_detector/
│   ├── data.py         # Data download, CSV loading, charge-pair splitting
│   ├── kinematics.py   # Wrapped delta_phi, invariant mass, derived features
│   ├── fitting.py      # Gaussian + linear background peak fitting
│   ├── anomaly.py      # StandardScaler + IsolationForest anomaly detection
│   ├── plotting.py     # Spectrum and anomaly comparison plots
│   └── benchmark.py    # Pure-Python loop vs. vectorized NumPy benchmark
├── tests/              # Unit tests for kinematics, fitting, and anomaly detection
├── pipeline.py         # CLI entrypoint
├── requirements.txt    # Python dependencies
└── .github/workflows/  # GitHub Actions CI (runs pytest on push)
```

## Quick Start

```bash
git clone https://github.com/Mru1726/cms-dimuon-anomaly-detector.git
cd cms-dimuon-anomaly-detector

python -m venv .venv
# Windows: .venv\Scripts\activate
# Linux/macOS: source .venv/bin/activate

pip install -r requirements.txt

# Run the full pipeline + speed benchmark
python pipeline.py --benchmark

# Run unit tests
pytest -v
```
