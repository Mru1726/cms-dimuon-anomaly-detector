"""Unsupervised anomaly detection for dimuon collision events."""

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler

TOPOLOGY_FEATURES = ["pt1", "pt2", "delta_eta", "delta_phi", "delta_R", "pt_pair", "pt_ratio"]
MASS_AWARE_FEATURES = TOPOLOGY_FEATURES + ["InvariantMass"]


def detect_anomalies(
    df: pd.DataFrame,
    feature_cols: list[str],
    contamination: float = 0.01,
    random_state: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    """Fits StandardScaler + IsolationForest on specified features and returns labels (-1/1) & scores."""
    X = df[feature_cols].values
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    iso_forest = IsolationForest(
        n_estimators=100,
        contamination=contamination,
        random_state=random_state,
        n_jobs=-1,
    )
    labels = iso_forest.fit_predict(X_scaled)
    scores = iso_forest.decision_function(X_scaled)
    return labels, scores
