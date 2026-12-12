import numpy as np
import pandas as pd

from cern_collision_detector.anomaly import TOPOLOGY_FEATURES, detect_anomalies
from cern_collision_detector.data import split_by_charge


def test_split_by_charge():
    df = pd.DataFrame(
        {
            "Q1": [1, -1, 1, -1],
            "Q2": [-1, 1, 1, -1],
            "pt1": [10.0, 20.0, 15.0, 25.0],
        }
    )
    opp, same = split_by_charge(df)
    assert len(opp) == 2
    assert len(same) == 2

    df_no_q = df.drop(columns=["Q1", "Q2"])
    opp2, same2 = split_by_charge(df_no_q)
    assert len(opp2) == 4
    assert len(same2) == 0


def test_detect_anomalies_deterministic_and_contamination():
    rng = np.random.default_rng(7)
    n = 500
    df = pd.DataFrame({col: rng.normal(0.0, 1.0, n) for col in TOPOLOGY_FEATURES})

    labels1, scores1 = detect_anomalies(df, TOPOLOGY_FEATURES, contamination=0.02, random_state=42)
    labels2, scores2 = detect_anomalies(df, TOPOLOGY_FEATURES, contamination=0.02, random_state=42)

    assert np.array_equal(labels1, labels2)
    assert np.allclose(scores1, scores2)
    assert int(np.sum(labels1 == -1)) == 10
