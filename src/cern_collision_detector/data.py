"""Data ingestion and charge-based event selection for CMS Open Data."""

import os
import pandas as pd
import requests

DEFAULT_DATA_URL = (
    "https://raw.githubusercontent.com/cms-opendata-education/"
    "zboson-exercise/master/DoubleMuRun2011A.csv"
)
DEFAULT_DATA_FILE = "DoubleMuRun2011A.csv"


def download_data(data_file: str = DEFAULT_DATA_FILE, data_url: str = DEFAULT_DATA_URL) -> str:
    """Downloads the CMS dimuon CSV if it does not already exist locally."""
    if not os.path.exists(data_file):
        print(f"Downloading official CERN CMS Dimuon Open Data from {data_url}...")
        response = requests.get(data_url, timeout=30)
        response.raise_for_status()
        with open(data_file, "wb") as f:
            f.write(response.content)
        print("Download complete.")
    else:
        print(f"Dataset {data_file} already exists.")
    return data_file


def load_events(data_file: str = DEFAULT_DATA_FILE) -> pd.DataFrame:
    """Loads collision event records from CSV."""
    return pd.read_csv(data_file)


def split_by_charge(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Splits events into opposite-sign (mu+ mu-) and same-sign (mu+- mu+-) pairs.
    If charge columns Q1/Q2 are absent, returns all events as opposite-sign and an empty control frame.
    """
    if "Q1" in df.columns and "Q2" in df.columns:
        opp_sign_df = df[df["Q1"] * df["Q2"] == -1].copy()
        same_sign_df = df[df["Q1"] * df["Q2"] == 1].copy()
        return opp_sign_df, same_sign_df
    return df.copy(), df.iloc[0:0].copy()
