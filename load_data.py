"""
Data Loading Utilities
======================

Helper functions to load the split activity data files.

Example usage:
    import pandas as pd
    from load_data import load_all_sensor_data, load_labels, load_person_data

    # Load all activity data
    sensor_df = load_all_sensor_data()

    # Load labels
    labels_df = load_labels()

    # Load data for specific person
    person_3_df = load_person_data(3)
"""

import pandas as pd
import os
from glob import glob


def load_all_sensor_data(data_dir="sensor_data"):
    """
    Load all activity data from split CSV files.

    Args:
        data_dir (str): Directory containing person_*.csv files

    Returns:
        pd.DataFrame: Combined activity data for all people
    """
    person_files = sorted(glob(os.path.join(data_dir, "person_*.csv")))

    if not person_files:
        raise FileNotFoundError(f"No person CSV files found in {data_dir}/")

    print(f"Loading {len(person_files)} person files from '{data_dir}/'...")
    dfs = [pd.read_csv(f) for f in person_files]
    combined_df = pd.concat(dfs, ignore_index=True)
    print(f"✓ Loaded {len(combined_df):,} rows")

    return combined_df


def load_person_data(person_id, data_dir="sensor_data"):
    """
    Load activity data for a specific person.

    Args:
        person_id (int): Person ID (1-based)
        data_dir (str): Directory containing person_*.csv files

    Returns:
        pd.DataFrame: Activity data for the specified person
    """
    person_file = os.path.join(data_dir, f"person_{person_id:02d}.csv")

    if not os.path.exists(person_file):
        raise FileNotFoundError(f"Person file not found: {person_file}")

    return pd.read_csv(person_file)


def load_labels(labels_file="labels.csv"):
    """
    Load person labels.

    Args:
        labels_file (str): Path to labels CSV file

    Returns:
        pd.DataFrame: Labels dataframe with columns: PERSON_ID, PERSONA, LABEL
    """
    if not os.path.exists(labels_file):
        raise FileNotFoundError(f"Labels file not found: {labels_file}")

    return pd.read_csv(labels_file)


if __name__ == "__main__":
    # Example usage
    print("="*60)
    print("Loading data example")
    print("="*60)

    # Load labels
    labels = load_labels()
    print(f"\nLabels shape: {labels.shape}")
    print(labels.head())

    # Load all sensor data
    sensor_data = load_all_sensor_data()
    print(f"\nSensor data shape: {sensor_data.shape}")
    print(sensor_data.head())

    # Load specific person
    person_1 = load_person_data(1)
    print(f"\nPerson 1 data shape: {person_1.shape}")
    print(person_1.head())
