import kagglehub
import pandas as pd
import os

def load_data():
    """Download and load the dataset."""
    print("Downloading/Loading dataset...")
    path = kagglehub.dataset_download('adilshamim8/student-depression-dataset')
    csv_path = f"{path}/student_depression_dataset.csv"

    if not os.path.exists(csv_path):
        raise FileNotFoundError(f"Dataset not found at {csv_path}")

    print(f"Data source import complete from {csv_path}.")
    return pd.read_csv(csv_path)

