import os
import numpy as np
import pandas as pd
from scipy.stats import kurtosis, skew

# -----------------------------
# Dataset Location
# -----------------------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

DATASET_FOLDER = os.path.join(
    BASE_DIR,
    "..",
    "Dataset",
    "IMS",
    "1st_test"
)

# -----------------------------
# Extract statistical features
# -----------------------------
def extract_features(signal):

    mean = np.mean(signal)
    std = np.std(signal)
    rms = np.sqrt(np.mean(signal ** 2))
    maximum = np.max(signal)
    minimum = np.min(signal)
    peak_to_peak = maximum - minimum
    kurt = kurtosis(signal)
    sk = skew(signal)

    return [
        mean,
        std,
        rms,
        maximum,
        minimum,
        peak_to_peak,
        kurt,
        sk
    ]


# -----------------------------
# Store extracted features
# -----------------------------
feature_data = []

# Read every vibration file
for filename in sorted(os.listdir(DATASET_FOLDER)):

    filepath = os.path.join(DATASET_FOLDER, filename)

    try:

        # Read NASA IMS data
        data = pd.read_csv(
            filepath,
            sep=r"\s+",
            header=None,
            engine="python"
        )

        # Use first vibration channel
        signal = data.iloc[:, 0].values

        features = extract_features(signal)

        feature_data.append(features)

        print("Processed:", filename)

    except Exception as e:

        print("Skipped:", filename)
        print(e)

# -----------------------------
# Save Features
# -----------------------------
columns = [
    "Mean",
    "STD",
    "RMS",
    "Maximum",
    "Minimum",
    "Peak_to_Peak",
    "Kurtosis",
    "Skewness"
]

df = pd.DataFrame(feature_data, columns=columns)

OUTPUT_FILE = os.path.join(BASE_DIR, "..", "Dataset", "features.csv")

df.to_csv(OUTPUT_FILE, index=False)

print("\nFeature extraction completed.")
print(df.head())