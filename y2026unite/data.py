# Original source: https://github.com/RyanCamo/UNITE
from pathlib import Path
import numpy as np
from y2026unite.load_covariance import covariance

distance_dtype = np.dtype([
    ("CID", "U32"),
    ("IDSURVEY", np.int64),
    ("zHD", np.float64),
    ("zCMB", np.float64),
    ("zHEL", np.float64),
    ("MU", np.float64),
    ("mb_corr", np.float64),
    ("MUERR", np.float64),
    ("MUERR_VPEC", np.float64),
])

data_file = Path(__file__).parent / "raw-data" / "distances.txt"

distances = np.genfromtxt(
    data_file,
    comments="#",
    skip_header=11,  # Skip the preamble and VARNAMES line
    usecols=range(1, 10),  # Ignore the leading "SN:" field
    dtype=distance_dtype,
    encoding=None,
)


def get_data():
    label = f"UNITE - {zCMB.size} uncalibrated SNe (zHD > 0.0233)"
    data_indices = np.flatnonzero(distances["zHD"] > 0.0233)
    zCMB = distances["zHD"][data_indices]
    zHEL = distances["zHEL"][data_indices]
    mu = distances["MU"][data_indices]
    cov_mat = covariance[data_indices, :][:, data_indices]

    return (label, zCMB, zHEL, mu, cov_mat)
