"""Load the competition data, downloading it once if needed."""

import shutil
import subprocess
import zipfile

import pandas as pd

from titanic.config import DATA_RAW, TARGET

FILES = ("train.csv", "test.csv")


def download(dest=DATA_RAW):
    """Download train.csv and test.csv from Kaggle into `dest`.

    Tries the Kaggle CLI first, then kagglehub. Both need Kaggle credentials
    (~/.kaggle/kaggle.json or env vars) and accepted competition rules.
    """
    dest.mkdir(parents=True, exist_ok=True)
    try:
        subprocess.run(
            ["kaggle", "competitions", "download", "-c", "titanic", "-p", str(dest)],
            check=True,
            capture_output=True,
        )
        with zipfile.ZipFile(dest / "titanic.zip") as zf:
            zf.extractall(dest)
        (dest / "titanic.zip").unlink()
    except (FileNotFoundError, subprocess.CalledProcessError):
        import kagglehub

        src = kagglehub.competition_download("titanic")
        for name in FILES:
            shutil.copy2(f"{src}/{name}", dest / name)


def load_raw(data_dir=DATA_RAW):
    """Return (train, test) raw DataFrames, downloading them if missing."""
    if not all((data_dir / f).exists() for f in FILES):
        download(data_dir)
    train = pd.read_csv(data_dir / "train.csv")
    test = pd.read_csv(data_dir / "test.csv")
    return train, test


def split_xy(train):
    """Split a train frame into features X and target y."""
    return train.drop(columns=[TARGET]), train[TARGET].astype(int)
