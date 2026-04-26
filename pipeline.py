import pandas as pd
import numpy as np
from scipy.signal import savgol_filter
from pybaselines import Baseline
import joblib
import os

# ── Base path ─────────────────────────────────────────
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# ── Load artifacts (FIXED TO YOUR FILE NAMES) ─────────
pls_model = joblib.load(os.path.join(BASE_DIR, "pls_model.pkl"))
scaler = joblib.load(os.path.join(BASE_DIR, "scaler.pkl"))
train_wavenumbers = np.load(os.path.join(BASE_DIR, "train_wavenumbers.npy"))


# ── Load CSV ──────────────────────────────────────────
def load_and_clean_user_csv(file_path):
    df = pd.read_csv(file_path)

    df = df.drop(columns=[c for c in df.columns if "Unnamed" in str(c)], errors="ignore")

    wn = pd.to_numeric(df.iloc[:, 0], errors='coerce')
    valid_idx = ~wn.isna()

    if valid_idx.sum() < 10:
        raise ValueError("Invalid Raman format (first column must be Raman shift)")

    wn = wn[valid_idx].values.astype(float)
    spectra_df = df.iloc[:, 1:][valid_idx]

    X = spectra_df.T.apply(pd.to_numeric, errors='coerce').values
    X = np.nan_to_num(X)

    return X, wn


# ── Interpolation ─────────────────────────────────────
def interpolate_to_training_grid(X, wn_input, wn_target):
    return np.array([
        np.interp(wn_target, wn_input, spectrum)
        for spectrum in X
    ])


# ── Preprocessing ─────────────────────────────────────
def baseline_als(X, lam=1e5, p=0.01):
    baseline_obj = Baseline()
    X_out = np.zeros_like(X)

    for i in range(X.shape[0]):
        baseline, _ = baseline_obj.asls(X[i], lam=lam, p=p)
        X_out[i] = X[i] - baseline

    return X_out


def smooth(X):
    n = X.shape[1]

    if n < 7:
        return X

    win = min(15, n if n % 2 else n - 1)
    if win < 5:
        return X

    return savgol_filter(X, window_length=win, polyorder=3, axis=1)


def snv(X):
    mean = np.mean(X, axis=1, keepdims=True)
    std = np.std(X, axis=1, keepdims=True)

    std[std == 0] = 1
    return (X - mean) / std


def preprocess(X):
    X = baseline_als(X)
    X = smooth(X)
    X = snv(X)
    return X


# ── Full pipeline ─────────────────────────────────────
def run_pipeline(file_path):
    X, wn = load_and_clean_user_csv(file_path)

    # Interpolate to training grid
    X = interpolate_to_training_grid(X, wn, train_wavenumbers)

    # Restrict spectral range
    mask = (train_wavenumbers >= 400) & (train_wavenumbers <= 1800)
    X = X[:, mask]

    # Validate BEFORE preprocessing
    if np.std(X) < 1e-6:
        raise ValueError("Invalid or flat spectrum")

    # Preprocess
    X = preprocess(X)

    # Validate AFTER preprocessing
    if np.isnan(X).any() or np.isinf(X).any():
        raise ValueError("Invalid values after preprocessing")

    # Predict
    X_scaled = scaler.transform(X)
    preds = pls_model.predict(X_scaled).ravel()

    # Optional warning
    if np.std(preds) < 1e-6:
        print("⚠️ Warning: low variation in predictions")

    # Clamp output
    preds = np.clip(preds, 0, 100)

    return preds