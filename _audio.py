"""_audio.py — audio loading and spectral analysis."""
from __future__ import annotations

import numpy as np
import librosa

SR    = 44_100   # sample rate
N_FFT = 2_048
HOP   = 512


def load_audio(path: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Load audio and return (y_mono, y_L, y_R).
    Derives mono from stereo so the file is decoded only once.
    For mono files y_L == y_R == y_mono.
    """
    y_st, _ = librosa.load(path, sr=SR, mono=False)
    y_st    = np.atleast_2d(y_st)
    if y_st.shape[0] == 1:
        y_st = np.vstack([y_st, y_st])
    y_L, y_R = y_st[0], y_st[1]
    y_mono   = y_st.mean(axis=0)
    return y_mono, y_L, y_R


def analyze_spectrum(y_mono: np.ndarray) -> np.ndarray:
    """
    Compute normalised magnitude spectrum from a mono signal.
    Returns (n_frames, n_bins) float32, values in [0, 1].
    """
    D   = librosa.stft(y_mono, n_fft=N_FFT, hop_length=HOP)
    mag = np.abs(D[:N_FFT // 2, :])
    mag /= (mag.max(axis=1, keepdims=True) + 1e-10)
    return mag.T.astype(np.float32)


def build_lp_index_map(n_bins: int, n_cols: int):
    """
    Pre-compute per-column indices and t/t² coefficients for log-parabolic
    interpolation so that per-frame work is a pure matrix gather.
    Returns (idx0, idx1, idx2, t, t²).
    """
    max_index = n_bins - 1
    i         = np.arange(n_cols, dtype=np.float64)
    log_idx   = np.power(max_index, i / (n_cols - 1))
    base      = np.floor(log_idx).astype(np.int32)
    t         = (log_idx - base).astype(np.float32)
    idx0 = np.maximum(base - 1, 0)
    idx1 = base
    idx2 = np.minimum(base + 1, max_index)
    return idx0, idx1, idx2, t, (t * t).astype(np.float32)


def apply_lp_batch(spectra: np.ndarray,
                   idx0, idx1, idx2, t, t2) -> np.ndarray:
    """
    Log-parabolic interpolation over a batch of frames.
    spectra : (T, n_bins)  float32
    returns : (T, n_cols)  float32
    """
    y0 = spectra[:, idx0]
    y1 = spectra[:, idx1]
    y2 = spectra[:, idx2]
    a  = (y0 - 2.0 * y1 + y2) * 0.5
    b  = (y2 - y0) * 0.5
    return np.clip(a * t2 + b * t + y1, 0.0, 1.0)


def frame_to_spec_map(n_frames: int, n_spec: int) -> np.ndarray:
    """Return (n_frames,) int32 mapping each video frame to a spectrum row."""
    return np.minimum(
        (np.arange(n_frames) / n_frames * n_spec).astype(np.int32),
        n_spec - 1,
    )
