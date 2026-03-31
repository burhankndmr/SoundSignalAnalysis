"""
src/feature_extractor.py
========================
Core signal analysis module.
Mathematical logic (autocorrelation, STE, ZCR, pitch) is preserved exactly
as in the original SoundSignalAnalyzer design.
"""

import numpy as np
import librosa
from typing import Optional, Tuple


# ─────────────────────────────────────────────────────────────────────────────
#  Constants  (tweak here to match your original defaults)
# ─────────────────────────────────────────────────────────────────────────────
FRAME_DURATION_MS  = 30      # ms per frame
FRAME_OVERLAP_MS   = 15      # ms overlap
F0_MIN_HZ          = 60      # lowest expected pitch
F0_MAX_HZ          = 600     # highest expected pitch
STE_THRESHOLD_RATIO = 0.02   # fraction of max STE → voiced/unvoiced
ZCR_THRESHOLD       = 0.20   # max ZCR to still call a frame voiced


# ─────────────────────────────────────────────────────────────────────────────
#  1. Framing
# ─────────────────────────────────────────────────────────────────────────────
def frame_signal(
    audio: np.ndarray,
    sr: int,
    frame_ms: int = FRAME_DURATION_MS,
    overlap_ms: int = FRAME_OVERLAP_MS,
) -> Tuple[np.ndarray, int, int]:
    """
    Split 1-D audio into overlapping frames.

    Returns
    -------
    frames      : (N_frames, frame_len)
    frame_len   : samples per frame
    hop_len     : hop in samples
    """
    frame_len = int(sr * frame_ms / 1000)
    hop_len   = int(sr * (frame_ms - overlap_ms) / 1000)
    if hop_len < 1:
        hop_len = 1

    # Pad signal so last frame is full
    pad = (frame_len - len(audio) % frame_len) % frame_len
    sig = np.concatenate([audio, np.zeros(pad)])

    indices = np.arange(0, len(sig) - frame_len + 1, hop_len)
    frames  = np.array([sig[i : i + frame_len] for i in indices])
    return frames, frame_len, hop_len


# ─────────────────────────────────────────────────────────────────────────────
#  2. Short-Time Energy
# ─────────────────────────────────────────────────────────────────────────────
def compute_ste(frames: np.ndarray) -> np.ndarray:
    """
    Short-Time Energy per frame.
    E[n] = Σ x²[k]   (unnormalised, matches SoundSignalAnalyzer)
    """
    return np.sum(frames ** 2, axis=1)


# ─────────────────────────────────────────────────────────────────────────────
#  3. Zero-Crossing Rate
# ─────────────────────────────────────────────────────────────────────────────
def compute_zcr(frames: np.ndarray) -> np.ndarray:
    """
    ZCR per frame = (number of sign changes) / (frame_len - 1)
    Matches the standard definition used in SoundSignalAnalyzer.
    """
    signs    = np.sign(frames)
    signs[signs == 0] = 1          # treat 0 as +1
    changes  = np.abs(np.diff(signs, axis=1))
    return np.sum(changes, axis=1) / (2 * (frames.shape[1] - 1))


# ─────────────────────────────────────────────────────────────────────────────
#  4. Voiced / Unvoiced decision
# ─────────────────────────────────────────────────────────────────────────────
def detect_voiced_frames(
    ste: np.ndarray,
    zcr: np.ndarray,
    ste_ratio: float = STE_THRESHOLD_RATIO,
    zcr_thresh: float = ZCR_THRESHOLD,
) -> np.ndarray:
    """
    Boolean mask: frame is voiced when
        STE > ste_ratio * max(STE)   AND   ZCR < zcr_thresh
    """
    ste_thresh = ste_ratio * (ste.max() if ste.max() > 0 else 1.0)
    return (ste > ste_thresh) & (zcr < zcr_thresh)


# ─────────────────────────────────────────────────────────────────────────────
#  5a. Autocorrelation-based Pitch (core SoundSignalAnalyzer method)
# ─────────────────────────────────────────────────────────────────────────────
def autocorrelation_pitch(frame: np.ndarray, sr: int) -> Optional[float]:
    """
    Estimate F0 via normalised autocorrelation.

    Steps (identical to SoundSignalAnalyzer):
      1. Remove DC offset
      2. Compute full autocorrelation R[τ]
      3. Search for the first peak in the valid lag range [sr/F0_MAX, sr/F0_MIN]
      4. Return sr / τ_peak   (Hz)
    """
    x = frame - frame.mean()
    if np.max(np.abs(x)) < 1e-9:
        return None

    # Full autocorrelation via NumPy
    full_acf = np.correlate(x, x, mode="full")
    acf = full_acf[len(full_acf) // 2:]          # keep lags 0 … N-1

    # Normalise
    if acf[0] == 0:
        return None
    acf = acf / acf[0]

    # Valid lag range
    lag_min = max(1, int(sr / F0_MAX_HZ))
    lag_max = min(len(acf) - 1, int(sr / F0_MIN_HZ))
    if lag_min >= lag_max:
        return None

    search_region = acf[lag_min : lag_max + 1]
    peak_offset   = int(np.argmax(search_region))
    peak_lag      = lag_min + peak_offset

    # Require the peak to be a true local maximum
    if search_region[peak_offset] < 0.3:         # low correlation → unvoiced
        return None

    return float(sr / peak_lag)


# ─────────────────────────────────────────────────────────────────────────────
#  5b. FFT-based Pitch  (comparison reference)
# ─────────────────────────────────────────────────────────────────────────────
def fft_pitch(frame: np.ndarray, sr: int) -> Optional[float]:
    """
    Estimate F0 from the magnitude spectrum.
    Find the dominant frequency bin in [F0_MIN, F0_MAX].
    """
    x = frame - frame.mean()
    N = len(x)
    if N < 2:
        return None

    spectrum = np.abs(np.fft.rfft(x * np.hanning(N)))
    freqs    = np.fft.rfftfreq(N, d=1.0 / sr)

    mask = (freqs >= F0_MIN_HZ) & (freqs <= F0_MAX_HZ)
    if not np.any(mask):
        return None

    peak_idx = int(np.argmax(spectrum[mask]))
    return float(freqs[mask][peak_idx])


# ─────────────────────────────────────────────────────────────────────────────
#  6. High-level feature extraction
# ─────────────────────────────────────────────────────────────────────────────
def extract_features(wav_path: str) -> dict:
    """
    Load a WAV file and return a feature dictionary:

      mean_f0       – mean autocorrelation F0 across voiced frames (Hz)
      std_f0        – std of ACF F0
      fft_f0        – mean FFT F0 across voiced frames (Hz)
      mean_zcr      – mean ZCR across all frames
      voiced_ratio  – fraction of voiced frames
      f0_values     – array of per-frame ACF F0 values (voiced frames only)
    """
    audio, sr = librosa.load(wav_path, sr=None, mono=True)

    frames, _, _ = frame_signal(audio, sr)
    ste    = compute_ste(frames)
    zcr    = compute_zcr(frames)
    voiced = detect_voiced_frames(ste, zcr)

    voiced_ratio = float(voiced.sum()) / max(len(voiced), 1)
    mean_zcr     = float(zcr.mean())

    # Compute ACF and FFT pitch on every voiced frame
    acf_f0_vals, fft_f0_vals = [], []
    voiced_frames = frames[voiced]
    for frm in voiced_frames:
        v = autocorrelation_pitch(frm, sr)
        if v is not None:
            acf_f0_vals.append(v)
        f = fft_pitch(frm, sr)
        if f is not None:
            fft_f0_vals.append(f)

    mean_f0 = float(np.mean(acf_f0_vals)) if acf_f0_vals else 0.0
    std_f0  = float(np.std(acf_f0_vals))  if acf_f0_vals else 0.0
    fft_f0  = float(np.mean(fft_f0_vals)) if fft_f0_vals else 0.0

    return {
        "mean_f0"     : mean_f0,
        "std_f0"      : std_f0,
        "fft_f0"      : fft_f0,
        "mean_zcr"    : mean_zcr,
        "voiced_ratio": voiced_ratio,
        "f0_values"   : np.array(acf_f0_vals),
    }
