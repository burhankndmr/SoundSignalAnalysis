"""
src/visualizer.py
=================
Matplotlib-based plot helpers for the Streamlit app.
All functions return a Figure object; callers are responsible for st.pyplot()
and plt.close().
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.colors import LinearSegmentedColormap


# ── shared style ─────────────────────────────────────────────────────────────
plt.rcParams.update({
    "figure.facecolor" : "#0E1117",
    "axes.facecolor"   : "#1A1D26",
    "axes.edgecolor"   : "#2A2D3A",
    "axes.labelcolor"  : "#CCCCCC",
    "xtick.color"      : "#888888",
    "ytick.color"      : "#888888",
    "text.color"       : "#CCCCCC",
    "grid.color"       : "#2A2D3A",
    "grid.linestyle"   : "--",
    "grid.linewidth"   : 0.5,
})

CLASS_COLORS = {"Male": "#4A90D9", "Female": "#E87E7E", "Child": "#6DBE72", "Unknown": "#AAAAAA"}


# ─────────────────────────────────────────────────────────────────────────────
def plot_waveform_analysis(
    audio: np.ndarray,
    features: dict,
    sr: int,
    title: str = "Waveform Analysis",
) -> plt.Figure:
    """
    3-panel figure:
      Row 0: Waveform
      Row 1: Short-Time Energy
      Row 2: ZCR  (re-computed from librosa for display only)
    """
    import librosa

    fig, axes = plt.subplots(3, 1, figsize=(10, 7), tight_layout=True)
    fig.patch.set_facecolor("#0E1117")

    t = np.linspace(0, len(audio) / sr, len(audio))

    # Waveform
    axes[0].plot(t, audio, color="#4A90D9", linewidth=0.6)
    axes[0].set_ylabel("Amplitude")
    axes[0].set_title(title, color="#FFFFFF", fontsize=11)
    axes[0].grid(True)

    # Short-Time Energy (using librosa RMS as proxy)
    hop = 512
    rms = librosa.feature.rms(y=audio, hop_length=hop)[0]
    t_rms = librosa.frames_to_time(np.arange(len(rms)), sr=sr, hop_length=hop)
    axes[1].fill_between(t_rms, rms, color="#E87E7E", alpha=0.7)
    axes[1].set_ylabel("RMS Energy")
    axes[1].grid(True)

    # ZCR
    zcr = librosa.feature.zero_crossing_rate(audio, hop_length=hop)[0]
    t_zcr = librosa.frames_to_time(np.arange(len(zcr)), sr=sr, hop_length=hop)
    axes[2].plot(t_zcr, zcr, color="#6DBE72", linewidth=0.8)
    axes[2].set_ylabel("ZCR")
    axes[2].set_xlabel("Time (s)")
    axes[2].grid(True)

    # Annotate mean F0
    f0_text = f"Mean F0: {features['mean_f0']:.1f} Hz   ZCR: {features['mean_zcr']:.4f}"
    fig.text(0.02, 0.01, f0_text, color="#AAAAAA", fontsize=9)

    return fig


# ─────────────────────────────────────────────────────────────────────────────
def plot_acf_vs_fft(
    frame: np.ndarray,
    sr: int,
    acf_f0: float,
    fft_f0: float,
) -> plt.Figure:
    """
    Side-by-side: Normalised Autocorrelation  |  Magnitude Spectrum
    with vertical lines marking the estimated F0.
    """
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), tight_layout=True)
    fig.patch.set_facecolor("#0E1117")

    # ── Left: ACF ────────────────────────────────────────────────────────────
    x = frame - frame.mean()
    full_acf = np.correlate(x, x, mode="full")
    acf = full_acf[len(full_acf) // 2:]
    if acf[0] != 0:
        acf = acf / acf[0]
    lags = np.arange(len(acf)) / sr * 1000  # ms

    axes[0].plot(lags[:int(sr * 0.03)], acf[:int(sr * 0.03)],
                 color="#4A90D9", linewidth=1.2)
    if acf_f0 > 0:
        axes[0].axvline(1000 / acf_f0, color="#FFD700", linestyle="--",
                        linewidth=1.5, label=f"F0 = {acf_f0:.1f} Hz")
    axes[0].set_title("Autocorrelation Function", color="#FFFFFF")
    axes[0].set_xlabel("Lag (ms)")
    axes[0].set_ylabel("Normalised ACF")
    axes[0].legend(fontsize=9)
    axes[0].grid(True)

    # ── Right: FFT ───────────────────────────────────────────────────────────
    N = len(frame)
    spectrum = np.abs(np.fft.rfft(x * np.hanning(N)))
    freqs    = np.fft.rfftfreq(N, d=1.0 / sr)
    mask     = freqs <= 1000

    axes[1].plot(freqs[mask], spectrum[mask], color="#E87E7E", linewidth=1.2)
    if fft_f0 > 0:
        axes[1].axvline(fft_f0, color="#FFD700", linestyle="--",
                        linewidth=1.5, label=f"F0 = {fft_f0:.1f} Hz")
    axes[1].set_title("Magnitude Spectrum (0–1 kHz)", color="#FFFFFF")
    axes[1].set_xlabel("Frequency (Hz)")
    axes[1].set_ylabel("|X(f)|")
    axes[1].legend(fontsize=9)
    axes[1].grid(True)

    return fig


# ─────────────────────────────────────────────────────────────────────────────
def plot_f0_distribution(results_df: pd.DataFrame):
    """
    Overlapping KDE / histogram of F0 per class.
    Returns None if not enough data.
    """
    valid = results_df[results_df["Mean_F0"] > 0]
    if len(valid) < 5:
        return None

    fig, ax = plt.subplots(figsize=(9, 4), tight_layout=True)
    fig.patch.set_facecolor("#0E1117")

    for cls, col in CLASS_COLORS.items():
        sub = valid[valid["True_Label"] == cls]["Mean_F0"]
        if len(sub) < 2:
            continue
        ax.hist(sub, bins=20, alpha=0.55, color=col, label=cls, edgecolor="none")

    ax.set_xlabel("Mean F0 (Hz)")
    ax.set_ylabel("Count")
    ax.set_title("F0 Distribution by Class", color="#FFFFFF")
    ax.legend()
    ax.grid(True)
    return fig


# ─────────────────────────────────────────────────────────────────────────────
def plot_confusion_matrix(cm: np.ndarray, overall_acc: float) -> plt.Figure:
    """
    Heatmap-style confusion matrix.
    """
    labels = ["Male", "Female", "Child"]
    fig, ax = plt.subplots(figsize=(5, 4), tight_layout=True)
    fig.patch.set_facecolor("#0E1117")

    cmap = LinearSegmentedColormap.from_list("cmap", ["#1A1D26", "#4A90D9"])
    im = ax.imshow(cm, cmap=cmap, aspect="auto")

    ax.set_xticks(range(3)); ax.set_xticklabels(labels)
    ax.set_yticks(range(3)); ax.set_yticklabels(labels)
    ax.set_xlabel("Predicted"); ax.set_ylabel("True Label")
    ax.set_title(f"Confusion Matrix  (acc = {overall_acc}%)", color="#FFFFFF")

    for i in range(3):
        for j in range(3):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center",
                    color="#FFFFFF", fontsize=14, fontweight="bold")

    plt.colorbar(im, ax=ax)
    return fig


# ─────────────────────────────────────────────────────────────────────────────
def plot_accuracy_bars(per_class: dict) -> plt.Figure:
    """
    Horizontal bar chart of per-class accuracy.
    """
    labels  = [c for c in ["Male", "Female", "Child"] if c in per_class]
    accs    = [per_class[c].get("accuracy", 0) for c in labels]
    colors  = [CLASS_COLORS.get(c, "#AAAAAA") for c in labels]

    fig, ax = plt.subplots(figsize=(6, 3), tight_layout=True)
    fig.patch.set_facecolor("#0E1117")

    bars = ax.barh(labels, accs, color=colors, height=0.5)
    ax.set_xlim(0, 110)
    ax.set_xlabel("Accuracy (%)")
    ax.set_title("Per-Class Accuracy", color="#FFFFFF")
    ax.grid(True, axis="x")

    for bar, val in zip(bars, accs):
        ax.text(bar.get_width() + 1, bar.get_y() + bar.get_height() / 2,
                f"{val}%", va="center", color="#FFFFFF", fontsize=10)

    return fig
