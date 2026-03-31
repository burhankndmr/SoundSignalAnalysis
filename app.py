"""
app.py
======
Streamlit web interface for the Speech Gender Classification system.
COE216 - Signals and Systems Midterm Project

Run:
    streamlit run app.py
"""

import os, sys, io, tempfile, time
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

# ── Local imports ─────────────────────────────────────────────────────────────
sys.path.insert(0, str(Path(__file__).parent))
from src.feature_extractor import extract_features
from src.classifier import RuleBasedClassifier, ThresholdConfig
from src.dataset_manager import load_metadata, process_dataset, compute_metrics
from src.visualizer import (
    plot_waveform_analysis,
    plot_acf_vs_fft,
    plot_f0_distribution,
    plot_confusion_matrix,
    plot_accuracy_bars,
)

import librosa
import librosa.display
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


# ─────────────────────────────────────────────────────────────────────────────
#  Page config
# ─────────────────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="COE216 – Speech Gender Classifier",
    page_icon="🎙️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─────────────────────────────────────────────────────────────────────────────
#  CSS
# ─────────────────────────────────────────────────────────────────────────────
st.markdown("""
<style>
  .metric-card{
    background:#1A1D26; border-radius:12px; padding:16px 20px;
    text-align:center; border:1px solid #2A2D3A;
  }
  .metric-card .label{font-size:13px;color:#888;margin-bottom:4px;}
  .metric-card .value{font-size:28px;font-weight:700;}
  .male{color:#4A90D9;} .female{color:#E87E7E;} .child{color:#6DBE72;}
  .unknown{color:#AAAAAA;}
  .pred-badge{
    display:inline-block; padding:6px 18px; border-radius:20px;
    font-size:20px; font-weight:700; margin-top:8px;
  }
</style>
""", unsafe_allow_html=True)


# ─────────────────────────────────────────────────────────────────────────────
#  Sidebar – Classifier settings
# ─────────────────────────────────────────────────────────────────────────────
with st.sidebar:
    st.image("https://raw.githubusercontent.com/simple-icons/simple-icons/develop/icons/python.svg",
             width=36)
    st.title("COE216 Project")
    st.caption("Sound Signal Analysis & Gender Classification")
    st.divider()

    st.subheader("⚙️ Classifier Thresholds")
    male_max  = st.slider("Male F0 max (Hz)",    80,  250, 165, 5)
    fem_min   = st.slider("Female F0 min (Hz)",  80,  250, 155, 5)
    fem_max   = st.slider("Female F0 max (Hz)",  150, 450, 270, 5)
    child_min = st.slider("Child F0 min (Hz)",   150, 500, 250, 5)
    min_vr    = st.slider("Min voiced ratio",    0.0, 0.5, 0.08, 0.01)

    cfg = ThresholdConfig(
        male_f0_max=male_max, female_f0_min=fem_min,
        female_f0_max=fem_max, child_f0_min=child_min,
        min_voiced_ratio=min_vr,
    )
    classifier = RuleBasedClassifier(cfg)

    st.divider()
    st.caption("COE216 • Signals and Systems • 2025-2026 Spring")


# ─────────────────────────────────────────────────────────────────────────────
#  Tabs
# ─────────────────────────────────────────────────────────────────────────────
tab1, tab2, tab3 = st.tabs(["🎙️  Single File Analysis", "📂  Dataset Evaluation", "📊  Statistics & Report"])


# ══════════════════════════════════════════════════════════════════════════════
#  TAB 1 – Single File
# ══════════════════════════════════════════════════════════════════════════════
with tab1:
    st.header("Single Audio File Classification")
    st.write("Upload a **.wav** file to extract features and classify gender.")

    uploaded = st.file_uploader("Choose a WAV file", type=["wav"])

    if uploaded:
        # Save to temp file
        raw_bytes = uploaded.read()
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
            tmp.write(raw_bytes)
            tmp_path = tmp.name

        # ── Emotion from filename ────────────────────────────────────
        _emotions = ["angry","sad","happy","fear","disgust","neutral",
                     "surprise","calm","boredom","excited"]
        detected_emotion = "Unknown"
        for emo in _emotions:
            if emo in uploaded.name.lower():
                detected_emotion = emo.capitalize()
                break

        col_emo, _ = st.columns([1, 2])
        with col_emo:
            st.info(f"🎭 Detected Emotion: **{detected_emotion}**")

        st.audio(io.BytesIO(raw_bytes))

        with st.spinner("Extracting features…"):
            try:
                feat = extract_features(tmp_path)
                pred = classifier.predict(feat)
            except Exception as e:
                st.error(f"Feature extraction failed: {e}")
                st.stop()

        # ── Result banner ───────────────────────────────────────────
        colour_map = {"Male": "#4A90D9", "Female": "#E87E7E",
                      "Child": "#6DBE72", "Unknown": "#AAAAAA"}
        colour = colour_map.get(pred, "#AAAAAA")

        st.markdown(f"""
        <div style="text-align:center; padding:20px 0;">
          <div style="font-size:16px; color:#888; margin-bottom:6px;">Predicted Gender</div>
          <div class="pred-badge" style="background:{colour}22; color:{colour}; border:2px solid {colour};">
            {'👨' if pred=='Male' else '👩' if pred=='Female' else '🧒' if pred=='Child' else '❓'}  {pred}
          </div>
        </div>
        """, unsafe_allow_html=True)

        # ── Feature metrics ─────────────────────────────────────────
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Mean F0 (Autocorr.)", f"{feat['mean_f0']:.1f} Hz")
        c2.metric("FFT F0",              f"{feat['fft_f0']:.1f} Hz")
        c3.metric("Mean ZCR",            f"{feat['mean_zcr']:.4f}")
        c4.metric("Voiced Ratio",        f"{feat['voiced_ratio']*100:.1f}%")

        # ── Waveform analysis ────────────────────────────────────────
        audio, sr = librosa.load(tmp_path, sr=None, mono=True)
        fig_wave = plot_waveform_analysis(audio, feat, sr,
                                          title=f"Waveform Analysis — {uploaded.name}")
        st.pyplot(fig_wave, use_container_width=True)
        plt.close(fig_wave)

        # ── ACF vs FFT comparison ────────────────────────────────────
        st.subheader("Autocorrelation vs FFT Comparison")
        st.write("Frame taken from the first clearly voiced region.")

        from src.feature_extractor import (frame_signal, compute_ste, compute_zcr,
                                            detect_voiced_frames, autocorrelation_pitch,
                                            fft_pitch)

        frames, _, _ = frame_signal(audio, sr)
        ste    = compute_ste(frames)
        zcr    = compute_zcr(frames)
        voiced = detect_voiced_frames(ste, zcr)
        voiced_idx = np.where(voiced)[0]

        if len(voiced_idx) > 0:
            demo_frame = frames[voiced_idx[len(voiced_idx)//2]]
            acf_f0 = autocorrelation_pitch(demo_frame, sr) or 0
            fft_f0_frame = fft_pitch(demo_frame, sr) or 0
            fig_comp = plot_acf_vs_fft(demo_frame, sr, acf_f0, fft_f0_frame)
            st.pyplot(fig_comp, use_container_width=True)
            plt.close(fig_comp)

            col1, col2 = st.columns(2)
            col1.metric("Autocorrelation F0", f"{acf_f0:.1f} Hz")
            col2.metric("FFT F0",             f"{fft_f0_frame:.1f} Hz")
            deviation = abs(acf_f0 - fft_f0_frame)
            st.info(f"**Difference:** {deviation:.1f} Hz — "
                    + ("Both methods agree well ✅" if deviation < 20
                       else "Some deviation observed — typical in overlap regions ⚠️"))
        else:
            st.warning("No voiced frames detected in this recording.")

        os.unlink(tmp_path)


# ══════════════════════════════════════════════════════════════════════════════
#  TAB 2 – Dataset Evaluation
# ══════════════════════════════════════════════════════════════════════════════
with tab2:
    st.header("Full Dataset Evaluation")
    st.write(
        "Point to your **Dataset/** folder (containing Group_01/, Group_02/, …) "
        "to run batch classification."
    )

    dataset_path = st.text_input(
        "Dataset root path",
        value="Dataset",
        placeholder="/path/to/Dataset",
    )

    if st.button("🚀  Run Batch Classification", type="primary"):
        if not os.path.isdir(dataset_path):
            st.error(f"Directory not found: `{dataset_path}`")
            st.stop()

        # Load metadata
        with st.spinner("Loading metadata…"):
            try:
                metadata = load_metadata(dataset_path)
            except Exception as e:
                st.error(str(e))
                st.stop()

        st.success(f"Loaded **{len(metadata)}** audio records from metadata.")

        # Progress bar
        progress_bar = st.progress(0, text="Processing…")
        status_text  = st.empty()

        def progress_cb(done, total, path, pred):
            pct = int(done / total * 100)
            progress_bar.progress(pct, text=f"Processing {done}/{total} — {Path(path).name} → {pred}")
            status_text.caption(f"Latest: {Path(path).name} → **{pred}**")

        with st.spinner("Classifying…"):
            results_df = process_dataset(metadata, classifier=classifier,
                                          progress_callback=progress_cb)

        progress_bar.progress(100, text="Done!")
        status_text.empty()

        st.session_state["results_df"] = results_df
        metrics = compute_metrics(results_df)
        st.session_state["metrics"]    = metrics

        # ── Summary metrics ───────────────────────────────────────
        st.divider()
        st.subheader("📈 Results Summary")

        mcols = st.columns(4)
        mcols[0].metric("Overall Accuracy",  f"{metrics['overall_accuracy']}%")
        for i, cls in enumerate(["Male","Female","Child"]):
            pc = metrics["per_class"].get(cls, {})
            mcols[i+1].metric(f"{cls} Accuracy",
                               f"{pc.get('accuracy', 0)}%",
                               f"n={pc.get('n', 0)}")

        # ── Confusion matrix ──────────────────────────────────────
        fig_cm = plot_confusion_matrix(metrics["confusion_matrix"],
                                        metrics["overall_accuracy"])
        st.pyplot(fig_cm, use_container_width=True)
        plt.close(fig_cm)

        # ── Accuracy bars ─────────────────────────────────────────
        fig_acc = plot_accuracy_bars(metrics["per_class"])
        st.pyplot(fig_acc, use_container_width=True)
        plt.close(fig_acc)

        # ── F0 distribution ───────────────────────────────────────
        fig_f0 = plot_f0_distribution(results_df)
        if fig_f0:
            st.pyplot(fig_f0, use_container_width=True)
            plt.close(fig_f0)

        # ── Full results table ────────────────────────────────────
        st.subheader("Detailed Results")
        show_cols = ["File_Path", "Group", "True_Label", "Predicted",
                     "Correct", "Mean_F0", "Std_F0", "Mean_ZCR", "Voiced_Ratio"]
        st.dataframe(
            results_df[show_cols].style.apply(
                lambda row: ["background-color:#1e3a1e" if row["Correct"]
                             else "background-color:#3a1e1e"] * len(row),
                axis=1,
            ),
            use_container_width=True, height=400,
        )

        # ── Download CSV ──────────────────────────────────────────
        csv = results_df.to_csv(index=False).encode("utf-8")
        st.download_button("⬇️  Download Results CSV", csv,
                           "results.csv", "text/csv")

    elif "results_df" in st.session_state:
        st.info("Previous results loaded. Go to **Statistics & Report** tab.")


# ══════════════════════════════════════════════════════════════════════════════
#  TAB 3 – Statistics & Report
# ══════════════════════════════════════════════════════════════════════════════
with tab3:
    st.header("Statistical Report")

    if "results_df" not in st.session_state:
        st.info("Run the dataset evaluation first (Tab 2) to see statistics here.")
        st.stop()

    results_df = st.session_state["results_df"]
    metrics    = st.session_state["metrics"]
    per_class  = metrics["per_class"]

    # ── Summary table (matches report template) ────────────────────
    st.subheader("Table: F0 Statistics per Class")
    rows = []
    for cls in ["Male","Female","Child"]:
        pc = per_class.get(cls, {})
        rows.append({
            "Class"          : cls,
            "# Samples"      : pc.get("n", 0),
            "Mean F0 (Hz)"   : pc.get("mean_f0", 0),
            "Std Dev (Hz)"   : pc.get("std_f0", 0),
            "Accuracy (%)"   : pc.get("accuracy", 0),
        })
    st.table(pd.DataFrame(rows).set_index("Class"))

    st.metric("Overall Accuracy", f"{metrics['overall_accuracy']} %")

    # ── Error analysis table ───────────────────────────────────────
    st.subheader("Error Analysis — Misclassified Samples")
    errors = results_df[
        (results_df["Predicted"] != "Error") &
        (~results_df["Correct"])
    ][["File_Path","Group","True_Label","Predicted","Mean_F0","Mean_ZCR","Voiced_Ratio"]]

    if errors.empty:
        st.success("No errors — 100% accuracy!")
    else:
        st.dataframe(errors, use_container_width=True)

        st.write("**Common error patterns:**")
        err_grouped = errors.groupby(["True_Label","Predicted"]).size().reset_index(name="Count")
        st.dataframe(err_grouped, use_container_width=True)

        st.write(
            "_Possible reasons: pitch overlap between Female/Child voices, "
            "background noise raising ZCR, emotional speech altering F0 range, "
            "short recordings with insufficient voiced frames._"
        )

    # ── ACF vs FFT summary ─────────────────────────────────────────
    st.subheader("Autocorrelation vs FFT F0 Comparison (entire dataset)")
    if "FFT_F0" in results_df.columns and results_df["Mean_F0"].sum() > 0:
        valid = results_df[(results_df["Mean_F0"] > 0) & (results_df["FFT_F0"] > 0)]
        if len(valid) > 0:
            diff = (valid["Mean_F0"] - valid["FFT_F0"]).abs()
            st.write(f"- Mean |ACF_F0 − FFT_F0| over dataset: **{diff.mean():.1f} Hz**")
            st.write(f"- Samples with < 20 Hz deviation: **{(diff < 20).sum()} / {len(valid)}**")
            st.write(
                "The autocorrelation method and FFT method generally agree "
                "within ±20 Hz for clean recordings. Larger deviations occur in noisy "
                "or very short voiced segments."
            )
