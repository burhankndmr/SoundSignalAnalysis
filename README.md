# COE216 – Speech Gender Classifier  🎙️

Streamlit web app for audio signal analysis and gender classification (Male / Female / Child).

## Project Structure

```
speech_classifier/
├── app.py                  ← Streamlit entry point
├── requirements.txt
└── src/
    ├── __init__.py
    ├── feature_extractor.py   ← SoundSignalAnalyzer math (ACF, STE, ZCR, F0)
    ├── classifier.py          ← Rule-based threshold classifier
    ├── dataset_manager.py     ← Dataset loader & batch processor
    └── visualizer.py          ← Matplotlib plot helpers
```

## Install & Run

```bash
pip install -r requirements.txt
streamlit run app.py
```

## Dataset Folder Layout

```
Dataset/
  Group_01/
    Male/
      001_Angry.wav
    Female/
      002_Happy.wav
    Child/
      003_Sad.wav
  Group_02/
    ...
```

The app infers the true label from folder names (`Male/`, `Female/`, `Child/`).
Emotion (Angry, Happy, Sad …) is inferred from the filename in Single File mode.

## Algorithm Summary

| Step | Method |
|------|--------|
| Framing | 30 ms frames, 15 ms overlap |
| Energy | Short-Time Energy Σx²[k] |
| ZCR | Sign-change rate per frame |
| Voiced/Unvoiced | STE > 2% of max AND ZCR < 0.20 |
| F0 (primary) | Normalised Autocorrelation |
| F0 (reference) | FFT peak in [60–600 Hz] |
| Classification | Rule-based F0 thresholds (adjustable in sidebar) |
