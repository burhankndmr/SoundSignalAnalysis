"""
src/dataset_manager.py
======================
Hocanın istediği Midterm_Dataset_2026 klasör yapısıyla uyumlu, 
atlama hatası düzeltilmiş güncel versiyon.
"""
def load_metadata(dataset_root: str) -> pd.DataFrame:
    print(f"DEBUG: Aranan dizin: {os.path.abspath(dataset_root)}") # Bu satırı ekle
    root = Path(dataset_root)
    # ... devamı aynı kalsın ...
import os
import re
from pathlib import Path
from typing import Callable, Optional
import numpy as np
import pandas as pd
from src.feature_extractor import extract_features

# ─────────────────────────────────────────────────────────────────────────────
#  Gelişmiş Etiket Çıkarıcı (Smart Label Parser)
# ─────────────────────────────────────────────────────────────────────────────

def _infer_label_from_path(path: str) -> Optional[str]:
    filename = Path(path).stem.upper()
    
    # 1. Klasör isminden kontrol (Öncelikli)
    folder_mapping = {
        "MALE": "Male", "ERKEK": "Male",
        "FEMALE": "Female", "KADIN": "Female",
        "CHILD": "Child", "ÇOCUK": "Child", "COCUK": "Child"
    }
    for part in Path(path).parts[:-1]:
        up_part = part.upper()
        if up_part in folder_mapping:
            return folder_mapping[up_part]

    # 2. Dosya ismini parçalara ayır
    tokens = re.split(r"[._\-\s]+", filename)

    # 3. Akıllı Kelime ve Harf Taraması
    for tok in tokens:
        if tok in ["MALE", "ERKEK"]: return "Male"
        if tok in ["FEMALE", "KADIN"]: return "Female"
        if tok in ["CHILD", "COCUK", "ÇOCUK"]: return "Child"
        
        if len(tok) == 1:
            if tok in ("E", "M"): return "Male"
            if tok in ("K", "F"): return "Female"
            if tok in ("C", "Ç"): return "Child"

    return None

def _infer_emotion_from_name(name: str) -> str:
    emotion_map = {
        "angry": "Angry", "kizgin": "Angry", "kızgın": "Angry",
        "sad": "Sad", "uzgun": "Sad", "üzgün": "Sad",
        "happy": "Happy", "mutlu": "Happy",
        "fear": "Fear", "korku": "Fear",
        "disgust": "Disgust", "tiksinme": "Disgust",
        "neutral": "Neutral", "notr": "Neutral", "nötr": "Neutral",
        "surprise": "Surprise", "saskin": "Surprise", "şaşkın": "Surprise",
        "calm": "Calm", "sakin": "Calm",
        "boredom": "Boredom", "sikkin": "Boredom", "sıkkın": "Boredom",
        "excited": "Excited", "heyecanli": "Excited", "heyecanlı": "Excited"
    }
    low_name = name.lower()
    for key, val in emotion_map.items():
        if key in low_name:
            return val
    return "Unknown"

# ─────────────────────────────────────────────────────────────────────────────
#  Metadata Yükleyici ve İşleyici (DÜZELTİLDİ)
# ─────────────────────────────────────────────────────────────────────────────

def load_metadata(dataset_root: str) -> pd.DataFrame:
    root = Path(dataset_root)
    if not root.is_dir():
        raise FileNotFoundError(f"Dizin bulunamadı: {dataset_root}")

    records = []
    # rglob("**/*.wav") kullanarak tüm alt klasörleri derinlemesine tarıyoruz
    for wav in sorted(root.rglob("*.wav")):
        # BURASI DÜZELTİLDİ: Artık 'midterm' kelimesi klasör isminde geçse bile dosyaları atlamayacak.
        # Sadece MacOS'un oluşturduğu gizli '._' dosyalarını atlıyoruz.
        if wav.name.startswith("._"):
            continue

        label = _infer_label_from_path(str(wav))
        emo   = _infer_emotion_from_name(wav.stem)
        
        # Grup bilgisini en yakın klasör isminden al (Örn: GROUP_01)
        rel = wav.relative_to(root)
        group = rel.parts[-2] if len(rel.parts) > 1 else "root"
        
        records.append({
            "File_Path" : str(wav),
            "Group"     : group,
            "True_Label": label or "Unknown",
            "Emotion"   : emo,
        })

    if not records:
        raise ValueError(f"WAV dosyası bulunamadı: {dataset_root}\nLütfen klasör yolunu kontrol edin.")

    return pd.DataFrame(records)

# Diğer fonksiyonlar (process_dataset, compute_metrics) aynı kalabilir...
def process_dataset(metadata: pd.DataFrame, classifier, progress_callback: Optional[Callable] = None) -> pd.DataFrame:
    rows = []
    total = len(metadata)
    for i, row in enumerate(metadata.itertuples(), start=1):
        path = row.File_Path
        try:
            feat = extract_features(path)
            pred = classifier.predict(feat)
            rows.append({
                **row._asdict(),
                "Predicted": pred,
                "Correct": (pred == row.True_Label),
                "Mean_F0": round(feat["mean_f0"], 2),
                "Std_F0": round(feat["std_f0"], 2),
                "FFT_F0": round(feat["fft_f0"], 2),
                "Mean_ZCR": round(feat["mean_zcr"], 5),
                "Voiced_Ratio": round(feat["voiced_ratio"], 4),
                "Error_Msg": "",
            })
        except Exception as exc:
            rows.append({**row._asdict(), "Predicted": "Error", "Correct": False, "Error_Msg": str(exc)})
        
        if progress_callback:
            progress_callback(i, total, path, rows[-1]["Predicted"])
    
    return pd.DataFrame(rows)

def compute_metrics(results_df: pd.DataFrame) -> dict:
    valid = results_df[(results_df["Predicted"] != "Error") & (results_df["True_Label"] != "Unknown")]
    oa = round(valid["Correct"].mean() * 100, 1) if len(valid) > 0 else 0.0
    
    per_class = {}
    for cls in ["Male", "Female", "Child"]:
        sub = valid[valid["True_Label"] == cls]
        if len(sub) == 0:
            per_class[cls] = {"n": 0, "mean_f0": 0, "accuracy": 0}
            continue
        per_class[cls] = {
            "n": len(sub),
            "mean_f0": round(sub["Mean_F0"].mean(), 1),
            "accuracy": round(sub["Correct"].mean() * 100, 1),
        }
    
    labels = ["Male", "Female", "Child"]
    cm = np.zeros((3, 3), dtype=int)
    for _, row in valid.iterrows():
        if row["True_Label"] in labels and row["Predicted"] in labels:
            r, c = labels.index(row["True_Label"]), labels.index(row["Predicted"])
            cm[r][c] += 1
            
    return {"overall_accuracy": oa, "per_class": per_class, "confusion_matrix": cm, "labels": labels}