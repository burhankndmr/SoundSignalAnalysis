"""
src/classifier.py
=================
Rule-based gender classifier using F0 thresholds.
"""

from dataclasses import dataclass


@dataclass
class ThresholdConfig:
    male_f0_max  : float = 180.0
    female_f0_min: float = 115.0
    female_f0_max: float = 315.0
    child_f0_min : float = 280.0
    min_voiced_ratio: float = 0.03


class RuleBasedClassifier:
    """
    Classification logic (mirrors SoundSignalAnalyzer decision tree):

      voiced_ratio < min_voiced_ratio  →  Unknown
      mean_f0 <= male_f0_max           →  Male
      female_f0_min < mean_f0 <= female_f0_max  AND  mean_f0 < child_f0_min  →  Female
      mean_f0 >= child_f0_min          →  Child
      overlap zone                     →  resolved by ZCR heuristic
    """

    def __init__(self, cfg: ThresholdConfig | None = None):
        self.cfg = cfg or ThresholdConfig()

    def predict(self, features: dict) -> str:
        cfg = self.cfg
        f0  = features.get("mean_f0", 0.0)
        vr  = features.get("voiced_ratio", 0.0)
        zcr = features.get("mean_zcr", 0.0)

        if vr < cfg.min_voiced_ratio or f0 <= 0:
            return "Unknown"

        if f0 <= cfg.male_f0_max:
            return "Male"

        if f0 >= cfg.child_f0_min:
            return "Child"

        # Overlap zone between Male/Female or Female/Child
        if cfg.female_f0_min < f0 <= cfg.female_f0_max:
            # Higher ZCR tilts toward Child/Female; lower ZCR toward Male/Female boundary
            return "Child" if zcr > 0.12 else "Female"

        # Fallback – mid range
        return "Female"
