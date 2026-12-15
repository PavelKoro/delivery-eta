"""Комплект артефактов версии: модель + преобразования + манифест. Проверка совместимости."""
import json
from pathlib import Path

import joblib
import numpy as np

from src.common import ROOT, sha256
from src.features import FEATURES, SCHEMA, to_frame


class Bundle:
    def __init__(self, path):
        path = ROOT / path if not Path(path).is_absolute() else Path(path)
        self.path = path
        self.manifest = json.loads((path / "manifest.json").read_text(encoding="utf-8"))
        m = self.manifest
        if m.get("schema") != SCHEMA or m.get("features") != FEATURES:
            raise ValueError(f"{path}: несовместимая схема признаков")
        if sha256(path / "model.joblib") != m.get("model_sha256"):
            raise ValueError(f"{path}: model.joblib не совпадает с манифестом")
        self.model = joblib.load(path / "model.joblib")
        self.version = m["version"]
        self.q = m["interval_q"]

    def predict(self, frame):
        """frame — DataFrame с колонками FEATURES (порядок приводится по именам)."""
        eta = np.clip(self.model.predict(frame[FEATURES]), 1, 168)
        return eta, np.clip(eta + self.q, 1, 168)

    def predict_rows(self, rows):
        return self.predict(to_frame(rows))
