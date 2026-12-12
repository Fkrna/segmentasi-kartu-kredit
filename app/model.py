"""Memuat model dari notebook dan memprediksi segmen nasabah.

Uji mandiri: python app/model.py
"""
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent

_pp = joblib.load(ROOT / "results" / "preprocess.pkl")
_final = joblib.load(ROOT / "results" / "model_final.pkl")

FEATURES = _pp["features"]  # 14 variabel input
CENTERS = _final["centers"]  # pusat cluster di ruang PCA, baris i = cluster i+1
COLORS = dict(enumerate(_final["colors"], start=1))


def skor_pca(df: pd.DataFrame) -> np.ndarray:
    """log1p -> standardisasi -> PCA, memakai pipeline yang sudah di-fit di notebook 01."""
    return _pp["pipeline"].transform(df[FEATURES])


def jarak_ke_pusat(df: pd.DataFrame) -> np.ndarray:
    """Jarak Euclidean tiap nasabah ke pusat keempat segmen, bentuk (n, 4)."""
    return np.linalg.norm(skor_pca(df)[:, None, :] - CENTERS[None], axis=2)


def prediksi(df: pd.DataFrame) -> np.ndarray:
    """Nomor segmen (1-4) = pusat terdekat, identik dengan KMeans.predict."""
    return jarak_ke_pusat(df).argmin(axis=1) + 1


if __name__ == "__main__":
    data = pd.read_excel(ROOT / "data" / "cc_clustered.xlsx")
    assert (prediksi(data) == data["cluster_kmeans"]).all(), "prediksi tidak cocok dengan notebook"
    acak = data[FEATURES[::-1]]  # urutan kolom tidak boleh berpengaruh
    assert (prediksi(acak) == data["cluster_kmeans"]).all()
    d = np.sort(jarak_ke_pusat(data), axis=1)
    print(f"OK: {len(data)} nasabah cocok 100%. Di perbatasan (jarak 1/jarak 2 > 0,9): {(d[:, 0] / d[:, 1] > 0.9).mean():.1%}")
