"""Foto kolu (duran pervane, ucus oncesi gorsel kontrol): kayitta, egitimde ve kartta AYNI on isleme.

Pervane dururken kameraya tutulur; kesik ya da kirik kanat ucu dogrudan gorunur. Kamera tarafi
on_isle() ile karenin ORTASINDAKI kareyi keser (pervaneyi kadrajin ortasinda tutun) ve KARE x KARE
renkli (RGB) goruntu uretir. Model tarafi (kart) model_girdisi() yalnizca numpy kullanir.
"""
import numpy as np

KARE = 128          # aktarilan/kaydedilen bicim: (KARE, KARE, 3) uint8 RGB
MODEL_BOYUT = 64    # model girisi 3 x 64 x 64, 0-1


def on_isle(kare_bgr, oran=0.9):
    """Kamera karesi (BGR) -> ortadaki karenin KARE x KARE RGB hali. OpenCV gerekir."""
    import cv2
    h, w = kare_bgr.shape[:2]
    k = int(min(h, w) * oran)
    y0, x0 = (h - k) // 2, (w - k) // 2
    parca = kare_bgr[y0:y0 + k, x0:x0 + k]
    return cv2.cvtColor(cv2.resize(parca, (KARE, KARE), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)


def kanallar(goruntu):
    """(KARE, KARE, 3) uint8 RGB -> (3, 64, 64) float32 0-1 (2x2 blok ortalamasi)."""
    g = np.asarray(goruntu, np.float32) / 255.0
    f = g.shape[0] // MODEL_BOYUT
    g = g.reshape(MODEL_BOYUT, f, MODEL_BOYUT, f, 3).mean(axis=(1, 3))
    return np.ascontiguousarray(g.transpose(2, 0, 1)).astype(np.float32)


def model_girdisi(goruntu):
    return kanallar(goruntu)[None]


def seviye(goruntu):
    """Goruntudeki ayrinti (gri std, 0-255): kamera kapali/ortu varken kucuk."""
    return float(np.asarray(goruntu, np.float32).mean(axis=2).std())
