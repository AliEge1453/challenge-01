"""Kart uzerinde foto cikarimi (duran pervane, ucus oncesi gorsel kontrol).

Model: model/pervanegoz_foto.onnx (giris "foto" 1x3x64x64, cikis "logit")
Siniflar: model/siniflar.txt: saglam, pervane_hasarli
Hizlandirici: model/tidl_foto/ varsa TIDL (yoksa ya da tutarsizsa CPU), bkz. cikarim.oturum_ac.
Girdi: (128, 128, 3) RGB uint8 (src/foto_girdi.py); test-seti/foto/<sinif>/*.png ya da .jpg.
"""
import glob
import os
import time

import numpy as np

import foto_girdi as FG
from cikarim import MODEL_DIZINI, TAKIM_DIZINI, oturum_ac, siniflari_oku

ONNX_YOLU = os.environ.get("PERVANEGOZ_FOTO_ONNX", os.path.join(MODEL_DIZINI, "pervanegoz_foto.onnx"))
TIDL_DIZINI = os.path.join(MODEL_DIZINI, "tidl_foto")
KALIBRASYON = os.path.join(TAKIM_DIZINI, "training", "kalibrasyon_foto")


def model_var():
    return os.path.exists(ONNX_YOLU)


def goruntu_oku(yol):
    """PNG/JPG -> (128,128,3) RGB uint8. OpenCV, yoksa Pillow."""
    try:
        import cv2
        bgr = cv2.imread(yol, cv2.IMREAD_COLOR)
        if bgr is None:
            raise ValueError(f"okunamadi: {yol}")
        if bgr.shape[:2] != (FG.KARE, FG.KARE):
            return FG.on_isle(bgr, oran=1.0)
        return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    except ImportError:
        from PIL import Image
        g = Image.open(yol).convert("RGB")
        w, h = g.size
        k = min(w, h)
        g = g.crop(((w - k) // 2, (h - k) // 2, (w + k) // 2, (h + k) // 2)).resize((FG.KARE, FG.KARE))
        return np.asarray(g, np.uint8)


def _saglama_girdileri(adet=4):
    girdiler = []
    for yol in sorted(glob.glob(os.path.join(KALIBRASYON, "*", "*.npy")))[:adet]:
        girdiler.append(FG.model_girdisi(np.load(yol)[0]))
    if not girdiler:
        rng = np.random.default_rng(0)
        girdiler = [rng.random((1, 3, FG.MODEL_BOYUT, FG.MODEL_BOYUT), dtype=np.float32) for _ in range(adet)]
    return girdiler


class FotoSiniflandirici:
    def __init__(self, model_yolu=None, siniflar_yolu=None):
        self.siniflar = siniflari_oku(siniflar_yolu or os.path.join(MODEL_DIZINI, "siniflar.txt"))
        self.oturum, self.saglayici = oturum_ac(model_yolu or ONNX_YOLU, TIDL_DIZINI, _saglama_girdileri)
        self.giris = self.oturum.get_inputs()[0].name
        self.model_ms = []
        self.toplam_ms = []

    def pencere_logit(self, goruntu):
        """goruntu: (128, 128, 3) RGB uint8. Donus: ham logitler."""
        t0 = time.perf_counter()
        g = FG.model_girdisi(goruntu)
        t1 = time.perf_counter()
        logit = self.oturum.run(None, {self.giris: g})[0][0]
        t2 = time.perf_counter()
        self.model_ms.append((t2 - t1) * 1000.0)
        self.toplam_ms.append((t2 - t0) * 1000.0)
        return np.asarray(logit, np.float64)

    def olasilik(self, goruntu):
        logit = self.pencere_logit(goruntu)
        e = np.exp(logit - logit.max())
        return e / e.sum()

    def dosya_tahmin(self, yol):
        olas = self.olasilik(goruntu_oku(yol))
        return self.siniflar[int(olas.argmax())], olas
