"""Kart uzerinde goruntu cikarimi (pervane diski klipleri).

Model: model/pervanegoz_goruntu.onnx (giris "goruntu" 1x3x64x64, cikis "logit")
Siniflar: model/siniflar.txt (ses koluyla ayni): saglam, pervane_hasarli
Hizlandirici: model/tidl_goruntu/ varsa TIDL (yoksa ya da tutarsizsa CPU), bkz. cikarim.oturum_ac.

Girdi bicimi (src/goruntu_girdi.py): (T, 128, 128) uint8 gri disk kareleri; 16 karelik pencereler.
"""
import glob
import os
import time

import numpy as np

import goruntu_girdi as GG
from cikarim import MODEL_DIZINI, TAKIM_DIZINI, oturum_ac, siniflari_oku

ONNX_YOLU = os.environ.get("PERVANEGOZ_GORUNTU_ONNX", os.path.join(MODEL_DIZINI, "pervanegoz_goruntu.onnx"))
TIDL_DIZINI = os.path.join(MODEL_DIZINI, "tidl_goruntu")
KALIBRASYON = os.path.join(TAKIM_DIZINI, "training", "kalibrasyon_goruntu")


def model_var():
    return os.path.exists(ONNX_YOLU)


def _saglama_girdileri(adet=4):
    """Kalibrasyon (EGITIM) kliplerinden birkac girdi; yoksa sabit tohumlu yapay girdi."""
    girdiler = []
    for yol in sorted(glob.glob(os.path.join(KALIBRASYON, "*", "*.npy")))[:adet]:
        girdiler.append(GG.model_girdisi(np.load(yol)[:GG.PENCERE_KARE]))
    if not girdiler:
        rng = np.random.default_rng(0)
        girdiler = [rng.random((1, 3, GG.MODEL_BOYUT, GG.MODEL_BOYUT), dtype=np.float32) for _ in range(adet)]
    return girdiler


class GoruntuSiniflandirici:
    def __init__(self, model_yolu=None, siniflar_yolu=None):
        self.siniflar = siniflari_oku(siniflar_yolu or os.path.join(MODEL_DIZINI, "siniflar.txt"))
        self.oturum, self.saglayici = oturum_ac(model_yolu or ONNX_YOLU, TIDL_DIZINI, _saglama_girdileri)
        self.giris = self.oturum.get_inputs()[0].name
        self.model_ms = []
        self.toplam_ms = []

    def pencere_logit(self, kareler):
        """kareler: (PENCERE_KARE, 128, 128) uint8. Donus: ham logitler."""
        t0 = time.perf_counter()
        g = GG.model_girdisi(kareler)
        t1 = time.perf_counter()
        logit = self.oturum.run(None, {self.giris: g})[0][0]
        t2 = time.perf_counter()
        self.model_ms.append((t2 - t1) * 1000.0)
        self.toplam_ms.append((t2 - t0) * 1000.0)
        return np.asarray(logit, np.float64)

    def pencere_olasilik(self, kareler):
        logit = self.pencere_logit(kareler)
        e = np.exp(logit - logit.max())
        return e / e.sum()

    def klip_olasilik(self, klip):
        return np.mean([self.pencere_olasilik(w) for w in GG.pencereler(klip)], axis=0)

    def dosya_tahmin(self, yol):
        olas = self.klip_olasilik(np.load(yol))
        return self.siniflar[int(olas.argmax())], olas
