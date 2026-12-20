"""Kart uzerinde ses cikarimi.

Model: model/pervanegoz_ses.onnx (giris "mel" 1x3x64x64, cikis "logit")
Siniflar: model/siniflar.txt (modelin sinif sirasiyla): saglam, pervane_hasarli

Ses 16 kHz tek kanala getirilir, 0,5 sn'lik pencerelere bolunur; her pencere icin log-mel goruntusu
(src/ses_girdi.py, egitimdekiyle ayni fonksiyon) modele verilir. Kaydin karari pencere
olasiliklarinin ortalamasidir.

Hizlandirici: model/tidl/ klasorunde derlenmis TIDL dosyalari varsa ve ortamda
TIDLExecutionProvider bulunuyorsa model hizlandiricida calisir; yoksa CPU'da calisir. TIDL oturumu
acilamazsa ya da birkac egitim girdisinde CPU ile tutarsiz sonuc verirse (ornegin derleme ile kartin
TIDL surumu uyusmuyorsa) CPU'ya dusulur ve uyari yazilir. Hangisinin kullanildigi `saglayici`
alaninda raporlanir.
"""
import os
import sys
import time

import numpy as np

import ses
import ses_girdi as G

TAKIM_DIZINI = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_DIZINI = os.path.join(TAKIM_DIZINI, "model")
PENCERE_SN = G.PENCERE_SN
MEL_BOYUT = G.MEL_BOYUT


def siniflari_oku(yol):
    with open(yol, encoding="utf-8") as f:
        return [s.strip() for s in f if s.strip() and not s.startswith("#")]


def oturum_ac(model_yolu, tidl_dizini=None, saglama_girdileri=None):
    """saglama_girdileri: TIDL/CPU tutarlilik denetimi icin girdi listesi uretir (varsayilan: ses)."""
    import onnxruntime as ort
    saglayicilar = ort.get_available_providers()
    yalniz_cpu = os.environ.get("PERVANEGOZ_CPU") == "1"  # hizlandirici/CPU karsilastirmasi icin
    cpu = ort.InferenceSession(model_yolu, providers=["CPUExecutionProvider"])
    if not yalniz_cpu and tidl_dizini and os.path.isdir(tidl_dizini) and "TIDLExecutionProvider" in saglayicilar:
        # TI edgeai-tidl-tools cikarim ornekleriyle ayni secenekler. Derlenmis dosyalar arac surumune
        # baglidir; kartin TIDL surumu farkliysa oturum acilmayabilir ya da yanlis sonuc verebilir.
        # Bu durumda degerlendirme cokmesin diye CPU'ya dusulur (stderr'e yazilir).
        try:
            secenek = {"artifacts_folder": tidl_dizini, "debug_level": 0}
            if os.environ.get("TIDL_TOOLS_PATH"):  # x86 bilgisayarda benzetim icin
                secenek["tidl_tools_path"] = os.environ["TIDL_TOOLS_PATH"]
            s = ort.InferenceSession(model_yolu, providers=["TIDLExecutionProvider", "CPUExecutionProvider"],
                                     provider_options=[secenek, {}])
            if "TIDLExecutionProvider" not in s.get_providers():
                raise RuntimeError("oturum TIDLExecutionProvider olmadan acildi")
            fark = _tidl_saglama(s, cpu, (saglama_girdileri or _saglama_girdileri)())
            if not fark < TIDL_TOLERANS:
                raise RuntimeError(f"TIDL ve CPU ciktilari tutarsiz (en buyuk logit farki {fark:.3f})")
            return s, "TIDLExecutionProvider"
        except Exception as h:  # noqa: BLE001
            print(f"UYARI: TIDL kullanilamadi, CPU'ya dusuluyor: {h}", file=sys.stderr, flush=True)
    return cpu, "CPUExecutionProvider"


# INT8 nicemleme logitleri biraz oynatir; surum uyusmazligi ise anlamsiz cikti uretir.
TIDL_TOLERANS = 2.0


def _saglama_girdileri(adet=4):
    """Kalibrasyon (EGITIM) kayitlarindan birkac model girdisi; test-seti/ kullanilmaz."""
    kok = os.path.join(TAKIM_DIZINI, "training", "kalibrasyon")
    girdiler = []
    for sinif in ("saglam", "pervane_hasarli"):
        klasor = os.path.join(kok, sinif)
        if not os.path.isdir(klasor):
            continue
        for ad in sorted(os.listdir(klasor))[:adet // 2]:
            if ad.endswith(".wav"):
                sr, x = ses.wav_oku(os.path.join(klasor, ad))
                girdiler.append(G.model_girdisi(G.girdi(pencereler(x, sr)[0])))
    if not girdiler:  # klasor yoksa: sabit tohumlu yapay girdi
        rng = np.random.default_rng(0)
        girdiler = [rng.random((1, 3, MEL_BOYUT, MEL_BOYUT), dtype=np.float32) for _ in range(adet)]
    return girdiler


def _tidl_saglama(tidl, cpu, girdiler):
    """Ayni girdilerde TIDL ve CPU logitlerinin en buyuk farki."""
    ad = cpu.get_inputs()[0].name
    fark = 0.0
    for x in girdiler:
        a = tidl.run(None, {ad: x})[0]
        b = cpu.run(None, {ad: x})[0]
        if not np.all(np.isfinite(a)):
            return float("inf")
        fark = max(fark, float(np.max(np.abs(a - b))))
    return fark


def pencereler(x, sr):
    """Kaydi 16 kHz'e getirip 0,5 sn'lik pencerelere boler."""
    return G.pencereler(G.yeniden_ornekle(x, sr))


class SesSiniflandirici:
    def __init__(self, model_yolu=None, siniflar_yolu=None):
        model_yolu = model_yolu or os.path.join(MODEL_DIZINI, "pervanegoz_ses.onnx")
        self.siniflar = siniflari_oku(siniflar_yolu or os.path.join(MODEL_DIZINI, "siniflar.txt"))
        self.oturum, self.saglayici = oturum_ac(model_yolu, os.path.join(MODEL_DIZINI, "tidl"))
        self.giris = self.oturum.get_inputs()[0].name
        self.model_ms = []   # pencere basina yalnizca model suresi
        self.toplam_ms = []  # pencere basina oznitelik (log-mel) + model suresi

    def pencere_logit(self, parca, sr=G.HEDEF_SR):
        """parca: 16 kHz'te 0,5 sn (8000 ornek). Donus: ham logitler (sinif sirasiyla)."""
        t0 = time.perf_counter()
        g = G.model_girdisi(G.girdi(parca, sr))
        t1 = time.perf_counter()
        logit = self.oturum.run(None, {self.giris: g})[0][0]
        t2 = time.perf_counter()
        self.model_ms.append((t2 - t1) * 1000.0)
        self.toplam_ms.append((t2 - t0) * 1000.0)
        return np.asarray(logit, np.float64)

    def pencere_olasilik(self, parca, sr=G.HEDEF_SR):
        logit = self.pencere_logit(parca, sr)
        e = np.exp(logit - logit.max())
        return e / e.sum()

    def kayit_olasilik(self, x, sr):
        return np.mean([self.pencere_olasilik(p) for p in pencereler(x, sr)], axis=0)

    def dosya_tahmin(self, yol):
        sr, x = ses.wav_oku(yol)
        olas = self.kayit_olasilik(x, sr)
        return self.siniflar[int(olas.argmax())], olas
