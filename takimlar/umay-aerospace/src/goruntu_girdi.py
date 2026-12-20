"""Goruntu kolu: kayitta, egitimde ve kartta AYNI on isleme.

Donen pervane kamerada bulanik bir disk birakir ("dinamik parmak izi"). Ucu kesik kanat diskin dis
halkasini soluklastirir (dis yaricapi yalnizca saglam kanat tarar); dengesizlik ve titresim diskin
kenarini bulaniklastirir. Model bir kare penceresinden uc kanalli bir goruntu gorur:

    kanal 0: pencerenin ortalamasi     (disk izi)
    kanal 1: pencerenin standart sapmasi (nerede ne kadar degisim var)
    kanal 2: son kare                   (anlik goruntu)

Her kanal kendi icinde 0-1'e olceklenir: isik ve kamera kazanci farklari boylece azalir.

Kamera tarafi (bilgisayar ya da kart): on_isle() kareyi gri tona cevirir, pervane diskinin kare
kutusunu keser, KARE x KARE'ye kucultur. Model tarafi (kart): girdi() yalnizca numpy kullanir.
"""
import numpy as np

KARE = 128            # kesilen disk goruntusu (aktarilan/kaydedilen bicim), uint8 KARE x KARE
PENCERE_KARE = 16     # bir karar icin kare sayisi (30 fps'te ~0,53 sn)
ADIM_KARE = 8         # pencere kaydirma adimi
MODEL_BOYUT = 64      # model girisi 3 x 64 x 64


def kutu_kare(kutu, w, h):
    """[x, y, gen, yuk] kutusunu goruntu icinde kalan bir kareye cevirir (merkez korunur)."""
    x, y, kw, kh = [int(v) for v in kutu]
    k = max(8, min(max(kw, kh), w, h))
    cx, cy = x + kw // 2, y + kh // 2
    x0 = min(max(0, cx - k // 2), w - k)
    y0 = min(max(0, cy - k // 2), h - k)
    return x0, y0, k


def on_isle(kare, kutu=None):
    """Kamera karesi (BGR ya da gri) -> KARE x KARE uint8 gri disk goruntusu. OpenCV gerekir."""
    import cv2
    gri = kare if kare.ndim == 2 else cv2.cvtColor(kare, cv2.COLOR_BGR2GRAY)
    h, w = gri.shape
    if kutu is None:
        k = min(w, h)
        kutu = [(w - k) // 2, (h - k) // 2, k, k]
    x0, y0, k = kutu_kare(kutu, w, h)
    return cv2.resize(gri[y0:y0 + k, x0:x0 + k], (KARE, KARE), interpolation=cv2.INTER_AREA)


def _olcekle(g):
    g = g - g.min()
    m = g.max()
    return g / m if m > 1e-6 else np.zeros_like(g)


def _kucult(g):
    """KARE -> MODEL_BOYUT, blok ortalamasi (numpy)."""
    f = g.shape[0] // MODEL_BOYUT
    return g.reshape(MODEL_BOYUT, f, MODEL_BOYUT, f).mean(axis=(1, 3))


def kanallar(kareler):
    """(T, KARE, KARE) uint8 -> (3, MODEL_BOYUT, MODEL_BOYUT) float32, her kanal 0-1."""
    k = np.asarray(kareler, np.float32)
    return np.stack([_olcekle(_kucult(c)) for c in (k.mean(0), k.std(0), k[-1])]).astype(np.float32)


def hareket(kareler):
    """Pencere icindeki ortalama zamansal degisim (0-255 olcegi): motor duruyorsa kucuk."""
    return float(np.asarray(kareler, np.float32).std(0).mean())


def model_girdisi(kareler):
    """(T, KARE, KARE) uint8 -> modele verilecek (1, 3, 64, 64) float32."""
    return kanallar(kareler)[None]


def pencereler(kareler, uzunluk=PENCERE_KARE, adim=ADIM_KARE):
    return [kareler[b:b + uzunluk] for b in range(0, len(kareler) - uzunluk + 1, adim)]
