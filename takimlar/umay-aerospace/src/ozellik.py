"""Dinamik parmak izi: bir kare penceresinden iki kol icin girdi uretir.

Kol A  disk_izi()           : donen pervanenin biraktigi iz, CNN girdisi (224x224x3)
Kol B  spektral_ozellikler(): marker titresimi + kanat ucu parlakligi spektrumu (63 sayi)

Butun fonksiyonlar gri tonlu kare dizisi alir: kareler.shape == (T, Y, X), uint8.
Bolgeler [x, y, w, h] bicimindedir (kalibrasyon.py'nin yazdigi roi.json).
"""
import cv2
import numpy as np

BANT_SAYISI = 14
SINYAL_ADLARI = ["marker_dx", "marker_dy", "parlaklik"]


def _kes(kareler, kutu):
    x, y, w, h = kutu
    return kareler[:, y:y + h, x:x + w]


# ---------------------------------------------------------------- Kol A
def disk_izi(kareler, disk_kutu, boyut=224):
    """Ortalama, standart sapma ve son kareden 3 kanalli goruntu.

    Ortalama: pervanenin donus boyunca biraktigi bulanik disk (kirik uc halka bosluk yapar).
    Std     : diskin neresinde ne kadar degisim var (dengesizlik kenari bulaniklastirir).
    Son kare: anlik goruntu, baglam icin.
    """
    k = _kes(kareler, disk_kutu).astype(np.float32)
    ort = k.mean(axis=0)
    std = k.std(axis=0)
    son = k[-1]

    def olcekle(g):
        g = g - g.min()
        m = g.max()
        return (g / m * 255.0) if m > 0 else g

    kanallar = [cv2.resize(olcekle(g), (boyut, boyut), interpolation=cv2.INTER_AREA)
                for g in (ort, std, son)]
    return np.stack(kanallar, axis=-1).astype(np.uint8)


# ---------------------------------------------------------------- Kol B
def marker_kaymasi(kareler, marker_kutu):
    """Marker'in ilk kareye gore alt-piksel kaymasi (faz korelasyonu). Donus: dx, dy (T,)."""
    k = _kes(kareler, marker_kutu).astype(np.float32)
    pencere = cv2.createHanningWindow((k.shape[2], k.shape[1]), cv2.CV_32F)
    ref = k[0]
    dx = np.zeros(len(k), np.float32)
    dy = np.zeros(len(k), np.float32)
    for i in range(1, len(k)):
        (sx, sy), _ = cv2.phaseCorrelate(ref, k[i], pencere)
        dx[i], dy[i] = sx, sy
    return dx, dy


def parlaklik_sinyali(kareler, kutu):
    return _kes(kareler, kutu).reshape(len(kareler), -1).mean(axis=1).astype(np.float32)


def spektrum(sinyal, fps):
    s = np.asarray(sinyal, np.float64)
    s = s - np.polyval(np.polyfit(np.arange(len(s)), s, 1), np.arange(len(s)))  # trend sil
    s = s * np.hanning(len(s))
    genlik = np.abs(np.fft.rfft(s)) / len(s)
    frekans = np.fft.rfftfreq(len(s), d=1.0 / fps)
    return frekans, genlik


def sinyal_ozellikleri(sinyal, fps, bant_sayisi=BANT_SAYISI):
    """Tek sinyal icin 7 + bant_sayisi ozellik."""
    f, g = spektrum(sinyal, fps)
    g, f = g[1:], f[1:]  # DC'yi at
    toplam = g.sum() + 1e-12
    sirali = np.argsort(g)[::-1]
    t1, t2 = sirali[0], sirali[1]
    rms = float(np.sqrt(np.mean((np.asarray(sinyal) - np.mean(sinyal)) ** 2)))
    merkez = float((f * g).sum() / toplam)
    duzluk = float(np.exp(np.mean(np.log(g + 1e-12))) / (g.mean() + 1e-12))
    bantlar = np.array_split(g, bant_sayisi)
    bant_enerji = [float(np.log1p(1e3 * (b ** 2).sum())) for b in bantlar]
    nyq = fps / 2.0
    return [rms, f[t1] / nyq, g[t1], f[t2] / nyq, g[t2], merkez / nyq, duzluk] + bant_enerji


def spektral_ozellikler(kareler, fps, roi):
    """Kol B vektoru: 3 sinyal x 21 = 63 sayi."""
    dx, dy = marker_kaymasi(kareler, roi["marker"])
    p = parlaklik_sinyali(kareler, roi["parlaklik"])
    vektor = []
    for s in (dx, dy, p):
        vektor += sinyal_ozellikleri(s, fps)
    return np.asarray(vektor, np.float32)


def ozellik_adlari():
    taban = ["rms", "tepe1_f", "tepe1_a", "tepe2_f", "tepe2_a", "merkez_f", "duzluk"]
    taban += [f"bant{i:02d}" for i in range(BANT_SAYISI)]
    return [f"{s}_{t}" for s in SINYAL_ADLARI for t in taban]


def pencereler(kareler, uzunluk=64, adim=32):
    """Uzun bir kaydi ust uste binen pencerelere boler."""
    for bas in range(0, len(kareler) - uzunluk + 1, adim):
        yield kareler[bas:bas + uzunluk]
