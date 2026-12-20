"""Ses kolu (Kol C): motor + pervane sesinden parmak izi.

Iki cikti:
  log_mel()            : CNN girdisi (mel spektrogram goruntusu, 3 kanal, 224x224)
  ses_ozellikleri()    : 32 sayilik vektor (devir, harmonik oranlari, spektral sekil)

Fikir: pervane her turda kanat_sayisi kadar "vuru" yapar. En guclu tonal tepe
kanat gecis frekansidir (BPF). Donus frekansi f_rot = BPF / kanat_sayisi.
- Dengesiz pervane: 1x (f_rot) harmonigi buyur.
- Uc hasarli pervane: kanatlar farkli oldugu icin tek harmonikler (1x, 3x) ve
  genis bantli gurultu artar.
- Gevsek montaj: alt harmonikler ve tikirti (genis bant, duzluk artar).
Mikrofon ornekleme hizi (16-48 kHz) kamera fps'inden cok yuksek oldugu icin
seste ortusme (aliasing) yok; devir buradan dogrudan okunur.
"""
import functools
import wave

import numpy as np

HARMONIK_SAYISI = 8
BANT_SAYISI = 16


def wav_oku(yol):
    """16/24/32 bit PCM WAV okur (yalnizca standart kutuphane + numpy). Donus: (sr, float32 mono).

    yol bir dosya yolu ya da okunabilir dosya nesnesi (ornegin tar icinden BytesIO) olabilir.
    """
    with wave.open(yol if hasattr(yol, "read") else str(yol), "rb") as w:
        sr, kanal, genislik = w.getframerate(), w.getnchannels(), w.getsampwidth()
        ham = w.readframes(w.getnframes())
    if genislik == 2:
        x = np.frombuffer(ham, dtype="<i2").astype(np.float32) / 32768.0
    elif genislik == 3:
        b = np.frombuffer(ham, dtype=np.uint8).reshape(-1, 3).astype(np.int32)
        v = b[:, 0] | (b[:, 1] << 8) | (b[:, 2] << 16)
        v = np.where(v >= 1 << 23, v - (1 << 24), v)
        x = v.astype(np.float32) / float(1 << 23)
    elif genislik == 4:
        x = np.frombuffer(ham, dtype="<i4").astype(np.float32) / float(1 << 31)
    else:
        raise ValueError(f"{yol}: desteklenmeyen ornek genisligi ({8 * genislik} bit)")
    if kanal > 1:
        x = x.reshape(-1, kanal).mean(axis=1)
    return sr, x


def wav_yaz(yol, x, sr):
    x16 = (np.clip(np.asarray(x, np.float32), -1.0, 1.0) * 32767.0).astype("<i2")
    with wave.open(str(yol), "wb") as w:
        w.setnchannels(1); w.setsampwidth(2); w.setframerate(int(sr))
        w.writeframes(x16.tobytes())


def _yeniden_boyutla(g, boyut):
    """2B diziyi (boyut x boyut) olcegine dogrusal ara degerlemeyle getirir (OpenCV gerektirmez)."""
    g = np.asarray(g, np.float32)
    h, w = g.shape
    ys = (np.arange(boyut) + 0.5) * h / boyut - 0.5
    xs = (np.arange(boyut) + 0.5) * w / boyut - 0.5
    satir = np.stack([np.interp(xs, np.arange(w), r) for r in g])           # (h, boyut)
    return np.stack([np.interp(ys, np.arange(h), c) for c in satir.T], 1)   # (boyut, boyut)


@functools.lru_cache(maxsize=8)
def _mel_filtre(sr, n_fft, n_mel, fmin=20.0, fmax=None):
    fmax = fmax or sr / 2
    mel = lambda f: 2595 * np.log10(1 + f / 700.0)
    imel = lambda m: 700 * (10 ** (m / 2595.0) - 1)
    noktalar = imel(np.linspace(mel(fmin), mel(fmax), n_mel + 2))
    kutu = np.floor((n_fft + 1) * noktalar / sr).astype(int)
    F = np.zeros((n_mel, n_fft // 2 + 1), np.float32)
    for i in range(n_mel):
        a, b, c = kutu[i], kutu[i + 1], kutu[i + 2]
        if b > a:
            F[i, a:b] = (np.arange(a, b) - a) / (b - a)
        if c > b:
            F[i, b:c] = (c - np.arange(b, c)) / (c - b)
    return F


def log_mel(x, sr, n_fft=2048, atlama=256, n_mel=96, boyut=224):
    """Mel spektrogram + zaman turevi + frekans turevi, 3 kanalli uint8."""
    pencere = np.hanning(n_fft).astype(np.float32)
    if len(x) < n_fft:
        x = np.pad(x, (0, n_fft - len(x)))
    kareler = np.lib.stride_tricks.sliding_window_view(x, n_fft)[::atlama] * pencere
    guc = np.abs(np.fft.rfft(kareler, axis=1)) ** 2
    m = np.log10(_mel_filtre(sr, n_fft, n_mel) @ guc.T + 1e-10)  # (n_mel, zaman)
    dz = np.gradient(m, axis=1)
    df = np.gradient(m, axis=0)

    def olcekle(g):
        g = g - g.min()
        return g / (g.max() + 1e-12) * 255.0

    kanallar = [_yeniden_boyutla(olcekle(g), boyut) for g in (m, dz, df)]
    return np.stack(kanallar, axis=-1).astype(np.uint8)


def spektrum(x, sr):
    x = np.asarray(x, np.float64)
    x = (x - x.mean()) * np.hanning(len(x))
    g = np.abs(np.fft.rfft(x)) / len(x)
    f = np.fft.rfftfreq(len(x), 1.0 / sr)
    return f, g


def devir_tahmini(x, sr, kanat_sayisi=2, bpf_araligi=(40.0, 1500.0)):
    """En guclu tonal tepeyi BPF kabul eder. Donus: (f_rot Hz, rpm)."""
    f, g = spektrum(x, sr)
    maske = (f >= bpf_araligi[0]) & (f <= bpf_araligi[1])
    bpf = f[maske][np.argmax(g[maske])]
    f_rot = bpf / kanat_sayisi
    return float(f_rot), float(f_rot * 60.0)


def _tepe_genlik(f, g, hedef, tolerans=0.03):
    m = (f > hedef * (1 - tolerans)) & (f < hedef * (1 + tolerans))
    return float(g[m].max()) if m.any() else 0.0


def ses_ozellikleri(x, sr, kanat_sayisi=2):
    """32 sayi: [f_rot/1000, rms, 8 harmonik orani, merkez, duzluk, tek/cift orani, 16 bant, 3 yedek]."""
    f, g = spektrum(x, sr)
    f_rot, _ = devir_tahmini(x, sr, kanat_sayisi)
    bpf_g = _tepe_genlik(f, g, f_rot * kanat_sayisi) + 1e-12
    harmonikler = [_tepe_genlik(f, g, k * f_rot) / bpf_g for k in range(1, HARMONIK_SAYISI + 1)]
    tek = sum(harmonikler[0::2])
    cift = sum(harmonikler[1::2]) + 1e-12
    gg, ff = g[1:], f[1:]
    merkez = float((ff * gg).sum() / (gg.sum() + 1e-12)) / (sr / 2)
    duzluk = float(np.exp(np.mean(np.log(gg + 1e-12))) / (gg.mean() + 1e-12))
    # log aralikli bantlar 20 Hz - sr/2
    kenarlar = np.geomspace(20.0, sr / 2, BANT_SAYISI + 1)
    bant = [float(np.log1p(1e6 * (g[(f >= a) & (f < b)] ** 2).sum()))
            for a, b in zip(kenarlar[:-1], kenarlar[1:])]
    rms = float(np.sqrt(np.mean(np.asarray(x, np.float64) ** 2)))
    v = [f_rot / 1000.0, rms] + harmonikler + [merkez, duzluk, tek / cift] + bant + [0.0, 0.0, 0.0]
    return np.asarray(v, np.float32)


def ozellik_adlari():
    return (["f_rot_khz", "rms"] + [f"h{k}_oran" for k in range(1, HARMONIK_SAYISI + 1)]
            + ["merkez", "duzluk", "tek_cift"] + [f"bant{i:02d}" for i in range(BANT_SAYISI)]
            + ["yedek0", "yedek1", "yedek2"])
