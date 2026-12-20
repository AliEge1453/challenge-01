"""Gorev A (saglam / pervane hasarli) model girdisi: egitim ve kart ayni fonksiyonu kullanir.

- Ses once 16 kHz tek kanala getirilir (kartta mikrofon 44.1/48 kHz olabilir).
- 0,5 sn'lik pencereler (KAIST drone arıza seti 0,5 sn klip oldugu icin).
- Her pencere: log-mel + zaman turevi + frekans turevi, 64x64x3 (ses.log_mel).
  n_fft 2048, atlama 96 -> 8000 ornekte 63 cerceve, 64'e olceklenir.
- Her kanal pencere icinde 0-255'e olceklenir; mutlak ses seviyesi modele girmez.
"""
import numpy as np

import ses

HEDEF_SR = 16000
PENCERE_SN = 0.5
N_FFT = 2048
ATLAMA = 96
MEL_BOYUT = 64


def yeniden_ornekle(x, sr, hedef=HEDEF_SR):
    """FFT ile bant sinirli yeniden ornekleme (yalnizca numpy)."""
    x = np.asarray(x, np.float32)
    if int(sr) == hedef or len(x) == 0:
        return x
    n = len(x)
    m = int(round(n * hedef / float(sr)))
    X = np.fft.rfft(x.astype(np.float64))
    k = m // 2 + 1
    Y = np.zeros(k, np.complex128)
    Y[:min(k, len(X))] = X[:min(k, len(X))]
    return (np.fft.irfft(Y, m) * (m / n)).astype(np.float32)


def pencereler(x, sr=HEDEF_SR, adim_sn=None):
    """Sabit uzunluklu pencereler. Kisa kayit sifirla doldurulur."""
    n = int(round(PENCERE_SN * sr))
    adim = int(round((adim_sn or PENCERE_SN) * sr))
    if len(x) < n:
        x = np.pad(x, (0, n - len(x)))
    return [x[i:i + n] for i in range(0, len(x) - n + 1, adim)]


def girdi(parca, sr=HEDEF_SR):
    """uint8 (64, 64, 3) goruntu. Modele (1, 3, 64, 64) float/255 olarak verilir."""
    return ses.log_mel(parca, sr, n_fft=N_FFT, atlama=ATLAMA, boyut=MEL_BOYUT)


def model_girdisi(goruntu):
    """uint8 (64,64,3) -> float32 (1,3,64,64) 0-1 araliginda."""
    return (goruntu.astype(np.float32).transpose(2, 0, 1)[None] / 255.0).astype(np.float32)
