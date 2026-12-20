"""Ses on egitim modelini bir .wav dosyasi uzerinde dener.

    python egitim/ses_dene.py kayit.wav
    python egitim/ses_dene.py kayit.wav --model model/ses_on_egitim/ses_cnn_tii.onnx

Dosyayi 1 sn'lik parcalara boler, her parcayi ONNX modeline verir ve
parca parca tahmini, sonra da genel karari yazar. Kartta calisacak cikarimin
ayni adimlarini (log_mel -> /255 -> ONNX) kullanir.

Not: bu model TII verisiyle (ucan drone) egitildi. Tezgahtaki kendi kayitlarimizda
"saglam / kirik" karari yol gosterici olabilir ama kesin degildir.
"""
import argparse
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
import ses  # noqa: E402

SINIFLAR = ["normal", "1_kirik", "2_kirik", "3_4_kirik"]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("wav")
    p.add_argument("--model", default=os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                                   "on_egitim", "ses_cnn_tii.onnx"))
    a = p.parse_args()

    import onnxruntime as ort
    oturum = ort.InferenceSession(a.model, providers=["CPUExecutionProvider"])

    sr, x = ses.wav_oku(a.wav)
    n = sr  # 1 sn
    if len(x) < n:
        raise SystemExit("Kayit 1 saniyeden kisa")
    print(f"{os.path.basename(a.wav)}: {len(x) / sr:.1f} sn, {sr} Hz")
    if sr != 16000:
        print("UYARI: model 16 kHz ile egitildi; farkli hiz sonucu etkileyebilir")

    sayac, sureler = np.zeros(4, int), []
    for i in range(0, len(x) - n + 1, n):
        parca = x[i:i + n]
        g = ses.log_mel(parca, sr, boyut=64).astype(np.float32).transpose(2, 0, 1)[None] / 255.0
        t0 = time.perf_counter()
        logit = oturum.run(None, {"mel": g})[0][0]
        sureler.append((time.perf_counter() - t0) * 1000)
        olas = np.exp(logit - logit.max()); olas /= olas.sum()
        k = int(olas.argmax()); sayac[k] += 1
        devir = ses.devir_tahmini(parca, sr)[1]
        print(f"  {i // n:4d}. sn  {SINIFLAR[k]:10s} (%{olas[k] * 100:5.1f})  "
              f"kirik olasiligi %{(1 - olas[0]) * 100:5.1f}  devir ~{devir:6.0f} rpm")

    toplam = sayac.sum()
    kirik = toplam - sayac[0]
    print(f"\nGenel: {toplam} parcanin {sayac[0]}'i saglam, {kirik}'i kirik gorundu -> "
          f"{'KIRIK' if kirik > toplam / 2 else 'SAGLAM'}")
    print(f"Ortalama model suresi {np.mean(sureler):.2f} ms / parca (bu bilgisayarda, CPU)")


if __name__ == "__main__":
    main()
