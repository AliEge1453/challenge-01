"""Kendi duzenegimizden etiketli kayit: kamera (pervane diski) + mikrofon, ayni anda.

    python src/kamera_kayit.py --roi-sec                       # bir kez: pervane diskini fareyle sec
    python src/kamera_kayit.py --sinif saglam --etiket a1      # 20 sn kayit
    python src/kamera_kayit.py --sinif pervane_hasarli --etiket a1

--etiket bir DUZENEK AYARI'dir (ornek a1 = isik/aci a, devir 1). Ayni ayar her iki sinif icin de
kaydedilmeli; egitim/test bolmesi etiket bazinda yapilir (ayni ayarin pencereleri hem egitimde hem
testte olmaz).

Cikti (--cikti, varsayilan E:/pervanegoz_veri/kendi_kayit ya da ./veri/kendi_kayit):
    <sinif>_<etiket>_<zaman>.npy   (T, 128, 128) uint8 gri disk goruntuleri (src/goruntu_girdi.py)
    <sinif>_<etiket>_<zaman>.wav   16 kHz mono ses (--sessiz ile kapatilir)
    <sinif>_<etiket>_<zaman>.json  fps, kare sayisi, kutu, kamera
    <sinif>_<etiket>_<zaman>.jpg   ilk tam kare (belge icin)

Pencere acikken: q / ESC kaydi erken bitirir.
"""
import argparse
import json
import os
import sys
import time
import wave
from datetime import datetime

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import goruntu_girdi as GG  # noqa: E402

SINIFLAR = ["saglam", "pervane_hasarli"]
KOK = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
VARSAYILAN_ROI = os.path.join(KOK, "roi.json")


def kamera_ac(no, genislik, yukseklik, fps):
    arka = cv2.CAP_DSHOW if os.name == "nt" else cv2.CAP_V4L2
    cap = cv2.VideoCapture(no, arka)
    if not cap.isOpened():
        cap = cv2.VideoCapture(no)
    if not cap.isOpened():
        raise SystemExit(f"Kamera {no} acilamadi")
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, genislik)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, yukseklik)
    cap.set(cv2.CAP_PROP_FPS, fps)
    kareler = []
    for _ in range(30):  # isinma, otomatik pozlama otursun
        ok, k = cap.read()
        if ok:
            kareler.append(k)
    son = np.stack(kareler[-8:]).astype(np.float32) if len(kareler) >= 8 else None
    if son is not None and son.std(0).mean() < 0.05:  # gercek kamerada gurultu her zaman vardir
        print("UYARI: kamera hep ayni kareyi veriyor; kamera kapali olabilir (gizlilik kapagi, klavyedeki "
              "kamera tusu ya da Ayarlar > Gizlilik > Kamera). Goruntu: ilk kayit .jpg dosyasi.", file=sys.stderr)
    return cap


def roi_sec(cap, yol):
    ok, kare = cap.read()
    if not ok:
        raise SystemExit("Kameradan kare okunamadi")
    print("Pervane diskini (pervanenin dondugu alanin TAMAMI) fareyle cizin, ENTER ile onaylayin.")
    x, y, w, h = cv2.selectROI("Pervane diskini sec, ENTER", kare, showCrosshair=True)
    cv2.destroyAllWindows()
    if w == 0 or h == 0:
        raise SystemExit("Secim yapilmadi")
    with open(yol, "w", encoding="utf-8") as f:
        json.dump({"disk": [int(x), int(y), int(w), int(h)], "kare_boyut": [kare.shape[1], kare.shape[0]]}, f)
    print(f"Kaydedildi: {yol} -> {[int(x), int(y), int(w), int(h)]}")


def roi_oku(yol):
    if not os.path.exists(yol):
        return None
    with open(yol, encoding="utf-8") as f:
        return json.load(f)["disk"]


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--sinif", choices=SINIFLAR)
    p.add_argument("--etiket", default="a1", help="duzenek ayari etiketi (isik/aci/devir), ornek a1")
    p.add_argument("--sure", type=float, default=20.0)
    p.add_argument("--kamera", type=int, default=0)
    p.add_argument("--genislik", type=int, default=640)
    p.add_argument("--yukseklik", type=int, default=480)
    p.add_argument("--fps", type=int, default=30)
    p.add_argument("--roi", default=VARSAYILAN_ROI)
    p.add_argument("--roi-sec", action="store_true", help="pervane diskini sec ve cik")
    p.add_argument("--sessiz", action="store_true", help="ses kaydetme")
    p.add_argument("--mikrofon", help="sounddevice cihaz no (python src/mikrofon_aktar.py --liste)")
    p.add_argument("--cikti", default="E:/pervanegoz_veri/kendi_kayit" if os.path.isdir("E:/")
                   else os.path.join(KOK, "veri", "kendi_kayit"))
    a = p.parse_args()

    cap = kamera_ac(a.kamera, a.genislik, a.yukseklik, a.fps)
    if a.roi_sec:
        roi_sec(cap, a.roi)
        cap.release()
        return
    if not a.sinif:
        raise SystemExit("--sinif saglam|pervane_hasarli gerekli")
    kutu = roi_oku(a.roi)
    if kutu is None:
        raise SystemExit(f"{a.roi} yok: once python src/kamera_kayit.py --roi-sec")

    os.makedirs(a.cikti, exist_ok=True)
    ad = f"{a.sinif}_{a.etiket}_{datetime.now().strftime('%Y%m%d-%H%M%S')}"
    taban = os.path.join(a.cikti, ad)

    ses_parcalari, akis = [], None
    if not a.sessiz:
        import sounddevice as sd
        mik = int(a.mikrofon) if a.mikrofon and a.mikrofon.isdigit() else a.mikrofon
        akis = sd.InputStream(samplerate=16000, channels=1, dtype="int16", device=mik,
                              callback=lambda v, n, z, d: ses_parcalari.append(v.copy()))

    kareler, damgalar, ilk = [], [], None
    print(f"Kayit: {ad}  ({a.sure:.0f} sn)  q/ESC: erken bitir")
    if akis is not None:
        akis.start()
    t0 = time.perf_counter()
    while time.perf_counter() - t0 < a.sure:
        ok, kare = cap.read()
        if not ok:
            continue
        t = time.perf_counter() - t0
        if ilk is None:
            ilk = kare.copy()
        disk = GG.on_isle(kare, kutu)
        kareler.append(disk)
        damgalar.append(t)
        goster = kare.copy()
        x0, y0, k = GG.kutu_kare(kutu, kare.shape[1], kare.shape[0])
        cv2.rectangle(goster, (x0, y0), (x0 + k, y0 + k), (0, 255, 0), 2)
        cv2.putText(goster, f"{a.sinif} {a.etiket}  {a.sure - t:4.1f} sn", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
        cv2.imshow("PervaneGoz kayit", goster)
        if cv2.waitKey(1) & 0xFF in (ord("q"), 27):
            break
    if akis is not None:
        akis.stop(); akis.close()
    cap.release()
    cv2.destroyAllWindows()

    if len(kareler) < GG.PENCERE_KARE:
        raise SystemExit("Cok az kare kaydedildi")
    np.save(taban + ".npy", np.stack(kareler))
    if ilk is not None:
        cv2.imwrite(taban + ".jpg", ilk)
    fps = (len(damgalar) - 1) / max(1e-6, damgalar[-1] - damgalar[0])
    if ses_parcalari:
        ses = np.concatenate(ses_parcalari)[:, 0]
        with wave.open(taban + ".wav", "wb") as w:
            w.setnchannels(1); w.setsampwidth(2); w.setframerate(16000)
            w.writeframes(ses.astype("<i2").tobytes())
    with open(taban + ".json", "w", encoding="utf-8") as f:
        json.dump({"sinif": a.sinif, "etiket": a.etiket, "kare": len(kareler), "fps": round(fps, 2),
                   "kutu": kutu, "kamera": a.kamera, "cozunurluk": [a.genislik, a.yukseklik],
                   "ses_sn": round(sum(len(s) for s in ses_parcalari) / 16000, 2)}, f, indent=1)
    print(f"Bitti: {len(kareler)} kare, {fps:.1f} fps -> {taban}.npy")


if __name__ == "__main__":
    main()
