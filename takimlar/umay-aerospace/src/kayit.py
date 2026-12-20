"""Etiketli, kayipsiz veri kaydi.

Ornek:
    python3 kaynak/kayit.py --sinif dengesiz --pervane 05 --devir orta --isik a \
        --sure 60 --genislik 320 --yukseklik 240 --fps 120

Cikti (veri/ham/ altina):
    dengesiz_p05_orta_a_<tarih>.mkv   gri tonlu, FFV1 (kayipsiz) video
    dengesiz_p05_orta_a_<tarih>.csv   her karenin zaman damgasi (gercek fps icin)
    dengesiz_p05_orta_a_<tarih>.wav   --ses verilirse, ayni anda USB mikrofon kaydi

Neden kayipsiz: titresim bir-iki piksellik bir hareket. MP4/H.264 gibi
kayipli sikistirma bu kucuk hareketi silebilir.
"""
import argparse
import csv
import os
import time
from datetime import datetime

import cv2
import numpy as np

SINIFLAR = ["saglam", "dengesiz", "uc_hasarli", "gevsek"]
DEVIRLER = ["dusuk", "orta", "yuksek"]


def kamera_ac(kamera, genislik, yukseklik, fps, fourcc):
    cap = cv2.VideoCapture(kamera, cv2.CAP_V4L2)
    if not cap.isOpened():
        raise SystemExit(f"Kamera {kamera} acilamadi")
    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*fourcc))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, genislik)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, yukseklik)
    cap.set(cv2.CAP_PROP_FPS, fps)
    # Otomatik pozlamayi kapatmak titresim olcumunu kararli yapar (kameraya gore degisir)
    cap.set(cv2.CAP_PROP_AUTO_EXPOSURE, 1)
    return cap


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--sinif", required=True, choices=SINIFLAR)
    p.add_argument("--pervane", required=True, help="Pervane numarasi, or. 05")
    p.add_argument("--devir", required=True, choices=DEVIRLER)
    p.add_argument("--isik", default="a", help="Isik/aci ayari etiketi: a, b ...")
    p.add_argument("--sure", type=float, default=60.0, help="saniye")
    p.add_argument("--kamera", type=int, default=0)
    p.add_argument("--genislik", type=int, default=320)
    p.add_argument("--yukseklik", type=int, default=240)
    p.add_argument("--fps", type=int, default=120)
    p.add_argument("--fourcc", default="MJPG")
    p.add_argument("--cikti", default="veri/ham")
    p.add_argument("--onizleme", action="store_true", help="Kayit sirasinda pencere ac")
    p.add_argument("--ses", action="store_true", help="Mikrofondan es zamanli ses kaydet")
    p.add_argument("--mikrofon", default=None, help="sounddevice cihaz no/adi (bos: varsayilan)")
    p.add_argument("--ses-hizi", type=int, default=44100)
    a = p.parse_args()

    os.makedirs(a.cikti, exist_ok=True)
    zaman = datetime.now().strftime("%Y%m%d-%H%M%S")
    ad = f"{a.sinif}_p{a.pervane}_{a.devir}_{a.isik}_{zaman}"
    video_yolu = os.path.join(a.cikti, ad + ".mkv")
    csv_yolu = os.path.join(a.cikti, ad + ".csv")

    cap = kamera_ac(a.kamera, a.genislik, a.yukseklik, a.fps, a.fourcc)
    for _ in range(15):  # isinma
        cap.read()
    ok, kare = cap.read()
    if not ok:
        raise SystemExit("Kameradan kare okunamadi")
    h, w = kare.shape[:2]

    yazici = cv2.VideoWriter(video_yolu, cv2.VideoWriter_fourcc(*"FFV1"),
                             a.fps, (w, h), isColor=False)
    yedek = None
    if not yazici.isOpened():
        # FFV1 yoksa (OpenCV ffmpeg'siz derlenmisse) kareleri .npy olarak biriktir
        print("UYARI: FFV1 yazici acilamadi, .npy'ye yaziliyor")
        yedek = []

    ses_parcalari, ses_akisi = [], None
    if a.ses:
        import sounddevice as sd
        cihaz = int(a.mikrofon) if a.mikrofon and a.mikrofon.isdigit() else a.mikrofon
        ses_akisi = sd.InputStream(samplerate=a.ses_hizi, channels=1, dtype="int16",
                                   device=cihaz,
                                   callback=lambda veri, n, z, d: ses_parcalari.append(veri.copy()))

    print(f"Kayit basliyor: {ad} ({w}x{h}, {a.sure:.0f} sn, ses {'acik' if a.ses else 'kapali'})")
    damgalar = []
    if ses_akisi is not None:
        ses_akisi.start()
    t0 = time.perf_counter()
    while time.perf_counter() - t0 < a.sure:
        ok, kare = cap.read()
        if not ok:
            print("Kare kacti")
            continue
        t = time.perf_counter() - t0
        gri = cv2.cvtColor(kare, cv2.COLOR_BGR2GRAY)
        if yedek is None:
            yazici.write(gri)
        else:
            yedek.append(gri)
        damgalar.append(t)
        if a.onizleme:
            cv2.imshow("kayit", gri)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    if ses_akisi is not None:
        ses_akisi.stop()
        ses_akisi.close()
        from scipy.io import wavfile
        wavfile.write(os.path.join(a.cikti, ad + ".wav"), a.ses_hizi,
                      np.concatenate(ses_parcalari)[:, 0] if ses_parcalari else np.zeros(0, np.int16))
    cap.release()
    yazici.release()
    if yedek is not None:
        np.save(os.path.join(a.cikti, ad + ".npy"), np.stack(yedek))
        os.remove(video_yolu) if os.path.exists(video_yolu) else None

    with open(csv_yolu, "w", newline="") as f:
        yz = csv.writer(f)
        yz.writerow(["kare", "zaman_sn"])
        for i, t in enumerate(damgalar):
            yz.writerow([i, f"{t:.6f}"])

    if len(damgalar) > 1:
        fps = (len(damgalar) - 1) / (damgalar[-1] - damgalar[0])
        print(f"Bitti: {len(damgalar)} kare, olculen fps {fps:.1f}")


if __name__ == "__main__":
    main()
