"""Duzenek icin bolge (ROI) secimi. Kamera ve motor yerinden oynamadikca bir kez yapilir.

    python3 kaynak/kalibrasyon.py --kamera 0

Sirayla uc kutu cizdirir (fareyle surukle, ENTER ile onayla):
  1. Pervane diski (pervanenin dondugu alanin tamami, kare olsun)
  2. Marker (motor baglanti plakasindaki dama desenli cikartma)
  3. Parlaklik bolgesi (kanat ucunun gectigi kucuk bir alan)
Sonuc roi.json dosyasina yazilir; kayit ve cikarim bunu kullanir.
"""
import argparse
import json

import cv2


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--kamera", type=int, default=0)
    p.add_argument("--genislik", type=int, default=320)
    p.add_argument("--yukseklik", type=int, default=240)
    p.add_argument("--cikti", default="roi.json")
    a = p.parse_args()

    cap = cv2.VideoCapture(a.kamera, cv2.CAP_V4L2)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, a.genislik)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, a.yukseklik)
    for _ in range(15):
        cap.read()
    ok, kare = cap.read()
    cap.release()
    if not ok:
        raise SystemExit("Kare okunamadi")

    roi = {}
    for ad, aciklama in [("disk", "Pervane diski"), ("marker", "Marker"),
                         ("parlaklik", "Kanat ucu bolgesi")]:
        x, y, w, h = cv2.selectROI(aciklama + " sec, ENTER", kare, showCrosshair=True)
        roi[ad] = [int(x), int(y), int(w), int(h)]
    cv2.destroyAllWindows()
    roi["cozunurluk"] = [kare.shape[1], kare.shape[0]]
    with open(a.cikti, "w") as f:
        json.dump(roi, f, indent=2)
    print("Kaydedildi:", a.cikti, roi)


if __name__ == "__main__":
    main()
