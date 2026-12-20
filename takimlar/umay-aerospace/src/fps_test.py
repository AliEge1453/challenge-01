"""Kameranin gercekte kac fps verdigini olcer.

Kullanim:
    python3 kaynak/fps_test.py --kamera 0

Her cozunurluk / format icin kamerayi acar, 3 saniye kare okur ve
olculen fps'i yazar. Kameranin "ayarlandi" dedigi fps ile gercek fps
cogu zaman farklidir; veri toplamadan once buna bakmak gerekir.
"""
import argparse
import time

import cv2

DENEMELER = [
    # (genislik, yukseklik, istenen_fps, fourcc)
    (320, 240, 187, "YUYV"),
    (320, 240, 120, "MJPG"),
    (640, 480, 120, "MJPG"),
    (640, 480, 60, "MJPG"),
    (640, 480, 30, "YUYV"),
    (1280, 720, 60, "MJPG"),
]


def olc(kamera, genislik, yukseklik, fps, fourcc, sure=3.0):
    cap = cv2.VideoCapture(kamera, cv2.CAP_V4L2)
    if not cap.isOpened():
        return None
    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*fourcc))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, genislik)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, yukseklik)
    cap.set(cv2.CAP_PROP_FPS, fps)
    # Ilk kareler genelde yavas gelir, isinma
    for _ in range(10):
        cap.read()
    n, t0 = 0, time.perf_counter()
    while time.perf_counter() - t0 < sure:
        ok, kare = cap.read()
        if not ok:
            break
        n += 1
    gecen = time.perf_counter() - t0
    gercek_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    gercek_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    cap.release()
    return gercek_w, gercek_h, n / gecen if gecen > 0 else 0.0


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--kamera", type=int, default=0)
    a = p.parse_args()
    print(f"{'istenen':>22} | {'gercek cozunurluk':>17} | olculen fps")
    for w, h, fps, fcc in DENEMELER:
        sonuc = olc(a.kamera, w, h, fps, fcc)
        istenen = f"{w}x{h}@{fps} {fcc}"
        if sonuc is None:
            print(f"{istenen:>22} | kamera acilamadi")
            continue
        gw, gh, gfps = sonuc
        print(f"{istenen:>22} | {gw:>8}x{gh:<8} | {gfps:6.1f}")


if __name__ == "__main__":
    main()
