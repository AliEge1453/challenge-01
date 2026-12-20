"""Bilgisayarin kamerasini SSH ile uzaktaki T3-GEM-O1'e aktarir; goruntu demosu kartta calisir.

Uzaktan erisim kartinda kamera yoktur. Bu betik kameradan kareyi alir, pervane diski kutusunu
(roi.json, src/kamera_kayit.py --roi-sec) keser, 128x128 gri kareyi SSH ile karttaki
`src/canli_demo.py --goruntu --stdin`'e yollar. Pencere ortalamasi/std, model (TIDL) ve karar
KARTTA hesaplanir; kartin ekrani bu terminalde gorunur. Bilgisayarda bir onizleme penceresi acilir
(kamera + kutu), videoda pervane ile birlikte gosterilir. Goruntu hicbir yere kaydedilmez.

    python src/kamera_aktar.py --ssh kullanici@sunucu --uzak-dizin challenge-01/takimlar/umay-aerospace
    python src/kamera_aktar.py --yerel                  # kart yerine bu bilgisayarda dene
    python src/kamera_aktar.py --yerel -- --ayarsiz     # -- sonrasi canli_demo.py'ye gecer

Gereken: pip install opencv-python numpy
"""
import argparse
import json
import os
import queue
import subprocess
import sys
import threading
import time

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import goruntu_girdi as GG  # noqa: E402
from kamera_kayit import VARSAYILAN_ROI, kamera_ac, roi_oku  # noqa: E402
from mikrofon_aktar import baglanti_argumanlari, demo_komutu  # noqa: E402


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--kamera", type=int, default=0)
    p.add_argument("--genislik", type=int, default=640)
    p.add_argument("--yukseklik", type=int, default=480)
    p.add_argument("--fps", type=int, default=15, help="gonderilen kare hizi (kayittaki fps'e yakin olsun)")
    p.add_argument("--roi", default=VARSAYILAN_ROI)
    p.add_argument("--onizlemesiz", action="store_true", help="kamera penceresini acma")
    baglanti_argumanlari(p)
    a = p.parse_args()

    kutu = roi_oku(a.roi)
    if kutu is None:
        raise SystemExit(f"{a.roi} yok: once python src/kamera_kayit.py --roi-sec")
    komut = demo_komutu(a, ["--goruntu", "--stdin", "--fps", str(a.fps)])
    cap = kamera_ac(a.kamera, a.genislik, a.yukseklik, 30)
    if os.name == "nt":
        os.system("")  # ANSI renkleri
    print(f"Kamera {a.kamera} -> {'bu bilgisayar' if a.yerel else a.ssh}, {a.fps} fps", file=sys.stderr, flush=True)
    surec = subprocess.Popen(komut, stdin=subprocess.PIPE)
    kuyruk = queue.Queue(maxsize=60)
    dusen = [0]

    def yaz():
        try:
            while True:
                b = kuyruk.get()
                if b is None:
                    break
                surec.stdin.write(b)
                surec.stdin.flush()
        except (BrokenPipeError, OSError):
            pass

    threading.Thread(target=yaz, daemon=True).start()
    aralik = 1.0 / a.fps
    sonraki = time.perf_counter()
    try:
        while surec.poll() is None:
            ok, kare = cap.read()
            if not ok:
                continue
            simdi = time.perf_counter()
            if simdi >= sonraki:  # kameranin fps'i ne olursa olsun --fps'te gonder
                sonraki = max(sonraki + aralik, simdi)
                try:
                    kuyruk.put_nowait(GG.on_isle(kare, kutu).tobytes())
                except queue.Full:
                    dusen[0] += 1
            if not a.onizlemesiz:
                x0, y0, k = GG.kutu_kare(kutu, kare.shape[1], kare.shape[0])
                cv2.rectangle(kare, (x0, y0), (x0 + k, y0 + k), (0, 255, 0), 2)
                cv2.putText(kare, "PervaneGoz kamera -> O1", (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
                cv2.imshow("PervaneGoz kamera", kare)
                if cv2.waitKey(1) & 0xFF in (ord("q"), 27):
                    break
    except KeyboardInterrupt:
        pass
    finally:
        kuyruk.put(None)
        try:
            surec.stdin.close()
        except OSError:
            pass
        try:
            surec.wait(timeout=5)
        except subprocess.TimeoutExpired:
            surec.terminate()
        cap.release()
        cv2.destroyAllWindows()
    if dusen[0]:
        print(f"Uyari: {dusen[0]} kare gonderilemedi (baglanti yavas).", file=sys.stderr)


if __name__ == "__main__":
    np.zeros(1)
    main()
