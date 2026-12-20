"""Duran pervane videolarini/fotograflarini foto kolunun bicimine cevirir.

    python -P training/foto_donustur.py --girdi E:/pervanegoz_veri/foto/ham

Dosya adlari: <sinif>_<etiket>[_herhangi].mp4|.mov|.jpg|.png
  sinif : saglam | pervane_hasarli
  etiket: PERVANE + ZEMIN, ornek p1z1 (pervane 1, zemin 1). Ayni pervane farkli zeminlerde ayri
          etiketlerle cekilir. Egitim/test bolmesi PERVANE bazindadir (training/foto_egit.py):
          testteki pervaneler egitimde hic gorulmez.
Ornek: saglam_p1z1.mp4, saglam_p2z1.mp4, pervane_hasarli_p5z2.mp4

Videodan --fps (varsayilan 4) kare alinir; bulanik kareler (Laplace varyansi dusuk) atilir.
Kare ortasindaki kare bolge kullanilir (src/foto_girdi.py): pervaneyi kadrajin ortasinda tutun.
Cikti (--cikti, varsayilan --girdi'nin ust klasoru): <sinif>_<etiket>_<kaynak>.npy (N,128,128,3) + .json
"""
import argparse
import glob
import json
import os
import re
import sys

import cv2
import numpy as np

KOK = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(KOK, "src"))
import foto_girdi as FG  # noqa: E402

AD = re.compile(r"^(saglam|pervane_hasarli)_([a-z0-9]+)", re.I)
VIDEO = (".mp4", ".mov", ".m4v", ".avi", ".mkv", ".3gp")
FOTO = (".jpg", ".jpeg", ".png")


def keskinlik(bgr):
    return float(cv2.Laplacian(cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY), cv2.CV_64F).var())


def video_kareleri(yol, fps):
    cap = cv2.VideoCapture(yol)
    kfps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    kareler, i, sonraki = [], 0, 0.0
    while True:
        ok, k = cap.read()
        if not ok:
            break
        t = i / kfps
        i += 1
        if t + 1e-9 >= sonraki:
            sonraki += 1.0 / fps
            kareler.append(k)
    cap.release()
    return kareler


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--girdi", required=True)
    p.add_argument("--cikti")
    p.add_argument("--fps", type=float, default=4.0)
    p.add_argument("--bulaniklik", type=float, default=0.35,
                   help="videodaki en keskin karelerin medyaninin bu oraninin alti atilir")
    a = p.parse_args()
    cikti = a.cikti or os.path.dirname(os.path.abspath(a.girdi.rstrip("/\\")))
    os.makedirs(cikti, exist_ok=True)

    gruplar = {}
    for yol in sorted(glob.glob(os.path.join(a.girdi, "*"))):
        m = AD.match(os.path.basename(yol))
        uz = os.path.splitext(yol)[1].lower()
        if m and uz in VIDEO + FOTO:
            gruplar.setdefault((m.group(1).lower(), m.group(2).lower()), []).append(yol)
    if not gruplar:
        raise SystemExit("Uygun adli dosya yok (saglam_p1z1.mp4, pervane_hasarli_p5z2.jpg ...)")

    for (sinif, etiket), yollar in sorted(gruplar.items()):
        kareler, kaynaklar = [], []
        for yol in yollar:
            if os.path.splitext(yol)[1].lower() in FOTO:
                k = cv2.imread(yol)
                if k is not None:
                    kareler.append(k); kaynaklar.append(os.path.basename(yol))
            else:
                vk = video_kareleri(yol, a.fps)
                if vk:
                    sk = np.array([keskinlik(k) for k in vk])
                    esik = a.bulaniklik * np.median(sk)
                    vk = [k for k, s in zip(vk, sk) if s >= esik]
                kareler += vk; kaynaklar += [os.path.basename(yol)] * len(vk)
        if not kareler:
            print(f"   {sinif}_{etiket}: kare yok, atlandi")
            continue
        x = np.stack([FG.on_isle(k) for k in kareler])
        ad = f"{sinif}_{etiket}_foto"
        np.save(os.path.join(cikti, ad + ".npy"), x)
        with open(os.path.join(cikti, ad + ".json"), "w", encoding="utf-8") as f:
            json.dump({"sinif": sinif, "etiket": etiket, "kare": len(x), "kaynaklar": sorted(set(kaynaklar))}, f, indent=1)
        cv2.imwrite(os.path.join(cikti, ad + "_ornek.jpg"),
                    cv2.cvtColor(np.concatenate(list(x[np.linspace(0, len(x) - 1, min(6, len(x))).astype(int)]), 1),
                                 cv2.COLOR_RGB2BGR))
        print(f"   {ad}: {len(x)} kare ({len(yollar)} dosya)")


if __name__ == "__main__":
    main()
