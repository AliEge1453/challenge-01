"""GECICI: goruntu kolu icin yapay pervane klipleri (boru hattini denemek icin).

Bu veriyle alinan basari GERCEK BASARI DEGILDIR; yalnizca kayit -> egitim -> ONNX -> TIDL -> canli
demo zincirinin calistigini gosterir. Cikti src/kamera_kayit.py ile ayni bicimdedir.

    python training/goruntu_sentetik.py --cikti <klasor> --etiketler a1 a2 b1 b2 c1 --sure 10

Model: iki kanatli pervane, poz suresi boyunca donerken birakdigi iz (alt karelerin ortalamasi).
pervane_hasarli: bir kanadin ucu %10-20 kisa. Isik, arka plan, merkez kaymasi, devir, gurultu ve
fps rastgele.
"""
import argparse
import json
import os

import numpy as np

KARE = 128


def kanat_maskesi(yy, xx, aci, yaricap, genislik, kisalik):
    """Iki kanat: aci ve aci+pi yonunde; ikinci kanat (1 - kisalik) * yaricap uzunlukta."""
    maske = np.zeros_like(yy, np.float32)
    for k, uzunluk in ((0, yaricap), (1, yaricap * (1 - kisalik))):
        a = aci + k * np.pi
        u = xx * np.cos(a) + yy * np.sin(a)          # kanat ekseni boyunca
        v = -xx * np.sin(a) + yy * np.cos(a)         # dik eksen
        g = genislik * (1 - 0.5 * np.clip(u / yaricap, 0, 1))  # uca dogru incelir
        maske = np.maximum(maske, ((u > 0) & (u < uzunluk) & (np.abs(v) < g)).astype(np.float32))
    return maske


def klip(sinif, sure, rng):
    fps = rng.choice([15, 20, 30])
    devir = rng.uniform(15, 60)                 # tur/sn (900-3600 rpm)
    poz = rng.uniform(0.004, 0.03)              # pozlama suresi (sn)
    arka = rng.uniform(40, 200)
    renk = arka + rng.choice([-1, 1]) * rng.uniform(40, 90)
    cx, cy = KARE / 2 + rng.normal(0, 4, 2)
    yaricap = rng.uniform(44, 58)
    kisalik = rng.uniform(0.10, 0.20) if sinif == "pervane_hasarli" else 0.0
    yy, xx = np.mgrid[0:KARE, 0:KARE].astype(np.float32)
    yy, xx = yy - cy, xx - cx
    gobek = ((xx ** 2 + yy ** 2) < (yaricap * 0.12) ** 2).astype(np.float32)
    aci0 = rng.uniform(0, 2 * np.pi)
    n = int(sure * fps)
    kareler = np.empty((n, KARE, KARE), np.uint8)
    for i in range(n):
        t = i / fps
        alt = [kanat_maskesi(yy, xx, aci0 + 2 * np.pi * devir * (t + s), yaricap, 6.0, kisalik)
               for s in np.linspace(0, poz, 8)]
        m = np.maximum(np.mean(alt, axis=0), gobek)
        g = arka + (renk - arka) * m + rng.normal(0, 3, m.shape)
        kareler[i] = np.clip(g, 0, 255).astype(np.uint8)
    return kareler, int(fps)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--cikti", required=True)
    p.add_argument("--etiketler", nargs="+", default=["a1", "a2", "b1", "b2", "c1"])
    p.add_argument("--sure", type=float, default=10.0)
    p.add_argument("--tohum", type=int, default=0)
    a = p.parse_args()
    os.makedirs(a.cikti, exist_ok=True)
    rng = np.random.default_rng(a.tohum)
    for et in a.etiketler:
        for sinif in ("saglam", "pervane_hasarli"):
            k, fps = klip(sinif, a.sure, rng)
            ad = os.path.join(a.cikti, f"{sinif}_{et}_sentetik")
            np.save(ad + ".npy", k)
            with open(ad + ".json", "w", encoding="utf-8") as f:
                json.dump({"sinif": sinif, "etiket": et, "kare": len(k), "fps": fps, "sentetik": True}, f)
            print(ad, k.shape, fps)


if __name__ == "__main__":
    main()
