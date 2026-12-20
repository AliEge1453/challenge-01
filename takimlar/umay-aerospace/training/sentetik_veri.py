"""GECICI: dort sinif icin yapay pervane sesi uretir.

Gercek kayitlar (docs/KAYIT_PROTOKOLU.md) gelene kadar boru hattini uctan uca denemek icindir.
Bu veriyle elde edilen basari GERCEK BASARI DEGILDIR.

    python training/sentetik_veri.py --cikti ../veri/sentetik_egitim --adet 60 --sure 20 --tohum 1
    python training/sentetik_veri.py --cikti test-seti/ornekler --adet 10 --sure 8 --tohum 999

Model (2 kanatli pervane, donus frekansi f):
  saglam     : kanat gecis frekansi 2f ve harmonikleri + motor elektrik tonu + gurultu
  dengesiz   : + guclu 1x (f) bileseni
  uc_hasarli : + orta 1x ve 3x bilesenleri + daha fazla genis bantli gurultu
  gevsek     : + 0.5x alt harmonik + donus hizinda tekrarlayan tikirtilar
"""
import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
import ses  # noqa: E402

SINIFLAR = ["saglam", "dengesiz", "uc_hasarli", "gevsek"]
SR = 16000


def uret(sinif, sure, rng):
    t = np.arange(int(SR * sure)) / SR
    f = rng.uniform(70, 150) * (1 + 0.01 * np.sin(2 * np.pi * rng.uniform(0.1, 0.5) * t))  # 4200-9000 rpm
    faz = 2 * np.pi * np.cumsum(f) / SR
    x = sum(a * np.sin(k * faz + rng.uniform(0, 6.3)) for k, a in [(2, 1.0), (4, 0.4), (6, 0.2), (8, 0.1)])
    x += 0.15 * np.sin(14 * faz)
    gurultu = 0.08
    if sinif == "dengesiz":
        x += rng.uniform(0.35, 0.8) * np.sin(faz + 0.3)
    elif sinif == "uc_hasarli":
        x += rng.uniform(0.15, 0.35) * np.sin(faz) + rng.uniform(0.2, 0.4) * np.sin(3 * faz)
        gurultu = 0.2
    elif sinif == "gevsek":
        x += rng.uniform(0.2, 0.4) * np.sin(0.5 * faz)
        tik = np.zeros_like(t)
        donus = np.floor(faz / (2 * np.pi))
        tik[np.flatnonzero(np.diff(donus, prepend=0) > 0)] = 1.0
        tik *= rng.random(len(t)) < 0.6
        x += np.convolve(tik, np.exp(-np.arange(80) / 12.0) * rng.normal(0, 1, 80), mode="same") * 0.8
        gurultu = 0.12
    x += gurultu * rng.normal(size=len(t))
    x *= rng.uniform(0.1, 0.3) / (np.abs(x).max() + 1e-9)
    return x.astype(np.float32)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--cikti", required=True)
    p.add_argument("--adet", type=int, default=60, help="sinif basina dosya")
    p.add_argument("--sure", type=float, default=20.0)
    p.add_argument("--tohum", type=int, default=1)
    a = p.parse_args()
    rng = np.random.default_rng(a.tohum)
    for s in SINIFLAR:
        os.makedirs(os.path.join(a.cikti, s), exist_ok=True)
        for i in range(a.adet):
            ses.wav_yaz(os.path.join(a.cikti, s, f"{s}_sentetik_{i + 1:03d}.wav"), uret(s, a.sure, rng), SR)
    print(f"{len(SINIFLAR) * a.adet} dosya yazildi: {a.cikti}")


if __name__ == "__main__":
    main()
