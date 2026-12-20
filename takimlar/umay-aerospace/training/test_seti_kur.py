"""KAIST v1'den (ve varsa Mendeley BLDC'den) jüri test setini ve TIDL kalibrasyon setini kurar.

    python -I training/test_seti_kur.py --kaist <drone_A.tar, drone_B.tar, drone_C.tar klasoru> \
        [--bldc <Mendeley BLDC zip'i>]

Mendeley BLDC (Prieto Estacio, Universidad del Cauca, 10.17632/j4yr5fmhv4.1, CC BY 4.0): motor M2'nin
tum Healthy ve Propeller kayitlari (~10 sn) test setine girer; M2 egitimde kullanilmadi.
Kalibrasyona M1'den 2 saglam + 2 pervane arizali kayit eklenir (M1 egitim bolumundedir).

Kaynak: Yi, Choi, Lee, "Sound-based drone fault classification using multi-task learning",
Zenodo 10.5281/zenodo.7779574 (CC BY 4.0). Yalnizca <drone>/train/mic1 klasoru kullanilir
(valid/ ve test/ klasorlerindeki dosyalar .wav uzantili FLAC'tir).

test-seti/ : yalnizca drone C (egitimde ve dogrulamada hic kullanilmadi). Her yon ve ariza duzeyi
             icin esit pay: --adet saglam (N) + --adet pervane_hasarli (PC1-4) klip.
training/kalibrasyon/ : drone A ve B'nin EGITIM bolumunden (CC disindaki yonler) kucuk bir kume;
             TIDL INT8 nicemlemesinin kalibrasyonu icin. Test setiyle ortak klip yoktur.
Degisiklikler: 24 bit PCM -> 16 bit PCM, dosya adlari kucuk harfe ve [a-z0-9_] karakterlerine cevrildi.
Her dosyanin KAIST'teki ozgun adi kaynaklar.csv'dedir.
"""
import argparse
import csv
import io
import os
import re
import site
import sys
import tarfile
import zipfile

if sys.flags.isolated:
    sys.path.append(site.getusersitepackages())
KOK = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(KOK, "src"))

import numpy as np  # noqa: E402

import ses  # noqa: E402

AD = re.compile(r"^(?P<d>[ABC])_(?P<yon>[A-Z]+)_(?P<ariza>N|MF\d|PC\d)_mic1_(?P<no>\d+)_(?P<bg>[A-Za-z]+)_\d+_snr=(?P<snr>[\d.]+)\.wav$")
SINIFLAR = ["saglam", "pervane_hasarli"]


def listele(tar_yolu):
    with tarfile.open(tar_yolu) as t:
        out = []
        for m in t.getmembers():
            if m.isfile() and "/train/mic1/" in m.name:
                a = AD.match(m.name.split("/")[-1])
                if a and not a["ariza"].startswith("MF"):
                    out.append((m.name, a.groupdict()))
    return out


def paylastir(adaylar, toplam, anahtar, rng):
    """adaylari anahtar(hucre) bazinda esit paylarla secer."""
    hucre = {}
    for c in adaylar:
        hucre.setdefault(anahtar(c), []).append(c)
    adlar = sorted(hucre)
    pay = [toplam // len(adlar) + (1 if i < toplam % len(adlar) else 0) for i in range(len(adlar))]
    secim = []
    for h, n in zip(adlar, pay):
        liste = hucre[h]
        secim += [liste[i] for i in sorted(rng.choice(len(liste), size=min(n, len(liste)), replace=False))]
    return secim


def yaz(tar_yolu, secim, hedef_kok, kayitlar):
    with tarfile.open(tar_yolu) as t:
        for ad, a in secim:
            sinif = SINIFLAR[0] if a["ariza"] == "N" else SINIFLAR[1]
            sr, x = ses.wav_oku(io.BytesIO(t.extractfile(ad).read()))
            yeni = f"kaist_{a['d']}_{a['yon']}_{a['ariza']}_{int(a['no']):04d}.wav".lower()
            os.makedirs(os.path.join(hedef_kok, sinif), exist_ok=True)
            ses.wav_yaz(os.path.join(hedef_kok, sinif, yeni), x, sr)
            kayitlar.append({"dosya": f"{sinif}/{yeni}", "sinif": sinif, "kaynak": "kaist_v1", "kaynak_dosya": ad,
                             "drone_motor": a["d"], "yon": a["yon"], "ariza": a["ariza"], "arka_plan": a["bg"],
                             "snr_db": a["snr"]})


BLDC_AD = re.compile(r"/(?P<sinif>Healthy|Propeller)/(?P<motor>M\d)/(?P<no>\d+)\.wav$")


def bldc_yaz(zip_yolu, motor, adet, hedef_kok, kayitlar):
    """Mendeley BLDC zip'inden bir motorun Healthy/Propeller kayitlarini 16 kHz mono 16 bit yazar."""
    with zipfile.ZipFile(zip_yolu) as z:
        adaylar = {}
        for ad in sorted(z.namelist()):
            m = BLDC_AD.search(ad)
            if m and m["motor"] == motor:
                adaylar.setdefault(m["sinif"], []).append((ad, m))
        for bsinif, liste in sorted(adaylar.items()):
            sinif = SINIFLAR[0] if bsinif == "Healthy" else SINIFLAR[1]
            for ad, m in liste[:adet] if adet else liste:
                sr, x = ses.wav_oku(io.BytesIO(z.read(ad)))
                yeni = f"bldc_{motor}_{bsinif}_{m['no']}.wav".lower()
                os.makedirs(os.path.join(hedef_kok, sinif), exist_ok=True)
                ses.wav_yaz(os.path.join(hedef_kok, sinif, yeni), x, sr)
                kayitlar.append({"dosya": f"{sinif}/{yeni}", "sinif": sinif, "kaynak": "mendeley_bldc",
                                 "kaynak_dosya": ad, "drone_motor": motor, "yon": "", "ariza": bsinif.lower(),
                                 "arka_plan": "", "snr_db": ""})


def csv_yaz(yol, kayitlar):
    with open(yol, "w", newline="", encoding="utf-8") as f:
        yz = csv.DictWriter(f, list(kayitlar[0]))
        yz.writeheader()
        yz.writerows(sorted(kayitlar, key=lambda r: r["dosya"]))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--kaist", required=True)
    p.add_argument("--bldc", default="", help="Mendeley BLDC zip'i (varsa motor M2 teste, M1'den 4 kayit kalibrasyona)")
    p.add_argument("--test-seti", default=os.path.join(KOK, "test-seti"))
    p.add_argument("--kalibrasyon", default=os.path.join(KOK, "training", "kalibrasyon"))
    p.add_argument("--adet", type=int, default=242,
                   help="test setinde sinif basina KAIST klibi (242 + 8 BLDC = sinif basina 250, toplam 500)")
    p.add_argument("--kal-adet", type=int, default=16, help="kalibrasyonda drone ve sinif basina klip")
    p.add_argument("--tohum", type=int, default=0)
    a = p.parse_args()
    rng = np.random.default_rng(a.tohum)

    # ---- test seti: drone C
    tar_c = os.path.join(a.kaist, "drone_C.tar")
    c = listele(tar_c)
    n = paylastir([x for x in c if x[1]["ariza"] == "N"], a.adet, lambda x: x[1]["yon"], rng)
    pc = paylastir([x for x in c if x[1]["ariza"] != "N"], a.adet, lambda x: (x[1]["ariza"], x[1]["yon"]), rng)
    ornek_kok = os.path.join(a.test_seti, "ornekler")
    kayitlar = []
    yaz(tar_c, n + pc, ornek_kok, kayitlar)
    if a.bldc:
        bldc_yaz(a.bldc, "M2", 0, ornek_kok, kayitlar)
    with open(os.path.join(a.test_seti, "siniflar.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(SINIFLAR) + "\n")
    csv_yaz(os.path.join(a.test_seti, "kaynaklar.csv"), kayitlar)
    print(f"test-seti: {len(kayitlar)} dosya (KAIST drone C" + (", BLDC motor M2" if a.bldc else "") + f") -> {ornek_kok}")

    # ---- kalibrasyon: drone A ve B, egitim bolumu (yon CC dogrulamaydi, alinmaz)
    kal = []
    for d in ("A", "B"):
        tar = os.path.join(a.kaist, f"drone_{d}.tar")
        liste = [x for x in listele(tar) if x[1]["yon"] != "CC"]
        secim = (paylastir([x for x in liste if x[1]["ariza"] == "N"], a.kal_adet, lambda x: x[1]["yon"], rng)
                 + paylastir([x for x in liste if x[1]["ariza"] != "N"], a.kal_adet, lambda x: x[1]["ariza"], rng))
        yaz(tar, secim, a.kalibrasyon, kal)
    if a.bldc:
        bldc_yaz(a.bldc, "M1", 2, a.kalibrasyon, kal)
    csv_yaz(os.path.join(a.kalibrasyon, "kaynaklar.csv"), kal)
    print(f"kalibrasyon: {len(kal)} klip (drone A, B egitim bolumu) -> {a.kalibrasyon}")


if __name__ == "__main__":
    main()
