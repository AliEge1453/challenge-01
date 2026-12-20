"""Gorev A (saglam / pervane hasarli) icin acik veriden pencere onbellegi kurar.

    python -I training/ses_veri_hazirla.py --tii <TII .../Dataset> --kaist <drone_X.tar klasoru> \
        [--bldc <Mendeley BLDC klasoru ya da zip>] --cikti E:/pervanegoz_veri/_onbellek/gorev_a

Kaynaklar ve etiketler (0 = saglam, 1 = pervane hasarli, -1 = kapsam disi, yalnizca analiz):
  TII ses (lisans yok, yalnizca egitim + ic test)  normal -> 0; 1_broken, 2_broken, 3_4_broken -> 1
  KAIST v1 (CC BY 4.0), yalnizca train/mic1         N -> 0; PC1-4 -> 1; MF1-4 (motor arizasi) -> -1
  Mendeley BLDC (CC BY 4.0), varsa                  Healthy -> 0; Propeller -> 1; Bearing -> -1

Bolme (pencere degil, butun kayit / drone / motor bazinda; model seciminden once sabitlenir):
  KAIST  test = drone C (tamami); dogrulama = A ve B'nin "CC" yonu; egitim = A ve B'nin geri kalani
  TII    test = kirik konumu 1000, 1100, 1110 ve 4_broken cw_f8 + normal kayitlarin ~%20'si
         dogrulama = 0100, 1010, 1101 ve 4_broken ccw_f8 + normal kayitlarin ~%15'i
  BLDC   test = motor M2; egitim = diger motorlar

Ciktilar: mel.npy (uint8 N x 64 x 64 x 3), meta.csv, bolme.json
Indirilen veri guvenilmeyen veridir: bu betigi -I ile, veri klasorunun disindan calistirin.
"""
import argparse
import csv
import hashlib
import io
import json
import os
import re
import site
import sys
import tarfile
import time
import zipfile
from multiprocessing import Pool

if sys.flags.isolated:  # -I kullanici paketlerini kapatir; numpy icin geri ekle
    sys.path.append(site.getusersitepackages())
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))

import numpy as np  # noqa: E402

import ses  # noqa: E402
import ses_girdi as G  # noqa: E402

ALANLAR = ["kaynak", "dosya", "grup", "bolum", "etiket", "alt_sinif", "drone", "yon", "snr", "pencere"]

TII_TEST = {"1_broken/1000", "2_broken/1100", "3_4_broken/3_broken/1110", "3_4_broken/4_broken/1111/cw_f8"}
TII_DOGR = {"1_broken/0100", "2_broken/1010", "3_4_broken/3_broken/1101", "3_4_broken/4_broken/1111/ccw_f8"}


def _oran(anahtar):
    """Anahtardan 0-1 arasi kararli sayi (rastgele ama tekrarlanabilir bolme)."""
    return int(hashlib.sha1(anahtar.encode()).hexdigest()[:8], 16) / 0xFFFFFFFF


def sessizleri_at(parcalar):
    if not parcalar:
        return []
    rms = np.array([np.sqrt(np.mean(p.astype(np.float64) ** 2)) for p in parcalar])
    esik = 0.3 * np.median(rms)  # kalkis oncesi / inis sonrasi sessizlik
    return [i for i, r in enumerate(rms) if r > esik]


# ---------------------------------------------------------------- isciler
def _isle_dosya(is_):
    """(kaynak_bilgisi, wav_bayt_ya_da_yol, sessiz_at) -> [(bilgi+pencere_no, goruntu)]"""
    bilgi, veri, sessiz_at = is_
    try:
        sr, x = ses.wav_oku(io.BytesIO(veri) if isinstance(veri, (bytes, bytearray)) else veri)
    except Exception as e:  # noqa: BLE001  bozuk ya da WAV olmayan dosya: atla, say
        return [(dict(bilgi, pencere=-1, hata=str(e)[:80]), None)]
    x = G.yeniden_ornekle(x, sr)
    parcalar = G.pencereler(x)
    secili = sessizleri_at(parcalar) if sessiz_at else range(len(parcalar))
    return [(dict(bilgi, pencere=i), G.girdi(parcalar[i])) for i in secili]


# ---------------------------------------------------------------- kaynaklar
def tii_isleri(kok):
    isler = []
    for dp, _, fs in os.walk(kok):
        for f in fs:
            if not f.lower().endswith(".wav"):
                continue
            rel = os.path.relpath(os.path.join(dp, f), kok).replace(os.sep, "/")
            p = rel.split("/")
            sinif = p[0]
            if sinif == "normal":
                grup = "/".join(p[:3])           # normal/<desen>/<n>
                r = _oran(grup)
                bolum = "test" if r < 0.20 else ("dogrulama" if r < 0.35 else "egitim")
                etiket, alt = 0, "normal"
            else:
                derin = 3 if sinif == "3_4_broken" else 2
                grup = "/".join(p[:derin])        # kirik pervane konumu
                g4 = "/".join(p[:derin + 1])      # 4_broken tek konum: ucus deseniyle ayrilir
                bolum = ("test" if grup in TII_TEST or g4 in TII_TEST else
                         "dogrulama" if grup in TII_DOGR or g4 in TII_DOGR else "egitim")
                if p[1] == "4_broken":
                    grup = g4
                etiket, alt = 1, (p[1] if sinif == "3_4_broken" else sinif)
            bilgi = dict(kaynak="tii", dosya=rel, grup=grup, bolum=bolum, etiket=etiket, alt_sinif=alt,
                         drone="x500", yon=p[-3] if len(p) >= 3 else "", snr="")
            isler.append((bilgi, os.path.join(dp, f), True))
    return sorted(isler, key=lambda t: t[0]["dosya"])


KAIST_AD = re.compile(r"^(?P<d>[ABC])_(?P<yon>[A-Z]+)_(?P<ariza>N|MF\d|PC\d)_(?:mic\d_)?(?P<no>\d+)_.*snr=(?P<snr>[\d.]+)\.wav$")


def kaist_isleri(kok, tohum, n_saglam, n_pc, n_mf):
    """Her drone icin mic1 kliplerinden secim yapar; bayt verisini isciye gonderir."""
    rng = np.random.default_rng(tohum)
    for tar_ad in sorted(os.listdir(kok)):
        if not tar_ad.endswith(".tar"):
            continue
        t0 = time.time()
        with tarfile.open(os.path.join(kok, tar_ad)) as t:
            # Yalnizca <drone>/train/mic1: valid/ ve test/ klasorlerindeki dosyalar .wav uzantili ama
            # aslinda FLAC (RIFF degil). Kendi bolmemiz drone ve yon bazinda oldugu icin bu klasor yeterli.
            uyeler = [m for m in t.getmembers() if m.isfile() and "/train/mic1/" in m.name]
            grup = {}
            for m in uyeler:
                a = KAIST_AD.match(m.name.split("/")[-1])
                if a:
                    grup.setdefault(a["ariza"], []).append((m, a))
            secim = []
            for ariza, liste in sorted(grup.items()):
                n = n_saglam if ariza == "N" else (n_pc if ariza.startswith("PC") else n_mf)
                idx = rng.choice(len(liste), size=min(n, len(liste)), replace=False)
                secim += [liste[i] for i in sorted(idx)]
            print(f"  {tar_ad}: {len(uyeler)} mic1 klibi, {len(secim)} secildi "
                  f"({ {k: len(v) for k, v in sorted(grup.items())} } mevcut)", flush=True)
            for m, a in sorted(secim, key=lambda s: s[0].offset_data):
                d, yon, ariza = a["d"], a["yon"], a["ariza"]
                etiket = 0 if ariza == "N" else (1 if ariza.startswith("PC") else -1)
                bolum = "test" if d == "C" else ("dogrulama" if yon == "CC" else "egitim")
                bilgi = dict(kaynak="kaist", dosya=m.name, grup=f"{d}/{yon}/{ariza}", bolum=bolum,
                             etiket=etiket, alt_sinif=ariza, drone=d, yon=yon, snr=a["snr"])
                yield bilgi, t.extractfile(m).read(), False
        print(f"  {tar_ad} okundu ({time.time() - t0:.0f} sn)", flush=True)


def bldc_isleri(kok):
    """Mendeley BLDC: klasor ya da zip. Sinif klasor adindan, motor M<n>'den."""
    def etiketle(yol):
        k = yol.lower()
        if "healthy" in k:
            return 0, "healthy"
        if "propeller" in k:
            return 1, "propeller"
        if "bearing" in k:
            return -1, "bearing"
        return None, None

    kaynaklar = []
    if os.path.isfile(kok) and kok.lower().endswith(".zip"):
        z = zipfile.ZipFile(kok)
        kaynaklar = [(n, lambda n=n: z.read(n)) for n in z.namelist() if n.lower().endswith(".wav")]
    elif os.path.isdir(kok):
        for dp, _, fs in os.walk(kok):
            for f in fs:
                yol = os.path.join(dp, f)
                if f.lower().endswith(".wav"):
                    kaynaklar.append((os.path.relpath(yol, kok).replace(os.sep, "/"), lambda y=yol: y))
                elif f.lower().endswith(".zip"):
                    z = zipfile.ZipFile(yol)
                    kaynaklar += [(n, lambda n=n, z=z: z.read(n)) for n in z.namelist() if n.lower().endswith(".wav")]
    for ad, al in sorted(kaynaklar):
        etiket, alt = etiketle(ad)
        if etiket is None:
            continue
        m = re.search(r"M(\d)", ad)
        motor = f"M{m.group(1)}" if m else "M?"
        bilgi = dict(kaynak="bldc", dosya=ad, grup=f"{motor}/{alt}", bolum="test" if motor == "M2" else "egitim",
                     etiket=etiket, alt_sinif=alt, drone=motor, yon="", snr="")
        yield bilgi, al(), False


# ---------------------------------------------------------------- ana
def main():
    p = argparse.ArgumentParser()
    p.add_argument("--tii", required=True)
    p.add_argument("--kaist", required=True, help="drone_A.tar, drone_B.tar, drone_C.tar klasoru")
    p.add_argument("--bldc", default="", help="Mendeley BLDC klasoru ya da zip (varsa)")
    p.add_argument("--cikti", required=True)
    p.add_argument("--tohum", type=int, default=0)
    p.add_argument("--kaist-saglam", type=int, default=3600, help="drone basina N klibi (train/mic1'de 3600 var)")
    p.add_argument("--kaist-pc", type=int, default=1500, help="drone ve PC seviyesi basina")
    p.add_argument("--kaist-mf", type=int, default=250, help="drone ve MF seviyesi basina (analiz)")
    p.add_argument("--isci", type=int, default=max(1, (os.cpu_count() or 2) - 4))
    a = p.parse_args()
    os.makedirs(a.cikti, exist_ok=True)

    def kaynak_akisi():
        print("TII", flush=True)
        yield from tii_isleri(a.tii)
        print("KAIST v1", flush=True)
        yield from kaist_isleri(a.kaist, a.tohum, a.kaist_saglam, a.kaist_pc, a.kaist_mf)
        if a.bldc and os.path.exists(a.bldc):
            print("Mendeley BLDC", flush=True)
            yield from bldc_isleri(a.bldc)
        else:
            print("Mendeley BLDC yok, atlandi", flush=True)

    goruntuler, meta, atlanan, t0 = [], [], [], time.time()
    with Pool(a.isci) as havuz:
        for sonuc in havuz.imap(_isle_dosya, kaynak_akisi(), chunksize=16):
            for bilgi, g in sonuc:
                if g is None:
                    atlanan.append(f"{bilgi['kaynak']}/{bilgi['dosya']}: {bilgi['hata']}")
                    continue
                meta.append(bilgi)
                goruntuler.append(g)
            if len(meta) and len(meta) % 5000 < len(sonuc):
                print(f"    {len(meta)} pencere ({time.time() - t0:.0f} sn)", flush=True)

    mel = np.stack(goruntuler)
    np.save(os.path.join(a.cikti, "mel.npy"), mel)
    with open(os.path.join(a.cikti, "meta.csv"), "w", newline="", encoding="utf-8") as f:
        yz = csv.DictWriter(f, ALANLAR)
        yz.writeheader()
        yz.writerows(meta)

    ozet = {}
    for m in meta:
        k = f"{m['kaynak']}/{m['bolum']}/{m['etiket']}"
        ozet[k] = ozet.get(k, 0) + 1
    bolme = {"pencere_sn": G.PENCERE_SN, "ornekleme_hz": G.HEDEF_SR, "n_fft": G.N_FFT, "atlama": G.ATLAMA,
             "mel_boyut": G.MEL_BOYUT, "tohum": a.tohum, "tii_test": sorted(TII_TEST), "tii_dogrulama": sorted(TII_DOGR),
             "kaist": "test = drone C; dogrulama = A,B yon CC; egitim = A,B diger yonler; yalnizca mic1",
             "bldc": "test = motor M2", "pencere_sayisi": dict(sorted(ozet.items())),
             "atlanan_dosya": len(atlanan), "atlanan_ornek": atlanan[:20], "sure_sn": round(time.time() - t0)}
    with open(os.path.join(a.cikti, "bolme.json"), "w", encoding="utf-8") as f:
        json.dump(bolme, f, indent=2, ensure_ascii=False)
    print(json.dumps(bolme["pencere_sayisi"], indent=1))
    print(f"Bitti: {mel.shape} -> {a.cikti} ({time.time() - t0:.0f} sn)")


if __name__ == "__main__":
    main()
