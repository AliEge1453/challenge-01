"""Foto kolu: duran pervane goruntulerinden saglam / pervane_hasarli siniflandiricisi egitir.

    python -P training/foto_egit.py --veri E:/pervanegoz_veri/foto
    python -P training/foto_egit.py --veri <klasor> --test-pervane p3 p6 --repoya-yaz

Girdi: training/foto_donustur.py ciktisi, <sinif>_<etiket>_foto.npy (N, 128, 128, 3) RGB uint8.
etiket = p<pervane><z<zemin>> (ornek p1z2). Bolme PERVANE bazindadir: test pervanelerinin hicbir
karesi egitimde yoktur (model tek tek pervaneleri ezberlese bile testte yakalanir). Varsayilan test:
her sinifin en buyuk numarali pervanesi. Bir sinifta tek pervane varsa zemin bazinda bolunur (uyari).

Model: ses ve goruntu kollarindaki ayni kucuk CNN (sifirdan). Artirma: 0-360 derece dondurme, olcek,
kayma, yansitma, renk/parlaklik, bulaniklik, gurultu.
Cikti: training/foto/ (foto.pt, sonuc.json), --onnx (model/pervanegoz_foto.onnx; giris "foto").
--repoya-yaz: test karelerinden test-seti/foto/<sinif>/*.png, egitimden training/kalibrasyon_foto/.
"""
import argparse
import glob
import json
import os
import re
import site
import sys
import time

if sys.flags.isolated:
    sys.path.append(site.getusersitepackages())
BURASI = os.path.dirname(os.path.abspath(__file__))
KOK = os.path.dirname(BURASI)
sys.path.insert(0, os.path.join(KOK, "src"))
sys.path.insert(0, BURASI)

import numpy as np  # noqa: E402

import foto_girdi as FG  # noqa: E402
from goruntu_egit import karisiklik, makro_f1, onnx_yaz  # noqa: E402

SINIFLAR = ["saglam", "pervane_hasarli"]


def oku(klasorler):
    gruplar = []
    for k in klasorler:
        for yol in sorted(glob.glob(os.path.join(k, "*_foto.npy"))):
            m = re.match(r"(saglam|pervane_hasarli)_((p\d+)(z\d+)?[a-z0-9]*)_foto", os.path.basename(yol))
            if not m:
                print(f"atlandi (ad): {os.path.basename(yol)}")
                continue
            x = np.load(yol)
            gruplar.append({"ad": os.path.basename(yol)[:-4], "sinif": SINIFLAR.index(m.group(1)),
                            "etiket": m.group(2), "pervane": f"{m.group(1)}_{m.group(3)}",
                            "zemin": m.group(4) or "z0", "x": x})
    return gruplar


def artir(img, rng):
    import cv2
    k = img.astype(np.float32)
    s = rng.uniform(0.8, 1.2)
    M = cv2.getRotationMatrix2D((FG.KARE / 2 + rng.uniform(-8, 8), FG.KARE / 2 + rng.uniform(-8, 8)),
                                rng.uniform(0, 360), s)
    k = cv2.warpAffine(k, M, (FG.KARE, FG.KARE), borderMode=cv2.BORDER_REFLECT)
    if rng.random() < 0.5:
        k = k[:, ::-1]
    k = k * rng.uniform(0.85, 1.15, 3) * rng.uniform(0.7, 1.3) + rng.uniform(-25, 25)
    if rng.random() < 0.3:
        k = cv2.GaussianBlur(k, (0, 0), rng.uniform(0.5, 1.5))
    k = k + rng.normal(0, rng.uniform(0, 5), k.shape)
    return np.clip(k, 0, 255)


def egit(egitim, rng, epok, adim_sayisi, torch):
    from ses_on_egitim import model_kur
    model = model_kur(sinif_sayisi=2)
    opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-3)
    zam = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=3e-3, total_steps=epok * adim_sayisi)
    kayip_f = torch.nn.CrossEntropyLoss(label_smoothing=0.05)
    sinif_g = [[g for g in egitim if g["sinif"] == s] for s in range(2)]
    for e in range(epok):
        model.train()
        toplam = 0.0
        for _ in range(adim_sayisi):
            xs, ys = [], []
            for s in range(2):
                for _ in range(16):
                    g = sinif_g[s][rng.integers(len(sinif_g[s]))]  # once grup (pervane/zemin), sonra kare
                    xs.append(FG.kanallar(artir(g["x"][rng.integers(len(g["x"]))], rng)))
                    ys.append(s)
            opt.zero_grad()
            kayip = kayip_f(model(torch.from_numpy(np.stack(xs))), torch.tensor(ys))
            kayip.backward(); opt.step(); zam.step()
            toplam += kayip.item()
        print(f"  epok {e + 1:2d}/{epok}  kayip {toplam / adim_sayisi:.3f}", flush=True)
    model.eval()
    return model


def degerlendir(model, gruplar, torch):
    y, p, satir = [], [], {}
    with torch.no_grad():
        for g in gruplar:
            pr = torch.softmax(model(torch.from_numpy(np.stack([FG.kanallar(i) for i in g["x"]]))), 1)[:, 1].numpy()
            y += [g["sinif"]] * len(pr); p += list((pr > 0.5).astype(int))
            satir[g["ad"]] = {"sinif": SINIFLAR[g["sinif"]], "kare": len(pr),
                              "hasarli_orani": round(float((pr > 0.5).mean()), 3)}
    y, p = np.array(y), np.array(p)
    return {"kare_makro_F1": round(makro_f1(y, p), 4), "kare_dogruluk": round(float(np.mean(y == p)), 4),
            "kare_sayisi": int(len(y)), "karisiklik": karisiklik(y, p), "gruplar": satir}


def repoya_yaz(egitim, test, ornek_sinif, kal_sinif):
    import csv
    import shutil

    import cv2
    for alt in (os.path.join(KOK, "test-seti", "foto"), os.path.join(BURASI, "kalibrasyon_foto")):
        if os.path.isdir(alt):
            shutil.rmtree(alt)
    satirlar = []
    for s, sinif in enumerate(SINIFLAR):
        kareler = [(g, i) for g in test if g["sinif"] == s for i in range(len(g["x"]))]
        sec = sorted(set(np.linspace(0, len(kareler) - 1, min(ornek_sinif, len(kareler))).round().astype(int)))
        klasor = os.path.join(KOK, "test-seti", "foto", sinif)
        os.makedirs(klasor, exist_ok=True)
        for n, j in enumerate(sec):
            g, i = kareler[j]
            ad = f"kendi_{g['etiket']}_{sinif}_{n:03d}.png"
            cv2.imwrite(os.path.join(klasor, ad), cv2.cvtColor(g["x"][i], cv2.COLOR_RGB2BGR))
            satirlar.append([f"foto/{sinif}/{ad}", sinif, g["ad"], g["etiket"], i])
        klasor = os.path.join(BURASI, "kalibrasyon_foto", sinif)
        os.makedirs(klasor, exist_ok=True)
        for g in [g for g in egitim if g["sinif"] == s][:kal_sinif]:
            np.save(os.path.join(klasor, g["ad"] + ".npy"), g["x"][np.linspace(0, len(g["x"]) - 1, 4).astype(int)])
    with open(os.path.join(KOK, "test-seti", "foto", "kaynaklar.csv"), "w", newline="", encoding="utf-8") as f:
        yz = csv.writer(f, lineterminator="\n")
        yz.writerow(["dosya", "sinif", "kaynak", "etiket", "kare_no"])
        yz.writerows(satirlar)
    print(f"test-seti/foto: {len(satirlar)} ornek; training/kalibrasyon_foto yazildi")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--veri", nargs="+", required=True)
    p.add_argument("--test-pervane", nargs="*", help="ornek p3 p6 (sinif farketmez)")
    p.add_argument("--epok", type=int, default=20)
    p.add_argument("--adim", type=int, default=40)
    p.add_argument("--cikti", default=os.path.join(BURASI, "foto"))
    p.add_argument("--onnx", default=os.path.join(KOK, "model", "pervanegoz_foto.onnx"))
    p.add_argument("--tohum", type=int, default=0)
    p.add_argument("--repoya-yaz", action="store_true")
    p.add_argument("--test-ornek", type=int, default=40, help="--repoya-yaz: sinif basina test goruntusu")
    a = p.parse_args()

    import torch
    torch.manual_seed(a.tohum)
    rng = np.random.default_rng(a.tohum)
    gruplar = oku(a.veri)
    if not gruplar:
        raise SystemExit("veri yok")
    pervaneler = {s: sorted({g["pervane"] for g in gruplar if g["sinif"] == s},
                            key=lambda v: int(re.search(r"p(\d+)", v).group(1))) for s in range(2)}
    print("pervaneler:", {SINIFLAR[s]: v for s, v in pervaneler.items()})
    if a.test_pervane:
        test_set = {g["pervane"] for g in gruplar if g["pervane"].split("_")[-1] in a.test_pervane}
        bolme = "pervane"
    elif all(len(v) >= 2 for v in pervaneler.values()):
        test_set = {v[-1] for v in pervaneler.values()}
        bolme = "pervane"
    else:
        print("UYARI: bir sinifta tek pervane var; zemin bazinda bolunuyor (pervaneyi ezberleme riski)")
        son_zemin = sorted({g["zemin"] for g in gruplar})[-1]
        test_set = {g["pervane"] + g["zemin"] for g in gruplar if g["zemin"] == son_zemin}
        bolme = "zemin"
    anahtar = (lambda g: g["pervane"]) if bolme == "pervane" else (lambda g: g["pervane"] + g["zemin"])
    test = [g for g in gruplar if anahtar(g) in test_set]
    egitim = [g for g in gruplar if anahtar(g) not in test_set]
    for ad, k in (("egitim", egitim), ("test", test)):
        if {g["sinif"] for g in k} != {0, 1}:
            raise SystemExit(f"{ad} kumesinde iki sinif da olmali")
    print(f"bolme: {bolme}; test {sorted(test_set)}; egitim {sum(len(g['x']) for g in egitim)} kare, "
          f"test {sum(len(g['x']) for g in test)} kare")

    t0 = time.time()
    model = egit(egitim, rng, a.epok, a.adim, torch)
    sonuc = {"siniflar": SINIFLAR, "bolme": bolme, "test": sorted(test_set),
             "egitim_gruplari": [g["ad"] for g in egitim], "egitim_sn": round(time.time() - t0, 1),
             "sentetik": any("sentetik" in g["ad"] for g in gruplar)}
    sonuc["egitim_kumesi"] = {k: v for k, v in degerlendir(model, egitim, torch).items() if k != "gruplar"}
    sonuc["test_sonucu"] = degerlendir(model, test, torch)
    print(f"TEST: kare makro F1 {sonuc['test_sonucu']['kare_makro_F1']} "
          f"(karisiklik {sonuc['test_sonucu']['karisiklik']})")
    os.makedirs(a.cikti, exist_ok=True)
    torch.save(model.state_dict(), os.path.join(a.cikti, "foto.pt"))
    sonuc["onnx_pytorch_fark"] = onnx_yaz(model, a.onnx, torch, giris_adi="foto")
    with open(os.path.join(a.cikti, "sonuc.json"), "w", encoding="utf-8") as f:
        json.dump(sonuc, f, indent=1, ensure_ascii=False)
    print(f"ONNX: {a.onnx} (PyTorch farki {sonuc['onnx_pytorch_fark']:.2e})")
    if a.repoya_yaz:
        repoya_yaz(egitim, test, a.test_ornek, kal_sinif=8)


if __name__ == "__main__":
    main()
