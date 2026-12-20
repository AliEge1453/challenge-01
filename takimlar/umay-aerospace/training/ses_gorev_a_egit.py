"""Gorev A: saglam / pervane hasarli ses siniflandiricisi, yalnizca acik veriyle.

    python -I training/ses_gorev_a_egit.py --onbellek E:/pervanegoz_veri/_onbellek/gorev_a \
        --cikti training/gorev_a [--deney ana tii_den kaist_ten] [--epok 12]

Onbellek training/ses_veri_hazirla.py ile kurulur (bolme orada sabitlenir, burada degismez).

Deneyler:
  ana        tum kaynaklarin egitim bolumu -> dogrulamayla en iyi epok -> testte kaynak bazli olcum.
             Bu modelin ONNX'i (opset 11, giris 1x3x64x64 "mel", cikis "logit") kaydedilir.
  tii_den    yalnizca TII ile egit, KAIST drone C (ve varsa BLDC) testinde olc: capraz kaynak.
  kaist_ten  yalnizca KAIST A+B ile egit, TII testinde olc: capraz kaynak.

Olcumler: pencere (0,5 sn) bazli makro F1; TII icin kayit bazli makro F1 (pencere olasiliklari
ortalamasi); KAIST MF (motor arizasi, egitimde yok) kliplerinin "hasarli" denme orani.
Egitimde her (kaynak, sinif) hucresinden her epok ayni sayida pencere cekilir; boylece buyuk kaynak
ya da buyuk sinif baskin olmaz. Model sifirdan egitilir (TII on egitimi test konumlarini gormus olabilir).
"""
import argparse
import csv
import json
import os
import site
import sys
import time

if sys.flags.isolated:
    sys.path.append(site.getusersitepackages())
BURASI = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(BURASI, "..", "src"))
sys.path.insert(0, BURASI)

import numpy as np  # noqa: E402

SINIFLAR = ["saglam", "pervane_hasarli"]


def makro_f1(y, p, k=2):
    f = []
    for i in range(k):
        tp = np.sum((y == i) & (p == i)); fp = np.sum((y != i) & (p == i)); fn = np.sum((y == i) & (p != i))
        f.append(0.0 if tp == 0 else 2 * tp / (2 * tp + fp + fn))
    return float(np.mean(f))


def karisiklik(y, p, k=2):
    return [[int(np.sum((y == i) & (p == j))) for j in range(k)] for i in range(k)]


def meta_oku(yol):
    with open(yol, encoding="utf-8") as f:
        satirlar = list(csv.DictReader(f))
    return {k: np.array([s[k] for s in satirlar]) for k in satirlar[0]}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--onbellek", required=True)
    p.add_argument("--cikti", default=os.path.join(BURASI, "gorev_a"))
    p.add_argument("--deney", nargs="+", default=["ana", "tii_den", "kaist_ten"])
    p.add_argument("--epok", type=int, default=12)
    p.add_argument("--hucre", type=int, default=6000, help="epok basina (kaynak, sinif) hucresinden pencere")
    p.add_argument("--tohum", type=int, default=0)
    p.add_argument("--is-parcacigi", type=int, default=12)
    a = p.parse_args()
    os.makedirs(a.cikti, exist_ok=True)

    import torch
    import torch.nn as nn
    from ses_on_egitim import model_kur
    torch.set_num_threads(a.is_parcacigi)

    t0 = time.time()
    meta = meta_oku(os.path.join(a.onbellek, "meta.csv"))
    mel = np.load(os.path.join(a.onbellek, "mel.npy"), mmap_mode="r")
    X = torch.from_numpy(np.ascontiguousarray(mel)).permute(0, 3, 1, 2).contiguous()  # uint8 N,3,64,64
    etiket = meta["etiket"].astype(int)
    kaynak, bolum = meta["kaynak"], meta["bolum"]
    print(f"{len(etiket)} pencere yuklendi ({time.time() - t0:.0f} sn); kaynaklar {sorted(set(kaynak))}", flush=True)
    y_t = torch.from_numpy(np.clip(etiket, 0, 1))

    def toplu(idx):
        return X[torch.as_tensor(idx)].float() / 255.0

    def artir(b, rng):
        n, _, h, w = b.shape
        kay = int(rng.integers(-w // 4, w // 4 + 1))
        b = torch.roll(b, kay, dims=3)                                   # zamanda kaydirma
        for i in range(n):                                               # SpecAugment
            t1 = int(rng.integers(0, w - 8)); b[i, :, :, t1:t1 + int(rng.integers(0, 9))] = 0
            f1 = int(rng.integers(0, h - 8)); b[i, :, f1:f1 + int(rng.integers(0, 9)), :] = 0
        return b

    def olasilik(model, idx):
        model.eval(); out = []
        with torch.no_grad():
            for i in range(0, len(idx), 1024):
                out.append(torch.softmax(model(toplu(idx[i:i + 1024])), 1)[:, 1])
        return torch.cat(out).numpy() if out else np.zeros(0)

    def degerlendir(model, kosul):
        """kosul: bolum adi. Kaynak bazli olcumler."""
        sonuc = {}
        for k in sorted(set(kaynak)):
            idx = np.where((bolum == kosul) & (kaynak == k))[0]
            if len(idx) == 0:
                continue
            pr = olasilik(model, idx)
            kapsam = etiket[idx] >= 0
            y, tah = etiket[idx][kapsam], (pr[kapsam] >= 0.5).astype(int)
            r = {"pencere": int(kapsam.sum()), "makro_f1": makro_f1(y, tah) if len(y) else None,
                 "dogruluk": float(np.mean(y == tah)) if len(y) else None, "karisiklik": karisiklik(y, tah)}
            alt = meta["alt_sinif"][idx]
            r["alt_sinif_hasarli_orani"] = {s: round(float(np.mean(pr[alt == s] >= 0.5)), 4)
                                            for s in sorted(set(alt))}
            if k == "tii":  # kayit bazli: pencere olasiliklarinin ortalamasi
                dosya = meta["dosya"][idx]
                ky, kp = [], []
                for d in sorted(set(dosya)):
                    m = dosya == d
                    ky.append(int(etiket[idx][m][0])); kp.append(int(pr[m].mean() >= 0.5))
                r["kayit"] = {"sayi": len(ky), "makro_f1": makro_f1(np.array(ky), np.array(kp)),
                              "karisiklik": karisiklik(np.array(ky), np.array(kp))}
            sonuc[k] = r
        return sonuc

    def ozet_f1(s):
        degerler = [v["makro_f1"] for v in s.values() if v["makro_f1"] is not None]
        return float(np.mean(degerler)) if degerler else 0.0

    def egit(ad, egitim_kaynaklari):
        torch.manual_seed(a.tohum); rng = np.random.default_rng(a.tohum)
        hucreler = []
        for k in egitim_kaynaklari:
            for s in (0, 1):
                idx = np.where((bolum == "egitim") & (kaynak == k) & (etiket == s))[0]
                if len(idx):
                    hucreler.append((k, s, idx, min(a.hucre, 4 * len(idx))))
        epok_boy = sum(h[3] for h in hucreler)
        print(f"\n[{ad}] egitim hucreleri: " + ", ".join(f"{k}/{s}: {len(i)} ({n}/epok)" for k, s, i, n in hucreler),
              flush=True)
        model = model_kur(sinif_sayisi=2)
        opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=3e-3, total_steps=a.epok * (epok_boy // 64 + 1))
        kayip_fn = nn.CrossEntropyLoss(label_smoothing=0.05)
        pt = os.path.join(a.cikti, f"{ad}.pt")
        en_iyi, gecmis = -1.0, []
        for e in range(a.epok):
            model.train(); t1 = time.time(); top = 0.0
            sira = np.concatenate([rng.choice(i, size=n, replace=n > len(i)) for _, _, i, n in hucreler])
            rng.shuffle(sira)
            for i in range(0, len(sira), 64):
                idx = sira[i:i + 64]
                kayip = kayip_fn(model(artir(toplu(idx), rng)), y_t[idx])
                opt.zero_grad(); kayip.backward(); opt.step(); sched.step()
                top += kayip.item() * len(idx)
            dg = {k: v for k, v in degerlendir(model, "dogrulama").items() if k in egitim_kaynaklari}
            f1 = ozet_f1(dg)
            gecmis.append({"epok": e + 1, "kayip": top / len(sira), "dogrulama_f1": f1,
                           **{f"dogrulama_f1_{k}": v["makro_f1"] for k, v in dg.items()}})
            print(f"  epok {e + 1:2d}: kayip {top / len(sira):.3f}  dogrulama makro F1 {f1:.3f} "
                  + " ".join(f"{k}={v['makro_f1']:.3f}" for k, v in dg.items()) + f"  ({time.time() - t1:.0f} sn)",
                  flush=True)
            if f1 > en_iyi:
                en_iyi = f1
                torch.save(model.state_dict(), pt)
        model.load_state_dict(torch.load(pt)); model.eval()
        test = degerlendir(model, "test")
        for k, v in test.items():
            ek = f", kayit bazli {v['kayit']['makro_f1']:.3f}" if "kayit" in v else ""
            f1s = "-" if v["makro_f1"] is None else f"{v['makro_f1']:.3f}"
            print(f"  TEST {k}: pencere makro F1 {f1s} ({v['pencere']} pencere){ek}; "
                  f"alt sinif 'hasarli' orani {v['alt_sinif_hasarli_orani']}", flush=True)
        return model, {"egitim_kaynaklari": egitim_kaynaklari, "en_iyi_dogrulama_f1": en_iyi,
                       "gecmis": gecmis, "test": test}

    deneyler = {"ana": [k for k in ("tii", "kaist", "bldc") if k in set(kaynak)],
                "tii_den": ["tii"], "kaist_ten": ["kaist"]}
    sonuc = {"onbellek": a.onbellek, "siniflar": SINIFLAR, "epok": a.epok, "hucre": a.hucre, "deneyler": {}}
    sonuc_yolu = os.path.join(a.cikti, "sonuc.json")
    for ad in a.deney:
        model, s = egit(ad, deneyler[ad])
        sonuc["deneyler"][ad] = s
        if ad == "ana":
            import onnxruntime as ort
            onnx_yolu = os.path.join(a.cikti, "pervanegoz_ses_gorev_a.onnx")
            torch.onnx.export(model, torch.zeros(1, 3, 64, 64), onnx_yolu, input_names=["mel"],
                              output_names=["logit"], opset_version=11, dynamo=False)
            oturum = ort.InferenceSession(onnx_yolu, providers=["CPUExecutionProvider"])
            fark = 0.0
            with torch.no_grad():
                for i in np.where(bolum == "test")[0][:: max(1, int(np.sum(bolum == "test")) // 32)][:32]:
                    g = toplu(np.array([i]))
                    fark = max(fark, float(np.abs(oturum.run(None, {"mel": g.numpy()})[0] - model(g).numpy()).max()))
            sonuc["deneyler"][ad]["onnx_fark"] = fark
            sonuc["parametre_sayisi"] = int(sum(q.numel() for q in model.parameters()))
            with open(os.path.join(a.cikti, "siniflar.txt"), "w", encoding="utf-8") as f:
                f.write("\n".join(SINIFLAR) + "\n")
            print(f"  ONNX: {onnx_yolu} (PyTorch ile en buyuk fark {fark:.2e})", flush=True)
        with open(sonuc_yolu, "w", encoding="utf-8") as f:
            json.dump(sonuc, f, indent=2, ensure_ascii=False)
    print(f"\nBitti: {sonuc_yolu} ({(time.time() - t0) / 60:.1f} dk)")


if __name__ == "__main__":
    main()
