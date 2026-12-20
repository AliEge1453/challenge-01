"""Goruntu kolu: kendi duzenegimizin kliplerinden pervane hasari siniflandiricisi egitir.

    python -P training/goruntu_egit.py --veri E:/pervanegoz_veri/kendi_kayit
    python -P training/goruntu_egit.py --veri <klasor> --test-etiket c1 c2 --capraz

Girdi: src/kamera_kayit.py ciktisi, <sinif>_<etiket>_*.npy (T, 128, 128) uint8 (+ .json, fps).
Bolme DUZENEK AYARI (etiket) bazindadir: test etiketlerinin hicbir karesi egitimde yoktur.
Varsayilan test: alfabetik olarak son harf grubu (ornek: a*, b*, c* varsa c*).

Model: ses kolundaki ayni kucuk CNN (training/ses_on_egitim.py model_kur), sifirdan.
Girdi: src/goruntu_girdi.py kanallar() (disk izi ortalamasi, std, son kare; 3 x 64 x 64).
Artirma: zamanda farkli baslangic ve adim (fps farki), kayma ve olcek, isik/gamma, gurultu,
yansitma ve 90 derece dondurme (disk izi donmeye gore simetrik).

Cikti (--cikti, varsayilan training/goruntu/):
    goruntu.pt, sonuc.json, bolme.json
    --onnx yolu (varsayilan model/pervanegoz_goruntu.onnx): giris "goruntu" 1x3x64x64, cikis "logit"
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

import goruntu_girdi as GG  # noqa: E402

SINIFLAR = ["saglam", "pervane_hasarli"]


def klipleri_oku(klasorler):
    klipler = []
    for k in klasorler:
        for yol in sorted(glob.glob(os.path.join(k, "*.npy"))):
            ad = os.path.basename(yol)[:-4]
            m = re.match(r"(saglam|pervane_hasarli)_([^_]+)_", ad + "_")
            if not m:
                continue
            fps = 30.0
            if os.path.exists(yol[:-4] + ".json"):
                with open(yol[:-4] + ".json", encoding="utf-8") as f:
                    fps = float(json.load(f).get("fps", 30.0))
            x = np.load(yol, mmap_mode="r")
            if x.ndim != 3 or x.shape[1:] != (GG.KARE, GG.KARE) or len(x) < GG.PENCERE_KARE:
                print(f"atlandi: {ad} {x.shape}")
                continue
            klipler.append({"ad": ad, "yol": yol, "sinif": SINIFLAR.index(m.group(1)),
                            "etiket": m.group(2), "fps": fps, "kare": np.asarray(x)})
    return klipler


def makro_f1(y, p, k=2):
    f = []
    for i in range(k):
        tp = np.sum((y == i) & (p == i)); fp = np.sum((y != i) & (p == i)); fn = np.sum((y == i) & (p != i))
        f.append(0.0 if tp == 0 else 2 * tp / (2 * tp + fp + fn))
    return float(np.mean(f))


def karisiklik(y, p, k=2):
    return [[int(np.sum((y == i) & (p == j))) for j in range(k)] for i in range(k)]


def artir(pencere, rng):
    import cv2
    k = pencere.astype(np.float32)
    # isik: kazanc, kayma, gamma (kanallar 0-1'e olceklense de gamma ve gurultu etkiler)
    k = np.clip(k * rng.uniform(0.7, 1.3) + rng.uniform(-30, 30), 0, 255)
    k = 255.0 * (k / 255.0) ** rng.uniform(0.7, 1.4)
    # geometri: olcek ve kayma (kamera yeri ve disk kutusu her seferinde biraz farkli)
    s = rng.uniform(0.9, 1.1)
    dx, dy = rng.uniform(-6, 6, 2)
    M = np.float32([[s, 0, (1 - s) * GG.KARE / 2 + dx], [0, s, (1 - s) * GG.KARE / 2 + dy]])
    k = np.stack([cv2.warpAffine(f, M, (GG.KARE, GG.KARE), borderMode=cv2.BORDER_REFLECT) for f in k])
    if rng.random() < 0.5:
        k = k[:, :, ::-1]
    if rng.random() < 0.5:
        k = k[:, ::-1, :]
    k = np.rot90(k, rng.integers(4), axes=(1, 2))
    k = k + rng.normal(0, rng.uniform(0, 4), k.shape)
    return np.clip(k, 0, 255)


def rastgele_pencere(klip, rng):
    x = klip["kare"]
    adim = 2 if (len(x) >= 2 * GG.PENCERE_KARE and rng.random() < 0.3) else 1
    uz = (GG.PENCERE_KARE - 1) * adim + 1
    b = rng.integers(0, len(x) - uz + 1)
    return x[b:b + uz:adim]


def sabit_pencereler(klip):
    return GG.pencereler(klip["kare"])


def egit(egitim, rng, epok, adim_sayisi, torch):
    from ses_on_egitim import model_kur
    model = model_kur(sinif_sayisi=len(SINIFLAR))
    opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-3)
    zam = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=3e-3, total_steps=epok * adim_sayisi)
    kayip_f = torch.nn.CrossEntropyLoss(label_smoothing=0.05)
    sinif_klip = [[c for c in egitim if c["sinif"] == s] for s in range(len(SINIFLAR))]
    for e in range(epok):
        model.train()
        toplam = 0.0
        for _ in range(adim_sayisi):
            xs, ys = [], []
            for s in range(len(SINIFLAR)):
                for _ in range(16):  # her sinifta 16, toplam 32
                    c = sinif_klip[s][rng.integers(len(sinif_klip[s]))]
                    xs.append(GG.kanallar(artir(rastgele_pencere(c, rng), rng)))
                    ys.append(s)
            x = torch.from_numpy(np.stack(xs)); y = torch.tensor(ys)
            opt.zero_grad()
            kayip = kayip_f(model(x), y)
            kayip.backward(); opt.step(); zam.step()
            toplam += kayip.item()
        print(f"  epok {e + 1:2d}/{epok}  kayip {toplam / adim_sayisi:.3f}", flush=True)
    model.eval()
    return model


def degerlendir(model, klipler, torch):
    y, p, olas, satir = [], [], [], {}
    with torch.no_grad():
        for c in klipler:
            ws = sabit_pencereler(c)
            x = torch.from_numpy(np.stack([GG.kanallar(w) for w in ws]))
            pr = torch.softmax(model(x), 1)[:, 1].numpy()
            y += [c["sinif"]] * len(pr); p += list((pr > 0.5).astype(int)); olas += list(pr)
            satir[c["ad"]] = {"sinif": SINIFLAR[c["sinif"]], "etiket": c["etiket"], "pencere": len(pr),
                              "hasarli_orani": round(float((pr > 0.5).mean()), 3),
                              "p_hasarli_ort": round(float(pr.mean()), 3)}
    y, p = np.array(y), np.array(p)
    ky = np.array([SINIFLAR.index(s["sinif"]) for s in satir.values()])
    kp = np.array([int(s["p_hasarli_ort"] > 0.5) for s in satir.values()])
    return {"pencere_makro_F1": round(makro_f1(y, p), 4), "pencere_dogruluk": round(float(np.mean(y == p)), 4),
            "pencere_sayisi": int(len(y)), "karisiklik": karisiklik(y, p),
            "klip_makro_F1": round(makro_f1(ky, kp), 4), "klip_karisiklik": karisiklik(ky, kp),
            "klipler": satir}


def onnx_yaz(model, yol, torch, giris_adi="goruntu"):
    os.makedirs(os.path.dirname(os.path.abspath(yol)), exist_ok=True)
    torch.onnx.export(model, torch.zeros(1, 3, GG.MODEL_BOYUT, GG.MODEL_BOYUT), yol, input_names=[giris_adi],
                      output_names=["logit"], opset_version=11, dynamo=False)
    try:  # TIDL ara boyutlari ister (training/tidl_derle.py da yapar)
        import onnx
        from onnx import shape_inference
        onnx.save(shape_inference.infer_shapes(onnx.load(yol)), yol)
    except ImportError:
        pass
    import onnxruntime as ort
    x = np.random.default_rng(0).random((1, 3, GG.MODEL_BOYUT, GG.MODEL_BOYUT), dtype=np.float32)
    a = ort.InferenceSession(yol, providers=["CPUExecutionProvider"]).run(None, {giris_adi: x})[0]
    with torch.no_grad():
        b = model(torch.from_numpy(x)).numpy()
    return float(np.abs(a - b).max())


def repoya_yaz(egitim, test, ornek_sinif, kare, kal_sinif):
    """Test kliplerinden test-seti/goruntu/, egitim kliplerinden training/kalibrasyon_goruntu/ uretir."""
    import csv
    import shutil
    for alt in (os.path.join(KOK, "test-seti", "goruntu"), os.path.join(BURASI, "kalibrasyon_goruntu")):
        if os.path.isdir(alt):
            shutil.rmtree(alt)
    satirlar = []
    for s, sinif in enumerate(SINIFLAR):
        # test: test etiketlerinin kliplerinden ortusmeyen `kare` uzunlukta parcalar, esit aralikla
        parcalar = []
        for c in [c for c in test if c["sinif"] == s]:
            for b in range(0, len(c["kare"]) - kare + 1, kare):
                parcalar.append((c, b))
        sec = np.linspace(0, len(parcalar) - 1, min(ornek_sinif, len(parcalar))).round().astype(int)
        klasor = os.path.join(KOK, "test-seti", "goruntu", sinif)
        os.makedirs(klasor, exist_ok=True)
        for n, i in enumerate(sorted(set(sec))):
            c, b = parcalar[i]
            ad = f"kendi_{c['etiket']}_{sinif}_{n:03d}.npz"
            np.savez_compressed(os.path.join(klasor, ad), kareler=c["kare"][b:b + kare])
            satirlar.append([f"goruntu/{sinif}/{ad}", sinif, c["ad"], c["etiket"], b, kare, c["fps"]])
        # kalibrasyon: her egitim klibinden bir parca (TIDL nicemleme; test-seti/ kullanilmaz)
        klasor = os.path.join(BURASI, "kalibrasyon_goruntu", sinif)
        os.makedirs(klasor, exist_ok=True)
        for c in [c for c in egitim if c["sinif"] == s][:kal_sinif]:
            orta = max(0, len(c["kare"]) // 2 - GG.PENCERE_KARE)
            np.save(os.path.join(klasor, c["ad"] + ".npy"), c["kare"][orta:orta + 2 * GG.PENCERE_KARE])
    with open(os.path.join(KOK, "test-seti", "goruntu", "kaynaklar.csv"), "w", newline="", encoding="utf-8") as f:
        yz = csv.writer(f, lineterminator="\n")
        yz.writerow(["dosya", "sinif", "kaynak_klip", "duzenek_etiketi", "ilk_kare", "kare_sayisi", "fps"])
        yz.writerows(satirlar)
    print(f"test-seti/goruntu: {len(satirlar)} ornek; training/kalibrasyon_goruntu yazildi")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--veri", nargs="+", required=True)
    p.add_argument("--test-etiket", nargs="*", help="test icin ayrilan duzenek ayarlari")
    p.add_argument("--epok", type=int, default=20)
    p.add_argument("--adim", type=int, default=40, help="epok basina adim (32'lik yigin)")
    p.add_argument("--capraz", action="store_true", help="harf gruplari icin birini-disarida-birak")
    p.add_argument("--cikti", default=os.path.join(BURASI, "goruntu"))
    p.add_argument("--onnx", default=os.path.join(KOK, "model", "pervanegoz_goruntu.onnx"))
    p.add_argument("--tohum", type=int, default=0)
    p.add_argument("--repoya-yaz", action="store_true",
                   help="test kliplerini test-seti/goruntu/'ya, kalibrasyonu training/kalibrasyon_goruntu/'ya yaz")
    p.add_argument("--test-ornek", type=int, default=30, help="--repoya-yaz: sinif basina test ornegi")
    p.add_argument("--test-kare", type=int, default=24, help="--repoya-yaz: test orneginin kare sayisi")
    a = p.parse_args()

    import torch
    torch.manual_seed(a.tohum)
    torch.set_num_threads(max(1, os.cpu_count() or 1))
    rng = np.random.default_rng(a.tohum)
    klipler = klipleri_oku(a.veri)
    if not klipler:
        raise SystemExit("klip bulunamadi")
    etiketler = sorted({c["etiket"] for c in klipler})
    harf = lambda e: re.sub(r"\d+$", "", e) or e  # noqa: E731
    if a.test_etiket is None:
        son = sorted({harf(e) for e in etiketler})[-1]
        a.test_etiket = [e for e in etiketler if harf(e) == son]
        if len(a.test_etiket) == len(etiketler):
            a.test_etiket = etiketler[-1:]
    test = [c for c in klipler if c["etiket"] in a.test_etiket]
    egitim = [c for c in klipler if c["etiket"] not in a.test_etiket]
    for ad, grup in (("egitim", egitim), ("test", test)):
        if {c["sinif"] for c in grup} != {0, 1}:
            raise SystemExit(f"{ad} kumesinde iki sinif da olmali: {[c['ad'] for c in grup]}")
    print(f"{len(klipler)} klip, etiketler {etiketler}; test {a.test_etiket}")
    print(f"egitim {len(egitim)} klip ({sum(len(c['kare']) for c in egitim)} kare), "
          f"test {len(test)} klip ({sum(len(c['kare']) for c in test)} kare)")

    sonuc = {"siniflar": SINIFLAR, "test_etiketleri": a.test_etiket,
             "egitim_klipleri": [c["ad"] for c in egitim], "test_klipleri": [c["ad"] for c in test],
             "sentetik": any("sentetik" in c["ad"] for c in klipler)}
    if a.capraz:
        gruplar = sorted({harf(e) for e in etiketler})
        sonuc["capraz"] = {}
        for g in gruplar:
            dis = [c for c in klipler if harf(c["etiket"]) == g]
            ic = [c for c in klipler if harf(c["etiket"]) != g]
            if {c["sinif"] for c in dis} != {0, 1} or {c["sinif"] for c in ic} != {0, 1}:
                continue
            print(f"capraz: {g} disarida")
            m = egit(ic, rng, a.epok, a.adim, torch)
            r = degerlendir(m, dis, torch)
            sonuc["capraz"][g] = {k: r[k] for k in ("pencere_makro_F1", "klip_makro_F1", "karisiklik")}
            print(f"  {g}: pencere F1 {r['pencere_makro_F1']}, klip F1 {r['klip_makro_F1']}")

    t0 = time.time()
    model = egit(egitim, rng, a.epok, a.adim, torch)
    sonuc["egitim_sn"] = round(time.time() - t0, 1)
    sonuc["egitim_kumesi"] = {k: v for k, v in degerlendir(model, egitim, torch).items() if k != "klipler"}
    sonuc["test"] = degerlendir(model, test, torch)
    print(f"TEST: pencere makro F1 {sonuc['test']['pencere_makro_F1']} "
          f"(karisiklik {sonuc['test']['karisiklik']}), klip makro F1 {sonuc['test']['klip_makro_F1']}")

    os.makedirs(a.cikti, exist_ok=True)
    torch.save(model.state_dict(), os.path.join(a.cikti, "goruntu.pt"))
    sonuc["onnx"] = os.path.relpath(a.onnx, KOK) if a.onnx.startswith(KOK) else a.onnx
    sonuc["onnx_pytorch_fark"] = onnx_yaz(model, a.onnx, torch)
    with open(os.path.join(a.cikti, "sonuc.json"), "w", encoding="utf-8") as f:
        json.dump(sonuc, f, indent=1, ensure_ascii=False)
    print(f"ONNX: {a.onnx} (PyTorch farki {sonuc['onnx_pytorch_fark']:.2e})")
    if a.repoya_yaz:
        repoya_yaz(egitim, test, a.test_ornek, a.test_kare, kal_sinif=8)


if __name__ == "__main__":
    main()
