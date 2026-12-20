"""test-seti/ uzerinde modeli calistirir ve sonuc.json yazar (degerlendir.sh cagirir).

    python3 src/degerlendir.py --test-seti test-seti --cikti sonuclar_deneme

test-seti/ bicimi (siniflandirma bicimine uyarlanmis, bkz. test-seti/README.md):
    siniflar.txt               her satirda bir sinif, modelin sirasiyla
    ornekler/<sinif>/<ad>.wav  16 bit PCM, mono, 16 kHz

Metrik: makro F1 (iki sinifa esit agirlik; sagdurumda cok yanlis alarm veren ya da hasari
iskalayan model, yuksek dogrulukla gizlenemez).
Ek: dogruluk, sinif basina F1, karisiklik matrisi. FPS ve gecikme 0,5 sn'lik ses penceresi basinadir
(log-mel oznitelik + model); yalnizca model suresi ek_metrikler.model_gecikme_ort_ms'dedir.
"""
import argparse
import csv
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from cikarim import SesSiniflandirici, siniflari_oku  # noqa: E402


def makro_f1(dogru, tahmin, k):
    m = np.zeros((k, k), int)
    for a, b in zip(dogru, tahmin):
        m[a, b] += 1
    f1 = []
    for i in range(k):
        tp, fp, fn = m[i, i], m[:, i].sum() - m[i, i], m[i, :].sum() - m[i, i]
        f1.append(0.0 if tp == 0 else 2 * tp / (2 * tp + fp + fn))
    return float(np.mean(f1)), f1, m


def foto_degerlendir(test_seti, siniflar, satirlar):
    """Foto kolu (varsa): test-seti/foto/<sinif>/*.png|jpg, duran pervane. ek_metrikler 'foto_' onekli."""
    kok = os.path.join(test_seti, "foto")
    if not os.path.isdir(kok):
        return {}
    from foto_cikarim import FotoSiniflandirici, model_var
    if not model_var():
        print("UYARI: test-seti/foto var ama model/pervanegoz_foto.onnx yok; atlandi", file=sys.stderr)
        return {}
    model = FotoSiniflandirici()
    print(f"Foto modeli saglayicisi: {model.saglayici}")
    dogru, tahmin = [], []
    for i, sinif in enumerate(siniflar):
        klasor = os.path.join(kok, sinif)
        if not os.path.isdir(klasor):
            continue
        for ad in sorted(os.listdir(klasor)):
            if not ad.lower().endswith((".png", ".jpg", ".jpeg")):
                continue
            t, olas = model.dosya_tahmin(os.path.join(klasor, ad))
            dogru.append(i); tahmin.append(siniflar.index(t))
            satirlar.append([f"foto/{sinif}/{ad}", sinif, t] + [f"{v:.4f}" for v in olas])
    if not dogru:
        return {}
    f1, sinif_f1, m = makro_f1(dogru, tahmin, len(siniflar))
    sureler = np.array(model.toplam_ms)
    print(f"Foto: makro F1 {f1:.4f}, karisiklik {m.tolist()}")
    return {
        "foto_makro_F1": round(f1, 4),
        "foto_dogruluk": round(float(np.mean(np.array(dogru) == np.array(tahmin))), 4),
        **{f"foto_F1_{s}": round(v, 4) for s, v in zip(siniflar, sinif_f1)},
        "foto_ornek": len(dogru),
        "foto_fps": round(float(1000.0 / sureler.mean()), 1),
        "foto_model_gecikme_ort_ms": round(float(np.mean(model.model_ms)), 3),
        "foto_tidl_hizlandirici": 1 if model.saglayici == "TIDLExecutionProvider" else 0,
    }


def goruntu_degerlendir(test_seti, siniflar, satirlar):
    """Goruntu kolu (varsa): test-seti/goruntu/<sinif>/*.npz, anahtar 'kareler' (T,128,128) uint8.

    Ana metrik ses kolunundur; goruntu sonuclari ek_metrikler'e 'goruntu_' onekiyle yazilir.
    Goruntu modeli ya da klasoru yoksa hicbir sey yapilmaz.
    """
    kok = os.path.join(test_seti, "goruntu")
    if not os.path.isdir(kok):
        return {}
    from goruntu_cikarim import GoruntuSiniflandirici, model_var
    if not model_var():
        print("UYARI: test-seti/goruntu var ama model/pervanegoz_goruntu.onnx yok; atlandi", file=sys.stderr)
        return {}
    model = GoruntuSiniflandirici()
    print(f"Goruntu modeli saglayicisi: {model.saglayici}")
    dogru, tahmin = [], []
    t0 = time.perf_counter()
    for i, sinif in enumerate(siniflar):
        klasor = os.path.join(kok, sinif)
        if not os.path.isdir(klasor):
            continue
        for ad in sorted(os.listdir(klasor)):
            if not ad.endswith(".npz"):
                continue
            with np.load(os.path.join(klasor, ad)) as z:
                olas = model.klip_olasilik(z["kareler"])
            t = int(olas.argmax())
            dogru.append(i); tahmin.append(t)
            satirlar.append([f"goruntu/{sinif}/{ad}", sinif, siniflar[t]] + [f"{v:.4f}" for v in olas])
    if not dogru:
        return {}
    f1, sinif_f1, m = makro_f1(dogru, tahmin, len(siniflar))
    sureler = np.array(model.toplam_ms)
    print(f"Goruntu: makro F1 {f1:.4f}, karisiklik {m.tolist()}")
    return {
        "goruntu_makro_F1": round(f1, 4),
        "goruntu_dogruluk": round(float(np.mean(np.array(dogru) == np.array(tahmin))), 4),
        **{f"goruntu_F1_{s}": round(v, 4) for s, v in zip(siniflar, sinif_f1)},
        "goruntu_ornek": len(dogru),
        "goruntu_fps": round(float(1000.0 / sureler.mean()), 1),
        "goruntu_gecikme_ort_ms": round(float(sureler.mean()), 3),
        "goruntu_model_gecikme_ort_ms": round(float(np.mean(model.model_ms)), 3),
        "goruntu_tidl_hizlandirici": 1 if model.saglayici == "TIDLExecutionProvider" else 0,
        "goruntu_sure_sn": round(time.perf_counter() - t0, 2),
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--test-seti", required=True)
    p.add_argument("--cikti", required=True)
    a = p.parse_args()
    os.makedirs(a.cikti, exist_ok=True)

    test_siniflari = siniflari_oku(os.path.join(a.test_seti, "siniflar.txt"))
    model = SesSiniflandirici()
    if model.siniflar != test_siniflari:
        raise SystemExit(f"Sinif sirasi uyusmuyor: model {model.siniflar}, test seti {test_siniflari}")
    print(f"Model saglayicisi: {model.saglayici}")

    dogru, tahmin, satirlar = [], [], []
    t0 = time.perf_counter()
    for i, sinif in enumerate(test_siniflari):
        klasor = os.path.join(a.test_seti, "ornekler", sinif)
        for ad in sorted(os.listdir(klasor)):
            if not ad.endswith(".wav"):
                continue
            t, olas = model.dosya_tahmin(os.path.join(klasor, ad))
            dogru.append(i); tahmin.append(test_siniflari.index(t))
            satirlar.append([f"{sinif}/{ad}", sinif, t] + [f"{v:.4f}" for v in olas])
    toplam_sn = time.perf_counter() - t0
    if not dogru:
        raise SystemExit("Test setinde ornek bulunamadi")

    f1, sinif_f1, karisiklik = makro_f1(dogru, tahmin, len(test_siniflari))
    # Kaynak bazli makro F1: dosya adinin ilk parcasi (kaist_..., bldc_...) kaynagi gosterir.
    kaynak_f1 = {}
    adlar = [s[0].split("/")[-1].split("_")[0] for s in satirlar]
    for k in sorted(set(adlar)):
        idx = [i for i, ad in enumerate(adlar) if ad == k]
        d, t = [dogru[i] for i in idx], [tahmin[i] for i in idx]
        siniflar_var = sorted(set(d))
        if len(siniflar_var) > 1:
            _, fs, _ = makro_f1(d, t, len(test_siniflari))
            kaynak_f1[f"makro_F1_{k}"] = round(float(np.mean([fs[c] for c in siniflar_var])), 4)
        kaynak_f1[f"ornek_{k}"] = len(idx)
    sureler = np.array(model.toplam_ms)
    model_ms = np.array(model.model_ms)
    sonuc = {
        "metrik_adi": "makro_F1",
        "metrik_degeri": round(f1, 4),
        "fps": round(float(1000.0 / sureler.mean()), 1),
        "gecikme_ort_ms": round(float(sureler.mean()), 3),
        "gecikme_p95_ms": round(float(np.percentile(sureler, 95)), 3),
        "ornek_sayisi": len(dogru),
        "ek_metrikler": {
            "dogruluk": round(float(np.mean(np.array(dogru) == np.array(tahmin))), 4),
            **{f"F1_{s}": round(v, 4) for s, v in zip(test_siniflari, sinif_f1)},
            **kaynak_f1,
            "model_gecikme_ort_ms": round(float(model_ms.mean()), 3),
            "tidl_hizlandirici": 1 if model.saglayici == "TIDLExecutionProvider" else 0,
            "pencere_sayisi": int(len(sureler)),
            "uctan_uca_sure_sn": round(toplam_sn, 2),
        },
    }
    goruntu = goruntu_degerlendir(a.test_seti, test_siniflari, satirlar)
    if goruntu:
        sonuc["ek_metrikler"].update(goruntu)
    foto = foto_degerlendir(a.test_seti, test_siniflari, satirlar)
    if foto:
        sonuc["ek_metrikler"].update(foto)
    with open(os.path.join(a.cikti, "sonuc.json"), "w", encoding="utf-8") as f:
        json.dump(sonuc, f, indent=2, ensure_ascii=False)
    with open(os.path.join(a.cikti, "tahminler.csv"), "w", newline="", encoding="utf-8") as f:
        yz = csv.writer(f)
        yz.writerow(["dosya", "gercek", "tahmin"] + [f"p_{s}" for s in test_siniflari])
        yz.writerows(satirlar)
    with open(os.path.join(a.cikti, "bilgi.json"), "w", encoding="utf-8") as f:
        json.dump({"saglayici": model.saglayici, "siniflar": test_siniflari,
                   "karisiklik_matrisi": karisiklik.tolist()}, f, indent=2, ensure_ascii=False)

    print(json.dumps(sonuc, indent=2, ensure_ascii=False))
    print("Karisiklik matrisi (satir: gercek, sutun: tahmin):")
    for s, r in zip(test_siniflari, karisiklik):
        print(f"  {s:12s} {r.tolist()}")


if __name__ == "__main__":
    main()
