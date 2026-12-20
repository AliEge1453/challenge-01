"""Ses kolu: TII on egitimli CNN'i kendi dort sinifimiza ince ayar yapar ve model/ altina yazar.

    python training/ince_ayar_ses.py --veri <kok> [--epok 20]

<kok>/<sinif>/*.wav bicimini okur (sinif klasorleri: saglam, dengesiz, uc_hasarli, gevsek).
Dosya adinda `_pNN_` varsa (kayit.py adlandirmasi) dogrulama ayrimi PERVANE bazinda yapilir;
yoksa dosya bazinda. Ayni kaydin pencereleri asla hem egitimde hem dogrulamada olmaz.

Ciktilar:
  model/pervanegoz_ses.onnx   opset 11, sabit giris 1x3x64x64
  model/siniflar.txt
  training/ince_ayar_sonuc.json
"""
import argparse
import json
import os
import re
import sys
import time

import numpy as np

KOK = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(KOK, "src"))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ses  # noqa: E402
from cikarim import MEL_BOYUT, pencereler  # noqa: E402
from ses_on_egitim import model_kur  # noqa: E402

SINIFLAR = ["saglam", "dengesiz", "uc_hasarli", "gevsek"]


def veri_yukle(kok):
    X, y, grup = [], [], []
    for i, s in enumerate(SINIFLAR):
        klasor = os.path.join(kok, s)
        for ad in sorted(os.listdir(klasor)):
            if not ad.endswith(".wav"):
                continue
            m = re.search(r"_p(\d+)_", ad)
            g = f"p{m.group(1)}" if m else f"{s}/{ad}"
            sr, x = ses.wav_oku(os.path.join(klasor, ad))
            for parca in pencereler(x, sr):
                X.append(ses.log_mel(parca, sr, boyut=MEL_BOYUT)); y.append(i); grup.append(g)
    return np.stack(X), np.array(y), np.array(grup)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--veri", required=True)
    p.add_argument("--on-egitim", default=os.path.join(KOK, "training", "on_egitim", "ses_cnn_tii.pt"))
    p.add_argument("--epok", type=int, default=20)
    p.add_argument("--tohum", type=int, default=0)
    a = p.parse_args()

    import torch
    import torch.nn as nn
    torch.manual_seed(a.tohum); rng = np.random.default_rng(a.tohum)

    print("Veri okunuyor...", flush=True)
    Xn, y_np, grup = veri_yukle(a.veri)
    X = torch.from_numpy(Xn).permute(0, 3, 1, 2).contiguous()
    y = torch.from_numpy(y_np)
    secilen = set()
    for s in range(len(SINIFLAR)):
        gs = sorted(set(grup[y_np == s]))
        secilen |= set(rng.choice(gs, size=max(1, round(len(gs) * 0.25)), replace=False))
    va_m = np.isin(grup, list(secilen))
    tr, va = np.where(~va_m)[0], np.where(va_m)[0]
    print(f"  {len(y_np)} pencere, {len(set(grup))} grup; egitim {len(tr)}, dogrulama {len(va)}", flush=True)

    model = model_kur(sinif_sayisi=4)
    if os.path.exists(a.on_egitim):
        durum = {k: v for k, v in torch.load(a.on_egitim).items() if not k.startswith("bas.")}
        model.load_state_dict(durum, strict=False)
        print(f"  On egitimli govde yuklendi: {os.path.basename(a.on_egitim)}", flush=True)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    kayip_fn = nn.CrossEntropyLoss(label_smoothing=0.05)

    def toplu(idx):
        return X[idx].float() / 255.0

    def tahmin(idx):
        model.eval()
        with torch.no_grad():
            return torch.cat([model(toplu(idx[i:i + 512])).argmax(1) for i in range(0, len(idx), 512)]).numpy()

    def makro_f1(g, t):
        f = []
        for i in range(len(SINIFLAR)):
            tp = np.sum((g == i) & (t == i)); fp = np.sum((g != i) & (t == i)); fn = np.sum((g == i) & (t != i))
            f.append(0.0 if tp == 0 else 2 * tp / (2 * tp + fp + fn))
        return float(np.mean(f))

    os.makedirs(os.path.join(KOK, "model"), exist_ok=True)
    pt_yolu = os.path.join(KOK, "training", "pervanegoz_ses.pt")
    en_iyi, gecmis = -1.0, []
    for e in range(a.epok):
        model.train(); t0 = time.time()
        sira = rng.permutation(tr)
        for i in range(0, len(sira), 64):
            idx = sira[i:i + 64]
            kayip = kayip_fn(model(toplu(idx)), y[idx])
            opt.zero_grad(); kayip.backward(); opt.step()
        f1 = makro_f1(y_np[va], tahmin(va))
        gecmis.append({"epok": e + 1, "dogrulama_makro_f1": f1})
        print(f"  epok {e + 1:2d}: dogrulama makro F1 {f1:.3f} ({time.time() - t0:.0f} sn)", flush=True)
        if f1 > en_iyi:
            en_iyi = f1
            torch.save(model.state_dict(), pt_yolu)

    model.load_state_dict(torch.load(pt_yolu)); model.eval()
    onnx_yolu = os.path.join(KOK, "model", "pervanegoz_ses.onnx")
    torch.onnx.export(model, torch.zeros(1, 3, MEL_BOYUT, MEL_BOYUT), onnx_yolu, input_names=["mel"],
                      output_names=["logit"], opset_version=11, dynamo=False)
    with open(os.path.join(KOK, "model", "siniflar.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(SINIFLAR) + "\n")
    with open(os.path.join(KOK, "training", "ince_ayar_sonuc.json"), "w", encoding="utf-8") as f:
        json.dump({"veri": os.path.basename(os.path.normpath(a.veri)), "en_iyi_dogrulama_makro_f1": en_iyi,
                   "gecmis": gecmis}, f, indent=2, ensure_ascii=False)
    print(f"Kaydedildi: {onnx_yolu} (en iyi dogrulama makro F1 {en_iyi:.3f})")


if __name__ == "__main__":
    main()
