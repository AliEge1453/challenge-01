"""Ses kolu (Kol C) on egitimi: TII UAV Propeller Anomaly Audio Data Set.

    python egitim/ses_on_egitim.py --veri <TII .../Dataset> --onbellek ../veri/onbellek \
        --cikti model/ses_on_egitim

Ne yapar:
  1. Her kaydi 1 sn'lik pencerelere boler, sessiz pencereleri atar, her pencere icin
     ses.log_mel() (64x64x3) ve ses.ses_ozellikleri() (32 sayi) hesaplar. Sonuc onbellege yazilir.
  2. Temel model: 32 oznitelik + HistGradientBoosting. Iki ayri ayrimla olculur:
       - kayit bazli  : ayni kaydin pencereleri asla hem egitimde hem testte olmaz
       - yapilandirma : kirik pervanenin konumu (0001, 0010 ...) testte hic gorulmemis olur
  3. Kucuk CNN (TIDL dostu katmanlar: Conv-BN-ReLU, MaxPool, GlobalAvgPool, Linear) log-mel
     uzerinde 4 sinifa egitilir; en iyi agirliklar .pt ve .onnx olarak kaydedilir.
     Bu agirliklar kendi 4 sinifimiza (saglam/dengesiz/uc_hasarli/gevsek) ince ayarin baslangicidir.

Not: TII verisi ucusta, govde ustu mikrofonla kaydedilmis; bizim tezgah duzenegimizden farkli.
Bu yuzden buradaki dogruluk bizim gorevimizin dogrulugu degildir, yalnizca on egitim olcusudur.
"""
import argparse
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
import ses  # noqa: E402

SINIFLAR = ["normal", "1_broken", "2_broken", "3_4_broken"]
PENCERE_SN = 1.0
MEL_BOYUT = 64


# ------------------------------------------------------------------ veri
def kayitlari_bul(kok):
    """(yol, sinif_no, kayit_id, yapilandirma) listesi."""
    liste = []
    for dp, _, fs in os.walk(kok):
        for f in fs:
            if not f.endswith(".wav"):
                continue
            yol = os.path.join(dp, f)
            parca = os.path.relpath(dp, kok).split(os.sep)
            sinif = parca[0]
            yapi = parca[1] if sinif != "normal" else "0000"
            liste.append((yol, SINIFLAR.index(sinif), "/".join(parca), yapi))
    return sorted(liste, key=lambda t: t[2])


def pencerele(x, sr):
    n = int(PENCERE_SN * sr)
    if len(x) < n:
        return []
    parcalar = [x[i:i + n] for i in range(0, len(x) - n + 1, n)]
    rms = np.array([np.sqrt(np.mean(p.astype(np.float64) ** 2)) for p in parcalar])
    esik = 0.3 * np.median(rms)  # kalkis oncesi / inis sonrasi sessizlik
    return [p for p, r in zip(parcalar, rms) if r > esik]


def onbellek_olustur(kok, yol):
    if os.path.exists(yol):
        d = np.load(yol, allow_pickle=False)
        return {k: d[k] for k in d.files}
    mel, oz, y, kayit, yapi = [], [], [], [], []
    liste = kayitlari_bul(kok)
    t0 = time.time()
    for i, (wav, s, kid, yp) in enumerate(liste):
        sr, x = ses.wav_oku(wav)
        for p in pencerele(x, sr):
            mel.append(ses.log_mel(p, sr, boyut=MEL_BOYUT))
            oz.append(ses.ses_ozellikleri(p, sr))
            y.append(s); kayit.append(kid); yapi.append(yp)
        if (i + 1) % 25 == 0:
            print(f"  {i + 1}/{len(liste)} kayit, {len(y)} pencere, {time.time() - t0:.0f} sn", flush=True)
    d = dict(mel=np.stack(mel), oz=np.stack(oz), y=np.array(y, np.int64),
             kayit=np.array(kayit), yapi=np.array(yapi))
    os.makedirs(os.path.dirname(yol), exist_ok=True)
    np.savez(yol, **d)
    return d


# ------------------------------------------------------------------ olcum
def olcumler(y, p):
    from sklearn.metrics import balanced_accuracy_score, confusion_matrix, f1_score
    ikili_y, ikili_p = (y > 0).astype(int), (p > 0).astype(int)
    return {
        "makro_f1_4sinif": float(f1_score(y, p, average="macro")),
        "dengeli_dogruluk_4sinif": float(balanced_accuracy_score(y, p)),
        "makro_f1_saglam_kirik": float(f1_score(ikili_y, ikili_p, average="macro")),
        "karisiklik_4sinif": confusion_matrix(y, p, labels=range(4)).tolist(),
    }


def gruplar_yapilandirma(d):
    """Kirik siniflarda grup = kirik pervane konumu; normal kayitlar 8 sahte gruba dagitilir."""
    g = []
    for k, yp, s in zip(d["kayit"], d["yapi"], d["y"]):
        g.append(f"n{sum(map(ord, k)) % 8}" if s == 0 else yp)
    return np.array(g)


def temel_model(d, kat=5):
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.model_selection import GroupKFold
    X, y = d["oz"], d["y"]
    sonuc = {}
    for ad, grup in [("kayit_bazli", d["kayit"]), ("yapilandirma_bazli", gruplar_yapilandirma(d))]:
        p = np.zeros_like(y)
        for tr, te in GroupKFold(n_splits=kat).split(X, y, grup):
            m = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.08, random_state=0)
            m.fit(X[tr], y[tr])
            p[te] = m.predict(X[te])
        sonuc[ad] = olcumler(y, p)
        print(f"  temel/{ad}: makro F1 (4 sinif) {sonuc[ad]['makro_f1_4sinif']:.3f}, "
              f"saglam-kirik {sonuc[ad]['makro_f1_saglam_kirik']:.3f}", flush=True)
    return sonuc


# ------------------------------------------------------------------ CNN
def model_kur(sinif_sayisi=4):
    import torch.nn as nn

    def blok(a, b):
        return nn.Sequential(nn.Conv2d(a, b, 3, padding=1, bias=False), nn.BatchNorm2d(b),
                             nn.ReLU(inplace=True), nn.MaxPool2d(2))

    class SesCNN(nn.Module):
        def __init__(self):
            super().__init__()
            self.govde = nn.Sequential(blok(3, 16), blok(16, 32), blok(32, 64), blok(64, 96))
            self.havuz = nn.AdaptiveAvgPool2d(1)
            self.bas = nn.Linear(96, sinif_sayisi)

        def forward(self, x):  # x: (N,3,64,64), 0-1 araliginda
            return self.bas(self.havuz(self.govde(x)).flatten(1))

    return SesCNN()


def cnn_egit(d, cikti, epok=15, tohum=0, ayrim="yapilandirma"):
    import torch
    import torch.nn as nn
    from sklearn.model_selection import GroupShuffleSplit

    torch.manual_seed(tohum); np.random.seed(tohum)
    X = torch.from_numpy(d["mel"]).permute(0, 3, 1, 2).contiguous()  # uint8 (N,3,H,W)
    y = torch.from_numpy(d["y"])
    grup = d["kayit"] if ayrim == "kayit" else gruplar_yapilandirma(d)
    # Her siniftan gruplarin ~%25'i dogrulamaya (en az 1 grup), boylece her sinif dogrulamada var
    rng = np.random.default_rng(tohum)
    secilen = set()
    for s in range(4):
        gs = sorted(set(grup[d["y"] == s]))
        secilen |= set(rng.choice(gs, size=max(1, round(len(gs) * 0.25)), replace=False))
    maske = np.isin(grup, list(secilen))
    tr, va = np.where(~maske)[0], np.where(maske)[0]
    print(f"  CNN: egitim {len(tr)} pencere, dogrulama {len(va)} pencere ({ayrim} bazli ayrim, "
          f"dogrulamada sinif basina {np.bincount(d['y'][va], minlength=4).tolist()})", flush=True)

    model = model_kur()
    opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=3e-3, total_steps=epok * (len(tr) // 64 + 1))
    kayip_fn = nn.CrossEntropyLoss(label_smoothing=0.05)

    def toplu(idx):
        return X[idx].float() / 255.0

    def maskele(b):  # SpecAugment: rastgele zaman ve frekans seritlerini sifirla
        for i in range(b.shape[0]):
            t0 = np.random.randint(0, MEL_BOYUT - 8); b[i, :, :, t0:t0 + np.random.randint(0, 8)] = 0
            f0 = np.random.randint(0, MEL_BOYUT - 8); b[i, :, f0:f0 + np.random.randint(0, 8), :] = 0
        return b

    def tahmin(idx):
        model.eval(); out = []
        with torch.no_grad():
            for i in range(0, len(idx), 512):
                out.append(model(toplu(idx[i:i + 512])).argmax(1))
        return torch.cat(out).numpy()

    en_iyi, gecmis = -1.0, []
    for e in range(epok):
        model.train(); t0 = time.time(); kayip_top = 0.0
        sira = np.random.permutation(tr)
        for i in range(0, len(sira), 64):
            idx = sira[i:i + 64]
            b = maskele(toplu(idx))
            kayip = kayip_fn(model(b), y[idx])
            opt.zero_grad(); kayip.backward(); opt.step(); sched.step()
            kayip_top += kayip.item() * len(idx)
        o = olcumler(d["y"][va], tahmin(va))
        gecmis.append({"epok": e + 1, "kayip": kayip_top / len(tr), **{k: v for k, v in o.items() if k != "karisiklik_4sinif"}})
        print(f"  epok {e + 1:2d}: kayip {kayip_top / len(tr):.3f}  dogr. makro F1 {o['makro_f1_4sinif']:.3f}  "
              f"saglam-kirik {o['makro_f1_saglam_kirik']:.3f}  ({time.time() - t0:.0f} sn)", flush=True)
        if o["makro_f1_4sinif"] > en_iyi:
            en_iyi, en_iyi_olcum = o["makro_f1_4sinif"], o
            torch.save(model.state_dict(), os.path.join(cikti, "ses_cnn_tii.pt"))

    model.load_state_dict(torch.load(os.path.join(cikti, "ses_cnn_tii.pt")))
    model.eval()
    onnx_yolu = os.path.join(cikti, "ses_cnn_tii.onnx")
    ornek = torch.zeros(1, 3, MEL_BOYUT, MEL_BOYUT)
    torch.onnx.export(model, ornek, onnx_yolu, input_names=["mel"], output_names=["logit"],
                      opset_version=11, dynamo=False)
    # ONNX ciktisi PyTorch ile ayni mi? (giris boyutu sabit 1x3x64x64; TIDL sabit boyut ister)
    import onnxruntime as ort
    s = ort.InferenceSession(onnx_yolu, providers=["CPUExecutionProvider"])
    fark = 0.0
    with torch.no_grad():
        for i in va[:32]:
            g = toplu(np.array([i]))
            fark = max(fark, float(np.abs(s.run(None, {"mel": g.numpy()})[0] - model(g).numpy()).max()))
    print(f"  ONNX kaydedildi, PyTorch ile en buyuk fark {fark:.2e}", flush=True)
    return {"ayrim": ayrim, "dogrulama": en_iyi_olcum, "gecmis": gecmis, "onnx_fark": float(fark),
            "parametre_sayisi": int(sum(p.numel() for p in model.parameters()))}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--veri", required=True, help="TII .../Dataset klasoru")
    p.add_argument("--onbellek", default="../veri/onbellek")
    p.add_argument("--cikti", default="model/ses_on_egitim")
    p.add_argument("--epok", type=int, default=15)
    p.add_argument("--cnn-yok", action="store_true")
    a = p.parse_args()
    os.makedirs(a.cikti, exist_ok=True)

    print("1) Onbellek", flush=True)
    d = onbellek_olustur(a.veri, os.path.join(a.onbellek, "tii_ses_1sn.npz"))
    sayi = np.bincount(d["y"], minlength=4)
    print(f"  {len(d['y'])} pencere, {len(set(d['kayit']))} kayit, sinif basina {sayi.tolist()}", flush=True)

    print("2) Temel model (32 oznitelik)", flush=True)
    sonuc = {"veri": {"pencere": int(len(d["y"])), "kayit": len(set(d["kayit"])),
                      "sinif_basina_pencere": sayi.tolist(), "siniflar": SINIFLAR},
             "temel_model": temel_model(d)}

    if not a.cnn_yok:
        print("3) Log-mel CNN", flush=True)
        sonuc["cnn"] = cnn_egit(d, a.cikti, epok=a.epok)

    with open(os.path.join(a.cikti, "sonuc.json"), "w", encoding="utf-8") as f:
        json.dump(sonuc, f, indent=2, ensure_ascii=False)
    print("Bitti:", os.path.join(a.cikti, "sonuc.json"))


if __name__ == "__main__":
    main()
