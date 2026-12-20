"""ONNX modelini TIDL hizlandiricisi icin derler (x86 Ubuntu 22.04 bilgisayarda, kartta DEGIL).

On kosul: TI edgeai-tidl-tools, SDK 11.0 surumu, SOC=am67a ile kurulmus olmali ve
TIDL_TOOLS_PATH tanimli olmali (bkz. docs/KART_KOMUTLARI.md, bolum 5).

    python3 training/tidl_derle.py [--kalibrasyon training/kalibrasyon]

Kalibrasyon verisi EGITIM verisinden alinir; test-seti/ asla kullanilmaz. Varsayilan
training/kalibrasyon/: KAIST drone A ve B'nin egitim bolumunden 64 klip (training/test_seti_kur.py).
Cikti model/tidl/ altina yazilir; bu klasor repoya eklenir ve kartta src/cikarim.py
tarafindan otomatik kullanilir.

Bu betik TI'nin edgeai-tidl-tools ornekleriyle (examples/osrt_python/ort) ayni
derleme seceneklerini kullanir. 20.12.2026'da edgeai-tidl-tools 11_00_06_00 ile WSL2 Ubuntu
22.04'te derlendi (training/tidl_pc_kurulum.sh).
"""
import argparse
import os
import shutil
import sys

import numpy as np

KOK = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(KOK, "src"))
import ses  # noqa: E402
import ses_girdi as G  # noqa: E402
from cikarim import pencereler  # noqa: E402


def goruntu_kalibrasyon_girdileri(kok, adet):
    """<kok>/<sinif>/*.npy (T,128,128) EGITIM klipleri -> goruntu modeli girdileri."""
    import goruntu_girdi as GG
    girdiler = []
    for sinif in sorted(os.listdir(kok)):
        klasor = os.path.join(kok, sinif)
        if not os.path.isdir(klasor):
            continue
        for ad in sorted(os.listdir(klasor)):
            if ad.endswith(".npy"):
                for w in GG.pencereler(np.load(os.path.join(klasor, ad)))[:4]:
                    girdiler.append(GG.model_girdisi(w))
    rng = np.random.default_rng(0)
    rng.shuffle(girdiler)
    return girdiler[:adet]


def foto_kalibrasyon_girdileri(kok, adet):
    """<kok>/<sinif>/*.npy (N,128,128,3) EGITIM kareleri -> foto modeli girdileri."""
    import foto_girdi as FG
    girdiler = []
    for sinif in sorted(os.listdir(kok)):
        klasor = os.path.join(kok, sinif)
        if not os.path.isdir(klasor):
            continue
        for ad in sorted(os.listdir(klasor)):
            if ad.endswith(".npy"):
                girdiler += [FG.model_girdisi(k) for k in np.load(os.path.join(klasor, ad))]
    rng = np.random.default_rng(0)
    rng.shuffle(girdiler)
    return girdiler[:adet]


def kalibrasyon_girdileri(kok, adet):
    girdiler = []
    for sinif in sorted(os.listdir(kok)):
        klasor = os.path.join(kok, sinif)
        if not os.path.isdir(klasor):
            continue
        for ad in sorted(os.listdir(klasor)):
            if ad.endswith(".wav"):
                sr, x = ses.wav_oku(os.path.join(klasor, ad))
                for p in pencereler(x, sr)[:2]:
                    girdiler.append(G.model_girdisi(G.girdi(p)))
    rng = np.random.default_rng(0)
    rng.shuffle(girdiler)
    return girdiler[:adet]


def boyutlari_yaz(model_yolu):
    """Ara katman boyutlarini ONNX dosyasina yazar (onnx.shape_inference).

    TIDL ice aktarici boyutu kayitli olmayan katmanlari 'Unknown input dimension' diyerek
    reddeder ve hicbirini hizlandiriciya vermez. Islem grafigi degistirmez; yalnizca value_info
    ekler, bu yuzden kartta ayni dosya kullanilir (derlenen ile calistirilan model ayni olmali).
    """
    import onnx
    from onnx import shape_inference
    m = onnx.load(model_yolu)
    for g in m.graph.input:
        boyut = [d.dim_value if d.HasField("dim_value") else d.dim_param for d in g.type.tensor_type.shape.dim]
        if not all(isinstance(b, int) and b > 0 for b in boyut):
            raise SystemExit(f"{g.name} girisinin boyutu sabit degil: {boyut}; TIDL sabit boyut ister")
    m = shape_inference.infer_shapes(m)
    onnx.checker.check_model(m)
    onnx.save(m, model_yolu)
    print(f"boyut bilgisi yazildi: {len(m.graph.value_info)} ara tensor", flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--goruntu", action="store_true",
                   help="goruntu modelini derle (model/pervanegoz_goruntu.onnx -> model/tidl_goruntu)")
    p.add_argument("--foto", action="store_true",
                   help="foto modelini derle (model/pervanegoz_foto.onnx -> model/tidl_foto)")
    p.add_argument("--model")
    p.add_argument("--kalibrasyon", help="egitim verisi: <kok>/<sinif>/*.wav (goruntu/foto: *.npy)")
    p.add_argument("--cikti")
    p.add_argument("--kare", type=int, default=64, help="kalibrasyon ornegi sayisi")
    p.add_argument("--bit", type=int, default=8, choices=[8, 16])
    a = p.parse_args()
    ad = "foto" if a.foto else "goruntu" if a.goruntu else "ses"
    a.model = a.model or os.path.join(KOK, "model", f"pervanegoz_{ad}.onnx")
    a.kalibrasyon = a.kalibrasyon or os.path.join(KOK, "training", "kalibrasyon" if ad == "ses" else f"kalibrasyon_{ad}")
    a.cikti = a.cikti or os.path.join(KOK, "model", "tidl" if ad == "ses" else f"tidl_{ad}")

    araclar = os.environ.get("TIDL_TOOLS_PATH")
    if not araclar or not os.path.isdir(araclar):
        raise SystemExit("TIDL_TOOLS_PATH tanimli degil; edgeai-tidl-tools kurulumunu yapin (docs/KART_KOMUTLARI.md)")

    import onnxruntime as rt
    if "TIDLCompilationProvider" not in rt.get_available_providers():
        raise SystemExit("Bu onnxruntime TIDLCompilationProvider icermiyor; edgeai-tidl-tools'un kurdugu "
                         "onnxruntime-tidl paketini kullanin")

    boyutlari_yaz(a.model)
    if os.path.isdir(a.cikti):
        shutil.rmtree(a.cikti)
    os.makedirs(a.cikti)
    girdiler = {"foto": foto_kalibrasyon_girdileri, "goruntu": goruntu_kalibrasyon_girdileri,
                "ses": kalibrasyon_girdileri}[ad](a.kalibrasyon, a.kare)
    if not girdiler:
        raise SystemExit(f"{a.kalibrasyon} altinda kalibrasyon verisi yok")
    print(f"{len(girdiler)} kalibrasyon girdisi", flush=True)

    secenekler = {
        "tidl_tools_path": araclar,
        "artifacts_folder": a.cikti,
        "tensor_bits": a.bit,
        "accuracy_level": 1,
        "debug_level": 0,
        "advanced_options:calibration_frames": len(girdiler),
        "advanced_options:calibration_iterations": 10,
    }
    oturum = rt.InferenceSession(a.model, providers=["TIDLCompilationProvider", "CPUExecutionProvider"],
                                 provider_options=[secenekler, {}], sess_options=rt.SessionOptions())
    ad = oturum.get_inputs()[0].name
    for g in girdiler:  # derleme, kalibrasyon girdileri calistirilirken yapilir
        oturum.run(None, {ad: g})
    print("Derleme bitti. Olusan dosyalar:")
    for f in sorted(os.listdir(a.cikti)):
        print("  ", f)


if __name__ == "__main__":
    main()
