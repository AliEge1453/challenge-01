"""Kartta ortamin hazir olup olmadigini hizlica denetler.

    sudo su
    source /opt/t3-edgeai-env
    python3 src/ortam_kontrol.py

Yazdiklari: Python ve paket surumleri, onnxruntime saglayicilari (TIDLExecutionProvider olmali),
modelin yuklenip yuklenmedigi ve hangi saglayicida calistigi, 0,5 sn'lik pencere suresi,
canli demo icin arecord, mikrofon aygitlari.
"""
import glob
import importlib
import os
import platform
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


def satir(ad, durum, ayrinti=""):
    print(f"  [{'TAMAM' if durum else ' YOK '}] {ad:28s} {ayrinti}")


def main():
    print(f"Python {platform.python_version()} ({platform.machine()}), {platform.platform()}")
    print(f"EDGEAI ortam degiskeni yuklu mu: {'evet' if os.environ.get('TIDL_TOOLS_PATH') or os.environ.get('EDGEAI_SDK_VERSION') else 'bilinmiyor (source /opt/t3-edgeai-env)'}")
    print(f"root mu: {'evet' if hasattr(os, 'geteuid') and os.geteuid() == 0 else 'hayir (TIDL root ister)'}")

    print("\nDegerlendirme icin gerekenler:")
    for m in ("numpy", "onnxruntime"):
        try:
            mod = importlib.import_module(m)
            satir(m, True, getattr(mod, "__version__", ""))
        except ImportError as h:
            satir(m, False, str(h))
    try:
        import onnxruntime as ort
        s = ort.get_available_providers()
        satir("TIDLExecutionProvider", "TIDLExecutionProvider" in s, ", ".join(s))
    except ImportError:
        pass

    print("\nModel:")
    try:
        import numpy as np
        from cikarim import SesSiniflandirici
        m = SesSiniflandirici()
        tidl = os.path.isdir(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "model", "tidl"))
        satir("model yuklendi", True, f"saglayici: {m.saglayici}; model/tidl/ {'var' if tidl else 'yok'}")
        x = (0.1 * np.sin(2 * np.pi * 240 * np.arange(8000) / 16000)).astype(np.float32)
        for _ in range(3):
            m.pencere_olasilik(x, 16000)
        t0 = time.perf_counter()
        for _ in range(20):
            m.pencere_olasilik(x, 16000)
        satir("0,5 sn pencere suresi", True,
              f"toplam {(time.perf_counter() - t0) / 20 * 1000:.1f} ms, model {np.mean(m.model_ms[-20:]):.2f} ms")
    except Exception as h:  # noqa: BLE001
        satir("model yuklendi", False, repr(h))

    import shutil
    print("\nCanli demo icin (src/canli_demo.py; degerlendirmede gerekmez):")
    satir("arecord (alsa-utils)", bool(shutil.which("arecord")), shutil.which("arecord") or "sudo apt install alsa-utils")

    print("\nVeri toplama icin (degerlendirmede gerekmez):")
    for m in ("cv2", "sounddevice", "scipy"):
        try:
            mod = importlib.import_module(m)
            satir(m, True, getattr(mod, "__version__", ""))
        except Exception as h:  # noqa: BLE001
            satir(m, False, str(h).splitlines()[0])
    kameralar = sorted(glob.glob("/dev/video*"))
    satir("kamera aygitlari", bool(kameralar), " ".join(kameralar[:6]))
    try:
        import sounddevice as sd
        girisler = [f"{i}:{d['name']}" for i, d in enumerate(sd.query_devices()) if d["max_input_channels"] > 0]
        satir("mikrofonlar", bool(girisler), " | ".join(girisler))
    except Exception:  # noqa: BLE001
        satir("mikrofonlar", os.path.exists("/proc/asound/cards"),
              open("/proc/asound/cards").read().strip().replace("\n", " | ") if os.path.exists("/proc/asound/cards") else "")


if __name__ == "__main__":
    main()
