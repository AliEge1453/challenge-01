"""Telefonla cekilen pervane videolarini goruntu kolunun bicimine cevirir (src/kamera_kayit.py ile ayni).

    python -P training/telefon_donustur.py --girdi E:/pervanegoz_veri/kendi_kayit/telefon

Dosya adlari: <sinif>_<etiket>[_herhangi].mp4   (sinif: saglam | pervane_hasarli; etiket: a1, b2 ...)
Ornek: saglam_a1.mp4, pervane_hasarli_a1.mp4, saglam_b2_ikinci.mov

Her video icin:
  - pervane diski kutusu OTOMATIK bulunur: zamansal degisimin (std) en buyuk bolgesi. Ayni etiketteki
    TUM videolar (saglam + hasarli) AYNI kutuyu kullanir; yoksa kutunun boyutu sinifi ele verirdi
    (kesik pervanenin diski daha kucuk). Kutu, saglam videodan ve hepsinin birlesiminden hesaplanir.
  - kareler --fps'e (varsayilan 15, canli demodaki kamera_aktar.py ile ayni) seyreltilir, basindan ve
    sonundan --kirp saniye atilir (motoru acip kapama).
  - ses 16 kHz mono .wav olarak ayrilir (imageio-ffmpeg; yoksa atlanir).
  - <cikti>/<sinif>_<etiket>_telefon.npy/.json/.wav ve kontrol icin <ad>_kutu.jpg yazilir.
Kutu yanlissa: --kutu x,y,w,h (orijinal video pikseli) ile elle verin.
"""
import argparse
import glob
import json
import os
import re
import subprocess
import sys

import cv2
import numpy as np

KOK = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(KOK, "src"))
import goruntu_girdi as GG  # noqa: E402

AD = re.compile(r"^(saglam|pervane_hasarli)_([a-z0-9]+)", re.I)


def video_oku(yol, hedef_fps, kirp):
    cap = cv2.VideoCapture(yol)
    if not cap.isOpened():
        raise SystemExit(f"Video acilamadi: {yol}")
    kaynak_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    kareler, i, sonraki = [], 0, 0.0
    while True:
        ok, k = cap.read()
        if not ok:
            break
        t = i / kaynak_fps
        i += 1
        if t + 1e-9 >= sonraki:
            sonraki += 1.0 / hedef_fps
            kareler.append(cv2.cvtColor(k, cv2.COLOR_BGR2GRAY))
    cap.release()
    n = int(kirp * hedef_fps)
    if len(kareler) > 2 * n + GG.PENCERE_KARE:
        kareler = kareler[n:len(kareler) - n]
    return kareler, kaynak_fps


def std_haritasi(kareler, en=320):
    """Kucultulmus karelerde zamansal std (en fazla 90 kare)."""
    h, w = kareler[0].shape
    o = en / w
    sec = np.linspace(0, len(kareler) - 1, min(90, len(kareler))).astype(int)
    k = np.stack([cv2.resize(kareler[i], (en, int(h * o)), interpolation=cv2.INTER_AREA) for i in sec]).astype(np.float32)
    return k.std(0), o


def kutu_bul(harita, olcek, w, h, pay=0.12):
    """En buyuk degisim bolgesinin kare kutusu (orijinal piksel)."""
    g = cv2.GaussianBlur(harita, (0, 0), 3)
    g8 = np.clip(g / (g.max() + 1e-6) * 255, 0, 255).astype(np.uint8)
    _, m = cv2.threshold(g8, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
    n, et, ist, _ = cv2.connectedComponentsWithStats(m)
    if n <= 1:
        return None
    i = 1 + int(np.argmax(ist[1:, cv2.CC_STAT_AREA]))
    x, y, bw, bh = ist[i, :4] / olcek
    k = max(bw, bh) * (1 + 2 * pay)
    cx, cy = x + bw / 2, y + bh / 2
    return [int(cx - k / 2), int(cy - k / 2), int(k), int(k)]


def ses_ayir(video, wav):
    try:
        import imageio_ffmpeg
        exe = imageio_ffmpeg.get_ffmpeg_exe()
    except ImportError:
        return False
    r = subprocess.run([exe, "-v", "error", "-y", "-i", video, "-vn", "-ac", "1", "-ar", "16000",
                        "-sample_fmt", "s16", wav], capture_output=True)
    return r.returncode == 0 and os.path.exists(wav)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--girdi", required=True, help="telefon videolarinin klasoru")
    p.add_argument("--cikti", default=None, help="varsayilan: --girdi'nin ust klasoru")
    p.add_argument("--fps", type=float, default=15.0)
    p.add_argument("--kirp", type=float, default=1.0, help="bastan ve sondan atilacak saniye")
    p.add_argument("--kutu", help="x,y,w,h: tum videolar icin elle kutu")
    a = p.parse_args()
    cikti = a.cikti or os.path.dirname(os.path.abspath(a.girdi.rstrip("/\\")))
    os.makedirs(cikti, exist_ok=True)

    videolar = {}
    for yol in sorted(glob.glob(os.path.join(a.girdi, "*"))):
        m = AD.match(os.path.basename(yol))
        if m and os.path.splitext(yol)[1].lower() in (".mp4", ".mov", ".m4v", ".avi", ".mkv", ".3gp"):
            videolar.setdefault(m.group(2).lower(), []).append((m.group(1).lower(), yol))
    if not videolar:
        raise SystemExit("Uygun adli video yok (saglam_a1.mp4, pervane_hasarli_a1.mp4 ...)")

    for etiket, liste in sorted(videolar.items()):
        print(f"== {etiket}: {[os.path.basename(y) for _, y in liste]}")
        okunan = [(s, y, *video_oku(y, a.fps, a.kirp)) for s, y in liste]
        h, w = okunan[0][2][0].shape
        if a.kutu:
            kutu = [int(v) for v in a.kutu.split(",")]
        else:
            # saglam videolar (tam yaricap) agirlikli, hepsinin std haritalarinin toplami
            toplam, olcek = None, None
            for s, _, kareler, _ in okunan:
                harita, olcek = std_haritasi(kareler)
                if harita.shape != (toplam.shape if toplam is not None else harita.shape):
                    raise SystemExit(f"{etiket}: videolarin cozunurlugu farkli; --kutu verin")
                harita = harita * (2.0 if s == "saglam" else 1.0)
                toplam = harita if toplam is None else toplam + harita
            kutu = kutu_bul(toplam, olcek, w, h)
            if kutu is None:
                raise SystemExit(f"{etiket}: donen pervane bulunamadi (hareket yok?); --kutu verin")
        for s, yol, kareler, kfps in okunan:
            if (h, w) != kareler[0].shape:
                raise SystemExit(f"{yol}: cozunurluk farkli")
            disk = np.stack([GG.on_isle(k, kutu) for k in kareler])
            ad = f"{s}_{etiket}_telefon"
            taban = os.path.join(cikti, ad)
            np.save(taban + ".npy", disk)
            ses = ses_ayir(yol, taban + ".wav")
            hareket = float(disk.astype(np.float32).std(0).mean())
            with open(taban + ".json", "w", encoding="utf-8") as f:
                json.dump({"sinif": s, "etiket": etiket, "kare": len(disk), "fps": a.fps, "kaynak_fps": round(kfps, 2),
                           "kutu": kutu, "cozunurluk": [w, h], "kaynak": os.path.basename(yol), "ses": ses,
                           "hareket": round(hareket, 2)}, f, indent=1)
            onizleme = cv2.cvtColor(kareler[len(kareler) // 2], cv2.COLOR_GRAY2BGR)
            x0, y0, k = GG.kutu_kare(kutu, w, h)
            cv2.rectangle(onizleme, (x0, y0), (x0 + k, y0 + k), (0, 255, 0), max(2, w // 300))
            cv2.imwrite(taban + "_kutu.jpg", cv2.resize(onizleme, (640, int(640 * h / w))))
            uyari = "  UYARI: hareket cok az, pervane donuyor mu?" if hareket < 2 else ""
            print(f"   {ad}: {len(disk)} kare ({kfps:.0f}->{a.fps:.0f} fps), kutu {kutu}, ses {'var' if ses else 'yok'},"
                  f" hareket {hareket:.1f}{uyari}")


if __name__ == "__main__":
    main()
