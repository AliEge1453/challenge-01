"""Telefonla cekilen videoyu projenin veri bicimine cevirir.

    python3 kaynak/telefon_al.py VID_001.mp4 --sinif dengesiz --pervane 05 --devir orta --isik a

Cikti (veri/ham/ altina, kayit.py ile ayni adlandirma):
    <ad>.mkv  gri tonlu FFV1 video
    <ad>.wav  mono 44,1 kHz ses (varsa)
    <ad>.csv  kare zaman damgalari

Notlar:
- Telefonun yavas cekim (slow-motion) modu titresim icin cok iyidir (120/240 fps),
  ama cogu telefon yavas cekimde sesi kaydetmez ya da bozar. Ses icin ayni durumu
  bir de normal modda cekin.
- Yavas cekim dosyalari bazen 30 fps diye etiketlenir. Gercek cekim hizini
  --gercek-fps ile verin (or. 240).
- Telefon videoyu H.264/H.265 ile sikistirir; cok kucuk titresimler kaybolabilir.
  En yuksek kalite / en yuksek bit hizi ayarini secin.
"""
import argparse
import csv
import json
import os
import subprocess
from datetime import datetime


def ffprobe(yol):
    cikti = subprocess.run(
        ["ffprobe", "-v", "error", "-show_streams", "-of", "json", yol],
        capture_output=True, text=True, check=True).stdout
    return json.loads(cikti)["streams"]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("video")
    p.add_argument("--sinif", required=True, choices=["saglam", "dengesiz", "uc_hasarli", "gevsek"])
    p.add_argument("--pervane", required=True)
    p.add_argument("--devir", required=True, choices=["dusuk", "orta", "yuksek"])
    p.add_argument("--isik", default="a")
    p.add_argument("--gercek-fps", type=float, default=None,
                   help="Yavas cekimde gercek kayit hizi (or. 240)")
    p.add_argument("--genislik", type=int, default=640, help="Cikti genisligi (yukseklik orantili)")
    p.add_argument("--cikti", default="veri/ham")
    a = p.parse_args()

    akislar = ffprobe(a.video)
    vid = next(s for s in akislar if s["codec_type"] == "video")
    ses_var = any(s["codec_type"] == "audio" for s in akislar)
    pay, payda = vid["r_frame_rate"].split("/")
    dosya_fps = float(pay) / float(payda)
    fps = a.gercek_fps or dosya_fps
    kare_sayisi = int(vid.get("nb_frames", 0))

    os.makedirs(a.cikti, exist_ok=True)
    zaman = datetime.now().strftime("%Y%m%d-%H%M%S")
    ad = f"{a.sinif}_p{a.pervane}_{a.devir}_{a.isik}_tel_{zaman}"
    taban = os.path.join(a.cikti, ad)

    subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", a.video, "-an",
                    "-vf", f"scale={a.genislik}:-2,format=gray",
                    "-c:v", "ffv1", taban + ".mkv"], check=True)
    if ses_var:
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", a.video, "-vn",
                        "-ac", "1", "-ar", "44100", "-c:a", "pcm_s16le", taban + ".wav"], check=True)

    with open(taban + ".csv", "w", newline="") as f:
        yz = csv.writer(f)
        yz.writerow(["kare", "zaman_sn"])
        for i in range(kare_sayisi):
            yz.writerow([i, f"{i / fps:.6f}"])

    print(f"{ad}: {kare_sayisi} kare, dosya fps {dosya_fps:.1f}, kullanilan fps {fps:.1f}, "
          f"ses {'var' if ses_var else 'YOK'}")


if __name__ == "__main__":
    main()
