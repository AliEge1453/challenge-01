"""Canli demo: USB mikrofondan pervane sesini dinler ve kart uzerinde siniflandirir.

    python3 src/canli_demo.py                          # varsayilan mikrofon (arecord)
    python3 src/canli_demo.py --cihaz plughw:1,0       # mikrofon secimi: arecord -l
    python3 src/canli_demo.py --ayarsiz                # saglam referans ayari olmadan
    python3 src/canli_demo.py --wav a.wav b.wav        # mikrofon yerine dosyalar (bilgisayarda deneme)
    python3 src/canli_demo.py --stdin --ekran tam      # uzaktan erisim: ses bilgisayardan SSH ile gelir
                                                       # (bilgisayarda: python src/mikrofon_aktar.py ...)
    python3 src/canli_demo.py --goruntu --kamera 0     # GORUNTU kolu: kamera, pervane diski (roi.json)
    python3 src/canli_demo.py --goruntu --stdin --fps 15   # uzaktan: kareler src/kamera_aktar.py'den
    python3 src/canli_demo.py --goruntu --npy a.npy b.npy  # kayitli klipler (src/kamera_kayit.py)
    python3 src/canli_demo.py --foto --kamera 0        # FOTO kolu: duran pervane kadrajin ortasinda
    python3 src/canli_demo.py --foto --stdin           # uzaktan: kareler kamera_aktar.py --foto'dan

Akis:
  1. SAGLAM REFERANS AYARI (varsayilan 6 sn): saglam pervane donerken modelin "hasar payi"
     z = logit(pervane_hasarli) - logit(saglam) olculur: ortalama mu, yayilim sd. Ses seviyesi de kaydedilir.
  2. CANLI: her 0,25 sn'de son 0,5 sn'lik pencere modele verilir; son --yumusat saniyenin z ortalamasi
     alinir. sapma = (z_ort - mu) / sd. sapma --esik'i (varsayilan 3) gecerse PERVANE HASARLI.
     Ses seviyesi referansin %25'inin altina duserse SES YOK (motor durdu, pervane degisiyor).
  --ayarsiz: modelin kendi karari (p_hasarli > 0,5), referans kullanilmaz.

Neden ayar: model yalnizca acik veriyle (TII, KAIST) egitildi. Farkli bir motor, pervane ve mikrofonda
saglam sesin model ciktisi kayabiliyor (gorulmemis bir dronede saglam kliplerin %43'u "hasarli" cikti).
Ayar terazinin darasini almak gibidir: yalnizca baslangic noktasini olcer, model agirliklari degismez,
hicbir ses kaydedilmez ya da egitimde kullanilmaz.

Mikrofon okuma: arecord (alsa-utils; sudo apt install alsa-utils). Yoksa sounddevice denenir.
"""
import argparse
import collections
import csv
import json
import os
import shutil
import subprocess
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import goruntu_girdi as GG  # noqa: E402
import ses  # noqa: E402
import ses_girdi as G  # noqa: E402
from cikarim import SesSiniflandirici  # noqa: E402

SR = G.HEDEF_SR
PENCERE = int(G.PENCERE_SN * SR)     # 8000 ornek
ADIM_SN = 0.25
ADIM = int(ADIM_SN * SR)             # 4000 ornek
SD_TABAN = 0.5                       # referans yayilimi bundan kucuk sayilmaz (asiri hassasiyeti onler)


# ------------------------------------------------------------------ ses kaynaklari
class ArecordKaynak:
    def __init__(self, cihaz):
        komut = ["arecord", "-q", "-D", cihaz, "-f", "S16_LE", "-r", str(SR), "-c", "1", "-t", "raw"]
        self.p = subprocess.Popen(komut, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        self.ad = f"arecord {cihaz}"

    def oku(self, n):
        b = self.p.stdout.read(2 * n)
        if len(b) < 2 * n:
            hata = self.p.stderr.read().decode(errors="ignore").strip()
            raise SystemExit(f"Mikrofon okunamadi ({self.ad}): {hata or 'akis bitti'}\n"
                             "Aygitlari gorun: arecord -l ; sonra --cihaz plughw:<kart>,<aygit>")
        return np.frombuffer(b, "<i2").astype(np.float32) / 32768.0

    def kapat(self):
        self.p.terminate()


class SoundDeviceKaynak:
    def __init__(self, cihaz):
        import sounddevice as sd
        if cihaz in ("", "default"):
            cihaz = None
        elif str(cihaz).isdigit():  # python src/mikrofon_aktar.py --liste'deki numara
            cihaz = int(cihaz)
        self.s = sd.InputStream(samplerate=SR, channels=1, dtype="float32", device=cihaz)
        self.s.start()
        self.ad = f"sounddevice {cihaz}"

    def oku(self, n):
        x, _ = self.s.read(n)
        return x[:, 0].copy()

    def kapat(self):
        self.s.stop(); self.s.close()


class StdinKaynak:
    """Standart girdiden ham ses: 16 kHz, mono, S16_LE (arecord -t raw ile ayni bicim).

    Uzaktan erisim kartinda mikrofon yoktur; ses bilgisayarin mikrofonundan alinip SSH ile karta
    aktarilir (src/mikrofon_aktar.py). Cikarim yine kartta yapilir.
    """

    def __init__(self):
        self.f = sys.stdin.buffer
        self.ad = "stdin (uzak mikrofon)"

    def oku(self, n):
        b = self.f.read(2 * n)
        if len(b) < 2 * n:
            raise StopIteration
        return np.frombuffer(b, "<i2").astype(np.float32) / 32768.0

    def kapat(self):
        pass


class WavKaynak:
    """Dosyalari sirayla calar; aralara kisa sessizlik koyar (motor durdu / pervane degisti)."""

    def __init__(self, yollar, ara_sn, gercek_zaman):
        parcalar = []
        for i, y in enumerate(yollar):
            sr, x = ses.wav_oku(y)
            if i and ara_sn > 0:
                parcalar.append(np.zeros(int(ara_sn * SR), np.float32))
            parcalar.append(G.yeniden_ornekle(x, sr))
        self.x = np.concatenate(parcalar)
        self.i, self.gercek_zaman, self.t0 = 0, gercek_zaman, time.time()
        self.ad = f"{len(yollar)} dosya ({len(self.x) / SR:.1f} sn)"

    def oku(self, n):
        if self.i + n > len(self.x):
            raise StopIteration
        if self.gercek_zaman:
            bekle = self.t0 + (self.i + n) / SR - time.time()
            if bekle > 0:
                time.sleep(bekle)
        p = self.x[self.i:self.i + n]
        self.i += n
        return p

    def kapat(self):
        pass


class StdinKareKaynak:
    """Standart girdiden ham kareler (src/kamera_aktar.py gonderir).

    goruntu: KARE x KARE gri (1 bayt/piksel); foto: KARE x KARE x 3 RGB.
    """

    def __init__(self, sekil=(GG.KARE, GG.KARE)):
        self.f = sys.stdin.buffer
        self.sekil = tuple(sekil)
        self.boyut = int(np.prod(self.sekil))
        self.ad = "stdin (uzak kamera)"

    def oku(self, n):
        b = self.f.read(self.boyut * n)
        if len(b) < self.boyut * n:
            raise StopIteration
        return np.frombuffer(b, np.uint8).reshape((n,) + self.sekil)

    def kapat(self):
        pass


class KameraKaynak:
    """Karta (ya da bilgisayara) bagli kamera. isle: kare -> model bicimi (goruntu ya da foto)."""

    def __init__(self, no, roi_yolu, isle=None):
        import cv2
        self.cv2 = cv2
        self.cap = cv2.VideoCapture(no)
        if not self.cap.isOpened():
            raise SystemExit(f"Kamera {no} acilamadi")
        self.kutu = None
        if roi_yolu and os.path.exists(roi_yolu):
            with open(roi_yolu, encoding="utf-8") as f:
                self.kutu = json.load(f)["disk"]
        self.isle = isle or (lambda k: GG.on_isle(k, self.kutu))
        self.ad = f"kamera {no}"

    def oku(self, n):
        kareler = []
        while len(kareler) < n:
            ok, k = self.cap.read()
            if not ok:
                raise StopIteration
            kareler.append(self.isle(k))
        return np.stack(kareler)

    def kapat(self):
        self.cap.release()


class NpyKaynak:
    """Kayitli klipleri (src/kamera_kayit.py) sirayla oynatir; aralara duran pervane koyar."""

    def __init__(self, yollar, ara_sn, fps, gercek_zaman):
        parcalar = []
        for i, y in enumerate(yollar):
            x = np.load(y)
            if i and ara_sn > 0:
                parcalar.append(np.repeat(x[:1], int(ara_sn * fps), axis=0))  # hareketsiz kare
            parcalar.append(x)
        self.x = np.concatenate(parcalar)
        self.i, self.fps, self.gercek_zaman, self.t0 = 0, fps, gercek_zaman, time.time()
        self.ad = f"{len(yollar)} klip ({len(self.x) / fps:.1f} sn)"

    def oku(self, n):
        if self.i + n > len(self.x):
            raise StopIteration
        if self.gercek_zaman:
            bekle = self.t0 + (self.i + n) / self.fps - time.time()
            if bekle > 0:
                time.sleep(bekle)
        p = self.x[self.i:self.i + n]
        self.i += n
        return p

    def kapat(self):
        pass


def kare_kaynak_ac(a):
    if a.npy:
        return NpyKaynak(a.npy, a.ara_sn, a.fps, not a.hizli)
    if a.stdin:
        return StdinKareKaynak()
    return KameraKaynak(a.kamera, a.roi)


class SesIsleyici:
    """Her adimda 0,25 sn ses okur, son 0,5 sn'yi siniflandirir."""
    seviye_ad, yok_yazi, ayar_yazi = "Ses seviyesi", "SES YOK / MOTOR DURUYOR", "SAGLAM PERVANE DINLENIYOR"

    def __init__(self, a):
        self.model = SesSiniflandirici()
        self.kaynak = kaynak_ac(a)
        self.adim_sn = ADIM_SN
        self.dolum = PENCERE // ADIM
        self.tampon = np.zeros(PENCERE, np.float32)

    def adim(self):
        self.tampon = np.concatenate([self.tampon[ADIM:], self.kaynak.oku(ADIM)])
        return self.model.pencere_logit(self.tampon), float(np.sqrt(np.mean(self.tampon.astype(np.float64) ** 2)))


class GoruntuIsleyici:
    """Her adimda ADIM_KARE kare okur, son PENCERE_KARE kareyi siniflandirir."""
    seviye_ad, yok_yazi, ayar_yazi = "Hareket seviyesi", "HAREKET YOK / MOTOR DURUYOR", "SAGLAM PERVANE IZLENIYOR"

    def __init__(self, a):
        from goruntu_cikarim import GoruntuSiniflandirici
        self.model = GoruntuSiniflandirici()
        self.kaynak = kare_kaynak_ac(a)
        self.adim_sn = GG.ADIM_KARE / a.fps
        self.dolum = GG.PENCERE_KARE // GG.ADIM_KARE
        self.tampon = np.zeros((GG.PENCERE_KARE, GG.KARE, GG.KARE), np.uint8)

    def adim(self):
        self.tampon = np.concatenate([self.tampon[GG.ADIM_KARE:], self.kaynak.oku(GG.ADIM_KARE)])
        return self.model.pencere_logit(self.tampon), GG.hareket(self.tampon)


class FotoIsleyici:
    """Duran pervane: her adimda bir kare (RGB 128x128), tek kare siniflandirilir."""
    seviye_ad, yok_yazi, ayar_yazi = "Goruntu ayrintisi", "GORUNTU YOK / KAMERA KAPALI", "SAGLAM PERVANE GOSTERILIYOR"

    def __init__(self, a):
        import foto_girdi as FG
        from foto_cikarim import FotoSiniflandirici
        self.FG = FG
        self.model = FotoSiniflandirici()
        if a.npy:
            self.kaynak = NpyKaynak(a.npy, a.ara_sn, a.fps, not a.hizli)
        elif a.stdin:
            self.kaynak = StdinKareKaynak((FG.KARE, FG.KARE, 3))
        else:
            self.kaynak = KameraKaynak(a.kamera, None, isle=FG.on_isle)
        self.adim_sn = 1.0 / a.fps
        self.dolum = 1

    def adim(self):
        k = self.kaynak.oku(1)[0]
        return self.model.pencere_logit(k), self.FG.seviye(k)


def kaynak_ac(a):
    if a.wav:
        return WavKaynak(a.wav, a.ara_sn, not a.hizli)
    if a.stdin:
        return StdinKaynak()
    if shutil.which("arecord"):
        return ArecordKaynak(a.cihaz)
    try:
        return SoundDeviceKaynak(a.cihaz)
    except Exception as h:  # noqa: BLE001
        raise SystemExit(f"Mikrofon acilamadi: arecord yok ve sounddevice calismadi ({h}).\n"
                         "Kurulum: sudo apt install alsa-utils")


# ------------------------------------------------------------------ ekran
def cihaz_bilgisi():
    """Cikarimin hangi makinede calistigi (videoda O1 oldugunun gorunmesi icin)."""
    import platform
    model_adi = ""
    try:
        with open("/proc/device-tree/model", encoding="utf-8", errors="ignore") as f:
            model_adi = f.read().strip("\x00\n ")
    except OSError:
        pass
    return " ".join(x for x in [platform.node(), platform.machine(), model_adi] if x)


CIHAZ = cihaz_bilgisi()
YESIL, KIRMIZI, SARI, GRI, KALIN, SIFIR = "\033[42;30m", "\033[41;97m", "\033[43;30m", "\033[100;97m", "\033[1m", "\033[0m"


class Ekran:
    def __init__(self, tam, saglayici, kaynak_ad):
        self.tam, self.saglayici, self.kaynak_ad = tam, saglayici, kaynak_ad
        if tam:
            print("\033[2J", end="")

    def ciz(self, durum, renk, satirlar, kisa):
        if not self.tam:
            print(kisa, flush=True)
            return
        hiz = "TIDL hizlandirici" if self.saglayici == "TIDLExecutionProvider" else "CPU"
        genislik = 46
        bant = f"{renk}{' ' * genislik}{SIFIR}"
        orta = f"{renk}{KALIN}{durum.center(genislik)}{SIFIR}"
        cikti = ["\033[H", f"{KALIN}PervaneGoz{SIFIR}  |  model: {hiz}  |  girdi: {self.kaynak_ad}",
                 f"cihaz: {CIHAZ}", "",
                 bant, orta, bant, ""] + satirlar
        print("\n".join(s + "\033[K" for s in cikti) + "\033[J", flush=True)


class KameraOnizleme:
    """Ayri bir pencerede canli kamera goruntusu ve ustunde karar seridi (demo videosu icin).

    Yalnizca gosterir: goruntu kaydedilmez, modele verilmez (ses modunda karar sesten gelir).
    """
    RENK = {YESIL: (70, 150, 60), KIRMIZI: (45, 45, 200), SARI: (30, 170, 225), GRI: (120, 120, 120)}

    def __init__(self, no, baslik):
        import threading

        import cv2
        self.cv2 = cv2
        arka = cv2.CAP_DSHOW if os.name == "nt" else cv2.CAP_ANY
        self.cap = cv2.VideoCapture(no, arka)
        if not self.cap.isOpened():
            self.cap = cv2.VideoCapture(no)
        if not self.cap.isOpened():
            raise SystemExit(f"--kamera-goster: kamera {no} acilamadi")
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
        self.durum, self.renk, self.alt = "BASLIYOR", GRI, ""
        self.baslik = baslik
        self.calis = True
        self.is_parcacigi = threading.Thread(target=self._dongu, daemon=True)
        self.is_parcacigi.start()

    def guncelle(self, durum, renk, alt=""):
        self.durum, self.renk, self.alt = durum, renk, alt

    def _dongu(self):
        cv2 = self.cv2
        while self.calis:
            ok, k = self.cap.read()
            if not ok:
                time.sleep(0.05)
                continue
            h, w = k.shape[:2]
            bant = max(60, h // 8)
            cv2.rectangle(k, (0, 0), (w, bant), self.RENK.get(self.renk, (120, 120, 120)), -1)
            olcek = bant / 70.0
            (tw, th), _ = cv2.getTextSize(self.durum, cv2.FONT_HERSHEY_DUPLEX, olcek, max(2, int(olcek * 2)))
            cv2.putText(k, self.durum, ((w - tw) // 2, (bant + th) // 2), cv2.FONT_HERSHEY_DUPLEX, olcek,
                        (255, 255, 255), max(2, int(olcek * 2)), cv2.LINE_AA)
            satirlar = [s for s in (self.baslik, self.alt) if s]
            if satirlar:
                yazi = 0.5 * olcek
                satir_h = int(34 * yazi) + 10
                y0 = h - satir_h * len(satirlar) - 8
                alan = k[y0:h].astype(np.float32)
                k[y0:h] = (alan * 0.35).astype(np.uint8)  # alt seritte koyu zemin, yazi okunsun
                for i, satir in enumerate(satirlar):
                    cv2.putText(k, satir, (14, y0 + satir_h * (i + 1) - 6), cv2.FONT_HERSHEY_SIMPLEX, yazi,
                                (255, 255, 255), 2, cv2.LINE_AA)
            self.son_kare = k
            cv2.imshow("PervaneGoz", k)
            cv2.waitKey(1)

    def kapat(self):
        self.calis = False
        self.is_parcacigi.join(timeout=2)
        self.cap.release()
        self.cv2.destroyAllWindows()


def cubuk(deger, ust, genislik=30):
    dolu = int(round(max(0.0, min(1.0, deger / ust)) * genislik))
    return "[" + "#" * dolu + "-" * (genislik - dolu) + "]"


# ------------------------------------------------------------------ ana dongu
def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--cihaz", default="default", help="arecord aygiti (arecord -l), ornek plughw:1,0")
    p.add_argument("--wav", nargs="+", help="mikrofon yerine bu dosyalari sirayla cal")
    p.add_argument("--stdin", action="store_true",
                   help="sesi standart girdiden oku (16 kHz mono S16_LE; uzaktan erisim, src/mikrofon_aktar.py)")
    p.add_argument("--ara-sn", type=float, default=1.0, help="--wav dosyalari arasina sessizlik")
    p.add_argument("--hizli", action="store_true", help="--wav ile gercek zamani bekleme")
    p.add_argument("--ayarsiz", action="store_true", help="saglam referans ayari yapma")
    p.add_argument("--bekle", type=float, default=3.0, help="ayardan once geri sayim (sn)")
    p.add_argument("--ayar-sn", type=float, default=6.0, help="saglam referans dinleme suresi (sn)")
    p.add_argument("--referans", help="kayitli referansi yukle (json), ayar yapma")
    p.add_argument("--referans-kaydet", help="olculen referansi bu json dosyasina yaz")
    p.add_argument("--esik", type=float, default=3.0, help="hasar icin referanstan sapma esigi")
    p.add_argument("--yumusat", type=float, default=2.0, help="kararin ortalandigi sure (sn)")
    p.add_argument("--sessizlik", type=float, default=0.25, help="referans ses seviyesinin bu oraninin alti 'ses yok'")
    p.add_argument("--sessizlik-mutlak", type=float,
                   help="referans yokken (--ayarsiz) 'ses/hareket yok' esigi "
                        "(ses: RMS, varsayilan 1e-4; goruntu: kare std'si 0-255, varsayilan 3)")
    p.add_argument("--goruntu", action="store_true", help="ses yerine kamera (donen pervane diski) ile calis")
    p.add_argument("--foto", action="store_true", help="duran pervane (ucus oncesi gorsel kontrol), kamera")
    p.add_argument("--kamera", type=int, default=0, help="--goruntu: kamera numarasi")
    p.add_argument("--roi", default=os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "roi.json"),
                   help="--goruntu --kamera: pervane diski kutusu (src/kamera_kayit.py --roi-sec)")
    p.add_argument("--npy", nargs="+", help="--goruntu: kamera yerine kayitli klipler")
    p.add_argument("--fps", type=float, default=15.0, help="--goruntu: kare hizi (stdin/npy icin)")
    p.add_argument("--kamera-goster", type=int, metavar="NO", nargs="?", const=0,
                   help="ayri pencerede canli kamera goruntusu + karar seridi (yalnizca gosterim; varsayilan kamera 0)")
    p.add_argument("--ekran", choices=["tam", "satir"], default="tam" if sys.stdout.isatty() else "satir")
    p.add_argument("--gunluk", help="her karari bu CSV dosyasina yaz")
    p.add_argument("--sure", type=float, default=0, help="bu kadar saniye sonra dur (0: Ctrl+C'ye kadar)")
    a = p.parse_args()
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    if a.sessizlik_mutlak is None:
        a.sessizlik_mutlak = 5.0 if a.foto else 3.0 if a.goruntu else 1e-4
    if a.foto and a.fps == 15.0:
        a.fps = 4.0  # duran pervanede saniyede 4 karar yeter

    isleyici = FotoIsleyici(a) if a.foto else GoruntuIsleyici(a) if a.goruntu else SesIsleyici(a)
    model, kaynak, ADIM_SN_ = isleyici.model, isleyici.kaynak, isleyici.adim_sn
    i_h, i_s = model.siniflar.index("pervane_hasarli"), model.siniflar.index("saglam")
    ekran = Ekran(a.ekran == "tam", model.saglayici, kaynak.ad)
    onizleme = None
    if a.kamera_goster is not None:
        if (a.goruntu or a.foto) and not (a.stdin or a.npy) and a.kamera == a.kamera_goster:
            raise SystemExit("--kamera-goster ayni kamerayi --goruntu/--foto girdisiyle paylasamaz")
        hiz = "TIDL" if model.saglayici == "TIDLExecutionProvider" else "CPU"
        onizleme = KameraOnizleme(a.kamera_goster, f"PervaneGoz | model: {hiz} | cihaz: {CIHAZ}")
        _ciz = ekran.ciz

        def ciz(durum, renk, satirlar, kisa):
            onizleme.guncelle(durum, renk, satirlar[0].strip() if satirlar else "")
            _ciz(durum, renk, satirlar, kisa)
        ekran.ciz = ciz
    t = 0.0

    def adim():
        """Bir adim girdi okur; son pencereyi siniflandirir. Donus: (z, p_hasarli, seviye)."""
        nonlocal t
        logit, seviye = isleyici.adim()
        t += ADIM_SN_
        z = float(logit[i_h] - logit[i_s])
        return z, float(1.0 / (1.0 + np.exp(-z))), seviye

    gunluk = None
    if a.gunluk:
        gunluk_dosya = open(a.gunluk, "w", newline="", encoding="utf-8")
        gunluk = csv.writer(gunluk_dosya)
        gunluk.writerow(["t_sn", "durum", "z", "z_ort", "sapma", "p_hasarli", "rms", "model_ms", "toplam_ms"])

    sayac = collections.Counter()
    try:
        # tamponu doldur
        for _ in range(isleyici.dolum):
            adim()

        # ---- 1. saglam referans ayari
        ref = None
        if a.referans:
            with open(a.referans, encoding="utf-8") as f:
                ref = json.load(f)
        elif not a.ayarsiz:
            bas = t
            while t - bas < a.bekle:
                adim()
                kalan = a.bekle - (t - bas)
                ekran.ciz("AYAR: SAGLAM PERVANEYI DONDURUN", SARI,
                          [f"  Ayar {kalan:4.1f} sn sonra baslayacak.", "  Motoru demo devrinde calistirin."],
                          f"t={t:6.2f} AYAR geri sayim {kalan:.1f}")
            zler, rmsler = [], []
            bas = t
            while t - bas < a.ayar_sn:
                z, _, rms = adim()
                zler.append(z); rmsler.append(rms)
                ekran.ciz("AYAR: " + isleyici.ayar_yazi, SARI,
                          [f"  {cubuk(t - bas, a.ayar_sn)} {t - bas:4.1f} / {a.ayar_sn:.0f} sn",
                           f"  z simdi {z:+.2f}"], f"t={t:6.2f} AYAR z={z:+.2f} rms={rms:.4f}")
            zler = np.array(zler)
            ref = {"z_ort": float(zler.mean()), "z_sd": float(max(zler.std(), SD_TABAN)),
                   "z_sd_olculen": float(zler.std()), "rms": float(np.median(rmsler)),
                   "pencere": int(len(zler)), "sure_sn": a.ayar_sn, "zaman": time.strftime("%Y-%m-%d %H:%M:%S")}
            if a.referans_kaydet:
                with open(a.referans_kaydet, "w", encoding="utf-8") as f:
                    json.dump(ref, f, indent=2)

        # ---- 2. canli siniflandirma
        n_yum = max(1, int(round(a.yumusat / ADIM_SN_)))
        son_z = collections.deque(maxlen=n_yum)
        hasarli, bas = False, t
        while not a.sure or t - bas < a.sure:
            z, p_h, rms = adim()
            # Mikrofonlar/kameralar ve kazanclar cok farkli: esik referans seviyesine goredir.
            sessiz_esik = max(1e-5, a.sessizlik * ref["rms"]) if ref else a.sessizlik_mutlak
            if rms < sessiz_esik:
                son_z.clear(); hasarli = False
                durum, renk, sapma, z_ort = isleyici.yok_yazi, GRI, float("nan"), float("nan")
            else:
                son_z.append(z)
                z_ort = float(np.mean(son_z))
                if ref:
                    sapma = (z_ort - ref["z_ort"]) / ref["z_sd"]
                    # histerezis: hasara gecis esikte, geri donus esigin %70'inde
                    hasarli = sapma > (a.esik * 0.7 if hasarli else a.esik)
                else:
                    sapma = float("nan")
                    hasarli = z_ort > 0.0
                durum, renk = ("PERVANE HASARLI", KIRMIZI) if hasarli else ("SAGLAM", YESIL)
            sayac[durum] += 1
            ms_model = float(np.mean(model.model_ms[-20:]))
            ms_top = float(np.mean(model.toplam_ms[-20:]))
            satirlar = []
            if ref and not np.isnan(sapma):
                satirlar.append(f"  Hasar sapmasi  {sapma:+6.1f}   (esik {a.esik:.1f})  {cubuk(max(sapma, 0), 2 * a.esik)}")
            satirlar += [f"  Model olasiligi (ayarsiz) p_hasarli = {p_h:.2f}",
                         f"  {isleyici.seviye_ad} {rms:.4f}" + (f"  (referans {ref['rms']:.4f})" if ref else ""),
                         (f"  Referans: z = {ref['z_ort']:+.2f} +/- {ref['z_sd']:.2f}, {ref['pencere']} pencere"
                          if ref else "  Referans ayari yok (--ayarsiz)"),
                         f"  Gecikme: model {ms_model:.2f} ms, pencere (oznitelik + model) {ms_top:.1f} ms",
                         f"  Sure {t - bas:6.1f} sn   karar her {ADIM_SN_:.2f} sn, son {a.yumusat:.0f} sn ortalamasi",
                         "", "  Ctrl+C ile cikis"]
            ekran.ciz(durum, renk, satirlar,
                      f"t={t:6.2f} {durum:24s} z={z:+.2f} z_ort={z_ort:+.2f} sapma={sapma:+.2f} p={p_h:.2f} rms={rms:.4f}")
            if gunluk:
                gunluk.writerow([f"{t:.2f}", durum, f"{z:.3f}", f"{z_ort:.3f}", f"{sapma:.3f}", f"{p_h:.4f}",
                                 f"{rms:.5f}", f"{ms_model:.3f}", f"{ms_top:.3f}"])
    except (KeyboardInterrupt, StopIteration):
        pass
    finally:
        kaynak.kapat()
        if onizleme:
            onizleme.kapat()
        if gunluk:
            gunluk_dosya.close()
    print(SIFIR)
    print("Ozet:", dict(sayac), f"| cihaz {CIHAZ} | saglayici {model.saglayici}",
          f"| model ort. {np.mean(model.model_ms):.2f} ms" if model.model_ms else "")


if __name__ == "__main__":
    main()
