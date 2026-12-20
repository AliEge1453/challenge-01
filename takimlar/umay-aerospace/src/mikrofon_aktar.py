"""Bilgisayarin mikrofonunu SSH ile uzaktaki T3-GEM-O1'e aktarir; canli demo kartta calisir.

T3 Vakfi'nin uzaktan erisim kartlarinda mikrofon yoktur. Bu betik bilgisayarin mikrofonundan
16 kHz mono ses alir, SSH ile karttaki `src/canli_demo.py --stdin`'e yollar. Ozellik cikarimi ve
model (TIDL) KARTTA calisir; kartin ekrani bu terminalde gorunur. Ses hicbir yere kaydedilmez.

    python src/mikrofon_aktar.py --liste                                 # mikrofonlari listele
    python src/mikrofon_aktar.py --ssh kullanici@sunucu --uzak-dizin challenge-01/takimlar/umay-aerospace
    python src/mikrofon_aktar.py --ssh kullanici@sunucu --port 2222 --uzak-dizin ... -- --esik 3
    python src/mikrofon_aktar.py --yerel                                 # kart yerine bu bilgisayarda dene

`--` sonrasindaki her sey karttaki canli_demo.py'ye aynen gecer. Parola ya da anahtar sorulursa
SSH kendisi sorar. Windows'ta OpenSSH istemcisi yerlesiktir (ssh.exe).

Gereken: pip install sounddevice numpy
"""
import argparse
import os
import queue
import shlex
import subprocess
import sys
import threading

import numpy as np

SR = 16000
BLOK = 800  # 50 ms


def mikrofonlari_listele():
    import sounddevice as sd
    print(sd.query_devices())
    print("\nVarsayilan giris:", sd.default.device[0])


def baglanti_argumanlari(p):
    """SSH/yerel calistirma secenekleri (kamera_aktar.py da kullanir)."""
    p.add_argument("--ssh", help="kullanici@sunucu (uzaktan erisim bilgileri)")
    p.add_argument("--port", help="SSH portu")
    p.add_argument("--anahtar", help="SSH ozel anahtar dosyasi (-i)")
    p.add_argument("--ssh-secenek", action="append", default=[], metavar="AD=DEGER",
                   help="ek SSH secenegi (-o), tekrar edilebilir")
    p.add_argument("--uzak-dizin", default="challenge-01/takimlar/umay-aerospace",
                   help="kartta takim klasoru (ev dizinine gore ya da tam yol)")
    p.add_argument("--ortam", default="/opt/t3-edgeai-env",
                   help="kartta once source edilecek Edge AI ortam dosyasi (yoksa atlanir)")
    p.add_argument("--uzak-python", default="python3")
    p.add_argument("--yerel", action="store_true", help="SSH yerine bu bilgisayarda canli_demo.py calistir")
    p.add_argument("demo_arg", nargs=argparse.REMAINDER, help="-- sonrasi: canli_demo.py secenekleri")


def demo_komutu(a, mod_arg):
    """Karttaki (ya da --yerel ile bu bilgisayardaki) canli_demo.py'yi baslatan komut."""
    demo_arg = list(mod_arg) + [x for x in a.demo_arg if x != "--"]
    if "--ekran" not in demo_arg:
        demo_arg += ["--ekran", "tam"]
    if a.yerel:
        kok = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        return [sys.executable, os.path.join(kok, "src", "canli_demo.py")] + demo_arg
    if not a.ssh:
        raise SystemExit("--ssh kullanici@sunucu gerekli (ya da bilgisayarda denemek icin --yerel)")
    uzak = (f"cd {shlex.quote(a.uzak_dizin)} && "
            f"{{ [ -f {shlex.quote(a.ortam)} ] && . {shlex.quote(a.ortam)}; }} ; "
            f"export PYTHONUNBUFFERED=1; "
            + " ".join(shlex.quote(x) for x in [a.uzak_python, "src/canli_demo.py"] + demo_arg))
    # -T: uzak tarafta terminal acilmaz, ham veri bozulmadan gecer; ekran renkleri yine gorunur.
    komut = ["ssh", "-T", "-o", "ServerAliveInterval=15"]
    if a.port:
        komut += ["-p", a.port]
    if a.anahtar:
        komut += ["-i", a.anahtar]
    for s in a.ssh_secenek:
        komut += ["-o", s]
    return komut + [a.ssh, uzak]


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--liste", action="store_true", help="mikrofonlari listele ve cik")
    p.add_argument("--cihaz", help="mikrofon numarasi ya da adinin bir parcasi (--liste)")
    baglanti_argumanlari(p)
    a = p.parse_args()

    if a.liste:
        mikrofonlari_listele()
        return
    komut = demo_komutu(a, ["--stdin"])

    import sounddevice as sd
    cihaz = a.cihaz
    if cihaz is not None and cihaz.isdigit():
        cihaz = int(cihaz)
    kuyruk = queue.Queue(maxsize=200)
    dusen = [0]

    def geri_cagir(veri, n, zaman, durum):
        try:
            kuyruk.put_nowait(bytes(veri))
        except queue.Full:
            dusen[0] += 1

    if os.name == "nt":
        os.system("")  # Windows konsolunda ANSI renklerini ac
    print(f"Mikrofon: {sd.query_devices(cihaz, 'input')['name']}  ->  "
          f"{'bu bilgisayar' if a.yerel else a.ssh}", file=sys.stderr, flush=True)
    surec = subprocess.Popen(komut, stdin=subprocess.PIPE)

    def yaz():
        try:
            while True:
                b = kuyruk.get()
                if b is None:
                    break
                surec.stdin.write(b)
                surec.stdin.flush()
        except (BrokenPipeError, OSError):
            pass

    yazici = threading.Thread(target=yaz, daemon=True)
    yazici.start()
    try:
        with sd.RawInputStream(samplerate=SR, channels=1, dtype="int16", blocksize=BLOK,
                               device=cihaz, callback=geri_cagir):
            while surec.poll() is None:
                try:
                    surec.wait(timeout=0.5)
                except subprocess.TimeoutExpired:
                    pass
    except KeyboardInterrupt:
        pass
    finally:
        kuyruk.put(None)
        try:
            surec.stdin.close()
        except OSError:
            pass
        try:
            surec.wait(timeout=5)
        except subprocess.TimeoutExpired:
            surec.terminate()
    if dusen[0]:
        print(f"Uyari: {dusen[0]} ses blogu gonderilemedi (baglanti yavas).", file=sys.stderr)


if __name__ == "__main__":
    np.zeros(1)  # numpy sounddevice icin gerekli; erken hata versin
    main()
