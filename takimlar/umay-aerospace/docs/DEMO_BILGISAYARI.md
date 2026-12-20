# Demo bilgisayarı (Windows) kurulumu ve canlı demo

Bu dosya, canlı demonun çekileceği Windows bilgisayar içindir (orada çalışan kişi ya da Claude için).
Model eğitimi ve TIDL derlemesi başka bir bilgisayarda yapıldı; bu bilgisayar yalnızca kamerayı ve
mikrofonu SSH ile uzaktaki T3-GEM-O1 kartına aktarır. Çıkarım (öznitelik + model, TIDL) **kartta**
çalışır, kartın ekranı bu bilgisayarın terminalinde görünür.

```
kamera / mikrofon (bu bilgisayar) --SSH--> O1: src/canli_demo.py --stdin --> TIDL --> ekran (SSH ile geri)
```

## 1. Kurulum (bir kez)

```powershell
winget install -e --id Python.Python.3.12      # Python yoksa; PowerShell'i sonra yeniden açın
python -m pip install numpy opencv-python sounddevice
```

Takım klasörünü alın (fork'tan ya da USB bellekle) ve klasöre girin:
```powershell
git clone <fork-adresi>
cd challenge-01\takimlar\umay-aerospace
```
`model\pervanegoz_goruntu.onnx` ve `model\tidl_goruntu\` yoksa görüntü modeli henüz eklenmemiştir;
klasörün güncel hâlini alın.

SSH Windows'ta yüklüdür (`ssh -V`).

## 2. Kamera ve mikrofon denemesi (bu bilgisayarda, karta bağlanmadan)

```powershell
python src/mikrofon_aktar.py --liste                    # mikrofon numaraları
python src/kamera_kayit.py --roi-sec                     # pervane diskini fareyle seç, ENTER (roi.json)
python src/kamera_aktar.py --yerel -- --sure 20          # görüntü demosu bu bilgisayarda (CPU)
python src/mikrofon_aktar.py --yerel -- --sure 20        # ses demosu bu bilgisayarda (CPU)
```
- Kamera kapalıysa (siyah ekranda üstü çizili kamera simgesi) gizlilik kapağını açın ya da
  Ayarlar > Gizlilik ve güvenlik > Kamera'dan masaüstü uygulamalarına izin verin.
- Telefon web kamerası olarak bağlıysa genelde `--kamera 1`'dir (`kamera_kayit.py` ve `kamera_aktar.py`).
  Model telefon kamerasıyla çekilmiş videolarla eğitildi; demoda da telefon kamerası kullanılmalı.
- Kamera ya da telefon yerinden oynarsa `--roi-sec` yeniden yapılmalı.

## 3. Uzak O1 kartı (T3 uzaktan erişim)

Bağlantı bilgileri yalnızca takım kaptanına e-postayla gelir; bilgiler (özellikle parola) repoya,
ekrana ya da videoya yazılmaz. Randevu saatinde kartta (SSH ile) bir kez:
```bash
# takım klasörünü karta alın (git clone <fork> ya da scp -r), sonra:
cd challenge-01/takimlar/umay-aerospace
# Uzak kartlar temiz imajla gelir: Edge AI paketini T3'ün tarif ettiği şekilde kurun (apt + reboot).
source /opt/t3-edgeai-env
python3 src/ortam_kontrol.py        # "saglayici: TIDLExecutionProvider" görünmeli
```

## 4. Canlı demo (bu bilgisayarda; her biri ayrı PowerShell penceresinde)

```powershell
python src/kamera_aktar.py   --ssh <kullanici>@<sunucu> --port <port> --uzak-dizin challenge-01/takimlar/umay-aerospace
python src/mikrofon_aktar.py --ssh <kullanici>@<sunucu> --port <port> --uzak-dizin challenge-01/takimlar/umay-aerospace
```
- Parolayı SSH kendisi sorar.
- Ekranın üstündeki `cihaz:` satırında kartın adı ve `aarch64`, `model: TIDL hizlandirici` görünmeli.
- Akış: önce sağlam pervane döner (6 sn AYAR), ekran SAGLAM; motor durur (HAREKET YOK / SES YOK);
  kesik pervane takılır, ekran PERVANE HASARLI. Ayrıntı ve çekim planı: `docs/DEMO.md`.

## 5. Video

30–90 sn, kesintisiz ve kurgusuz. Kare içinde: dönen pervane + bu bilgisayarın ekranı (kamera
önizlemesi ve kartın terminali). Telefon kamera olarak kullanılıyorsa ikinci bir telefonla çekin ya da
ekran kaydı alın (organizatör: "Uzaktan T3-GEM-O1 oturumunda canlı çıktıları gösteren kesintisiz
ekran kaydı yeterlidir."). YouTube'a liste dışı yükleyin; bağlantıyı README'nin "Demo videosu"
başlığına ve başvuru formuna ekleyin.
