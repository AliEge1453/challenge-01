# Kart Komutları

T3-GEM-O1 üzerinde PervaneGöz'ü kurmak, denemek ve jürinin yapacağı değerlendirmeyi kendi kartımızda
tekrarlamak için komutlar. Sırayla gidin. `<kullanici-adi>` yerine fork'un sahibi olan GitHub
kullanıcı adını yazın.

Bölüm 1–4 kartta, bölüm 5 x86 Linux bilgisayarda (Ubuntu 22.04 ya da Windows'ta WSL2) yapılır.

> Not: Bu komutlar şartname, referans repo ve docs.t3gemstone.org belgelerine göre hazırlandı.
> Kartta henüz denenmedi. Bir adım farklı davranırsa hatayı not edin.

---

## 1. Kartı referans ortama getirme (bir kez)

Jüri kartı bu adımlarla kurar; biz de aynısını yapıyoruz.

1. **İmaj:** Gem-Imager ile **T3 Gemstone OS Minimal v2026.1 (Ubuntu 22.04)** imajını O1'in eMMC
   belleğine yazın (docs.t3gemstone.org/tr/imager/emmc). Kartı açın, SSH ya da seri portla bağlanın,
   internete bağlayın.

2. **Edge AI paketi ve git:**
   ```bash
   sudo apt update
   sudo apt install t3-gem-o1-edgeai git
   ```

3. **Overlay:** `/boot/uEnv.txt` dosyasında `overlays=` satırının sonuna, bir boşluk bırakarak
   `k3-am67a-t3-gem-o1-edgeai-apps.dtbo` ekleyin, kaydedin, yeniden başlatın.
   ```bash
   sudo nano /boot/uEnv.txt
   sudo reboot
   ```

4. **Doğrulama:**
   ```bash
   sudo su
   source /opt/t3-edgeai-env
   python3 -c "import onnxruntime as ort; print(ort.get_available_providers())"
   ```
   `source` satırı `SDK: 11_00_00` yazmalı; son komutun çıktısında `TIDLExecutionProvider` olmalı.
   `exit` ile root'tan çıkın.

## 2. Repoyu karta alma

```bash
cd ~
git clone https://github.com/<kullanici-adi>/challenge-01.git
cd challenge-01
```

Güncellemeleri daha sonra almak için: `git pull`.

## 3. Takım klasörünü denetleme ve ortamı kontrol etme

**Şablon denetimi** (modeli çalıştırmaz; GitHub Actions da her commit'te aynısını yapar):
```bash
python3 olcum/kontrol.py --takim umay-aerospace
```
Beklenen: `umay-aerospace: uygun`.

**Ortam kontrolü** (bizim betiğimiz; paketler, TIDL, model süresi, kamera ve mikrofon):
```bash
sudo su
source /opt/t3-edgeai-env
cd /home/<kart-kullanicisi>/challenge-01/takimlar/umay-aerospace
python3 src/ortam_kontrol.py
exit
```
`TIDLExecutionProvider` satırı TAMAM olmalı ve "model yuklendi" satırında `saglayici:
TIDLExecutionProvider` görünmeli. `model/tidl/` repoda hazır (20 Aralık 2026, araç sürümü
`11_00_06_00`). Kart TIDL ile açılamazsa (sürüm uyuşmazlığı vb.) `src/cikarim.py` CPU'ya düşer; o
durumda değerlendirme yine çalışır, bölüm 5 ile kartın SDK sürümüne göre yeniden derleyin.

## 4. Jüri değerlendirmesini kartta tekrarlama

### 4a. Resmi betikle (asıl ölçü)

Repo kök dizininden:
```bash
cd ~/challenge-01
sudo python3 olcum/calistir.py --takim umay-aerospace
```

Sonuç `sonuclar/<tarih-saat>/` altına yazılır:
```bash
ls sonuclar/
cat sonuclar/*/ozet.csv
cat sonuclar/*/umay-aerospace/durum.json
cat sonuclar/*/umay-aerospace/cikti/sonuc.json
```

Durum `basarili` değilse:

| Durum | Bakılacak dosya | Olası neden |
|---|---|---|
| `eksik_dosya` | — | `degerlendir.sh` ya da `test-seti/` yok |
| `kurulum_hatasi` | `kurulum.log` | `requirements.txt` / `apt.txt` satırı kurulamadı |
| `calistirma_hatasi` | `calistirma.log` | Python hatası; çoğu zaman eksik paket ya da yanlış yol |
| `zaman_asimi` | `calistirma.log` | 1800 sn sınırı aşıldı |
| `sonuc_gecersiz` | `cikti/sonuc.json` | `sonuc.json` yazılmadı ya da alan türü hatalı |

Loglar: `cat sonuclar/*/umay-aerospace/calistirma.log`

### 4b. Hızlı deneme (calistir.py olmadan)

Kurulum ve internet kesme adımları olmadan yalnızca değerlendirmeyi çalıştırır:
```bash
sudo su
source /opt/t3-edgeai-env
cd /home/<kart-kullanicisi>/challenge-01/takimlar/umay-aerospace
TEST_SETI=test-seti CIKTI_DIZINI=/tmp/pgz_cikti bash degerlendir.sh
cat /tmp/pgz_cikti/sonuc.json
```

### 4c. Hızlandırıcı ile CPU karşılaştırması (README'deki tablo için)

```bash
# Hızlandırıcıyla (model/tidl/ varsa)
TEST_SETI=test-seti CIKTI_DIZINI=/tmp/pgz_tidl bash degerlendir.sh
# Yalnız CPU
PERVANEGOZ_CPU=1 TEST_SETI=test-seti CIKTI_DIZINI=/tmp/pgz_cpu bash degerlendir.sh

grep -E '"(metrik_degeri|fps|gecikme_ort_ms|model_gecikme_ort_ms|tidl_hizlandirici)"' /tmp/pgz_tidl/sonuc.json /tmp/pgz_cpu/sonuc.json
```
`tidl_hizlandirici` hızlandırıcılı çalışmada 1, CPU çalışmasında 0 olmalı. Makro F1 farkı INT8
nicemlemenin doğruluğa etkisini, gecikme farkı hızlandırıcının kazancını gösterir.

## 5. Modeli TIDL için derleme (x86 bilgisayarda)

TI'nin belgelerine göre derleme kartta değil, x86 bir Linux bilgisayarda yapılır; çıkan "artifact"
dosyaları karta taşınır. Windows'ta WSL2 içinde Ubuntu 22.04 kullanılabilir.

### Tek komutla

Aşağıdaki adımların hepsini (bilgisayar denetimi, ayrı Python ortamı, TI araçlarının kurulumu,
kalibrasyon verisi, derleme ve bilgisayarda TIDL benzetimiyle deneme) yapan betik:

```bash
cd challenge-01/takimlar/umay-aerospace
bash training/tidl_pc_kurulum.sh
```

Kalibrasyon için varsayılan olarak repodaki `training/kalibrasyon/` kullanılır (KAIST drone A ve B'nin
eğitim bölümünden 64 klip; test setindeki drone C'den hiç klip yoktur). Çıktının tamamı
`~/ti-araclar/kurulum.log` dosyasına yazılır; hata olursa bu dosyayı paylaşın.

Notlar (20 Aralık 2026'daki derlemeden):
- `software-dl.ti.com` MEB okul ağında engelli (Akamai 403) ve ağ HTTPS denetimi yapıyor; derleme
  telefon hotspot'unda yapıldı. Sunucu `curl -I` (HEAD) isteğine her ağda 403 döner, `wget` çalışır.
- Betik TI'nin `setup.sh`'ını `--skip_x86_python_install --skip_cpp_deps --skip_arm_gcc_download
  --skip_model_optimizer` ile çalıştırır: torch vb. kurulmaz, toplam indirme birkaç yüz MB.
- `model/tidl/tempDir/` (~74 MB) yalnızca hata ayıklama içindir; repoya eklenmez.
- `tidl_graphVisualiser ... libcgraph.so.6` hatası zararsızdır (yalnızca grafik çizimi atlanır).

### Adım adım (betik çalışmazsa)

1. **edgeai-tidl-tools kurulumu.** SDK sürümü kartla aynı olmalı (11.0). Depodaki sürüm etiketlerinden
   11.0'a karşılık geleni seçin (`git tag` çıktısında `11_00_` ile başlayanlar):
   ```bash
   git clone https://github.com/TexasInstruments/edgeai-tidl-tools.git
   cd edgeai-tidl-tools
   git tag | grep 11_00
   git checkout <11_00_ile_baslayan_etiket>
   export SOC=am67a
   source ./setup.sh
   export TIDL_TOOLS_PATH=$(pwd)/tidl_tools
   export LD_LIBRARY_PATH=$TIDL_TOOLS_PATH:${LD_LIBRARY_PATH:-}
   cd ..
   ```

2. **Derleme.** Kalibrasyon için **eğitim** kayıtları kullanılır, `test-seti/` asla:
   ```bash
   cd challenge-01/takimlar/umay-aerospace
   python3 training/tidl_derle.py            # varsayılan --kalibrasyon training/kalibrasyon
   ls model/tidl/
   ```
   Kalibrasyon klasörü `model/siniflar.txt`'teki her sınıf için bir alt klasör (`saglam/`,
   `pervane_hasarli/`) ve içinde `.wav` dosyaları içerir.

3. **Karta taşıma.** `model/tidl/` klasörünü (`tempDir/` hariç) ve boyut bilgisi yazılmış
   `model/pervanegoz_ses.onnx`'i commit'leyip push'layın, kartta `git pull` yapın.
   Sonra bölüm 4c'yi çalıştırıp `tidl_hizlandirici: 1` görün.

Derlenmiş dosyalar SDK sürümüne bağlıdır; kart ya da araç sürümü değişirse yeniden derleyin.

## 6. Canlı demo (USB mikrofon)

```bash
sudo apt install alsa-utils                    # arecord
arecord -l                                     # mikrofonun kart ve aygıt numarası
sudo su
source /opt/t3-edgeai-env
cd ~/challenge-01/takimlar/umay-aerospace
python3 src/canli_demo.py --cihaz plughw:1,0   # önce 3+6 sn sağlam referans ayarı, sonra canlı karar
```

Seçenekler: `--ayarsiz` (modelin kendi kararı), `--esik 3` (hasar sapma eşiği), `--gunluk demo.csv`
(her kararı kaydet), `--referans-kaydet ref.json` / `--referans ref.json` (ayarı sakla / yeniden kullan).
Çekim planı: [DEMO.md](DEMO.md).

## 7. Kartta veri toplama (iptal edildi)

14 Aralık 2026'da kendi kayıt toplama işi iptal edildi; model yalnızca açık veriyle eğitilip test
ediliyor. Bu bölüm yalnızca mikrofonun kartta çalıştığını denemek için duruyor.
Eski protokol: [KAYIT_PROTOKOLU.md](KAYIT_PROTOKOLU.md).

```bash
sudo apt install libportaudio2 ffmpeg
python3 -m pip install --user sounddevice
cd ~/challenge-01/takimlar/umay-aerospace
python3 src/ortam_kontrol.py          # kamera ve mikrofon listede görünmeli
python3 src/fps_test.py --kamera 0    # en yüksek fps'i veren ayarı not edin
python3 src/kalibrasyon.py --kamera 0 # roi.json (ekran gerekir; SSH'ta X yönlendirme ya da Desktop imajı)
python3 src/kayit.py --sinif saglam --pervane 01 --devir orta --isik a --sure 60 --fps 120 --ses
```

Kayıtlar `veri/ham/` altına yazılır. **Bu klasörü repoya eklemeyin** (yalnızca test pervanelerinin
kısa kesitleri `test-seti/` altına girer). Kayıtları bilgisayara almak için, bilgisayarda:
```bash
scp -r <kart-kullanicisi>@<kart-ip>:~/challenge-01/takimlar/umay-aerospace/veri/ham ./kayitlar
```

`cv2` ortam kontrolünde YOK görünürse: `python3 -m pip install --user opencv-python-headless`.
Bu paket yalnızca veri toplama içindir; değerlendirme (`degerlendir.sh`) kullanmaz.
