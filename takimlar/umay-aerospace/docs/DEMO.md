# Demo videosu planı

Kurallar (şartname ve README şablonu): **30–90 sn**, **kesintisiz ve kurgusuz** canlı çekim; kart,
düzenek ve modelin gerçek ortamda gerçek zamanlı çalıştığı anlaşılmalı; test verisinin modele avantaj
sağlamadığı gösterilmeli; anlatım ya da altyazı eklenebilir. YouTube'a **liste dışı** yüklenir;
bağlantı README'nin "Demo videosu" başlığına ve başvuru formuna konur. Son teslim: 20 Aralık 2026 23.59.

## Gerekenler

- T3-GEM-O1, güç, USB mikrofon (kartın USB'sine), ekran (HDMI) ya da kartın terminalini gösteren dizüstü (SSH)
- Fırçasız motor + ESC + servo tester (ya da kumanda), koruma kafesi, sabit tezgâh
- İki aynı model pervane: biri **sağlam**, biri **ucu kesik** (bir kanadın ucundan ~13 mm kesilmiş;
  TII verisindeki "kırık" tanımı bu). Kesilen pervaneyi işaretleyin.
- Telefon + tripod (tek çekim; kart, motor ve ekran aynı karede ya da kamera yavaşça kayarak)
- Kulak koruyucu, gözlük; pervane değişirken motorun gücü kesilmiş olmalı

## Çekimden önce (kartta, bir kez)

```bash
sudo apt install alsa-utils            # arecord
arecord -l                             # mikrofonun kart/aygıt numarası, ör. card 1, device 0
arecord -D plughw:1,0 -f S16_LE -r 16000 -c 1 -d 5 /tmp/deneme.wav   # 5 sn deneme kaydı
sudo su
source /opt/t3-edgeai-env
cd ~/challenge-01/takimlar/umay-aerospace
python3 src/ortam_kontrol.py           # model, TIDL sağlayıcısı, arecord
python3 src/canli_demo.py --cihaz plughw:1,0   # prova
```

Prova kontrol listesi:
- Mikrofon pervaneye 20–40 cm, kafesin dışında, her çekimde aynı yerde (bantla sabitleyin).
- Motor devri her çekimde aynı (servo tester düğmesini işaretleyin). Ayar bu devirde yapılır; devir
  değişirse ayar geçersiz olur.
- **Devir seçimi:** Açık tezgâh verisinde (BLDC motor M2) model bazı devirlerde hasarı hiç yakalamadı
  (1550, 1750), bazılarında hatasız çalıştı (1400, 1450, 1650, 1850, 2000). Provada 3–4 farklı devirde
  sağlam → kesik denemesi yapın, hasarı en net ayıran devri seçin ve bunu README'de açıkça yazın
  ("demo X devrinde çekildi; Y devrinde hasar yakalanmadı").
- Sağlam pervanede ekran **SAĞLAM** kalmalı, kesik pervanede birkaç saniye içinde **PERVANE HASARLI**
  olmalı. Olmuyorsa: `--esik 2` (daha hassas) ya da `--esik 4` (daha az yanlış alarm) deneyin;
  mikrofonu yaklaştırın.
- `--gunluk prova.csv` ile kararları kaydedin; README'ye kanıt olarak eklenebilir.

## Çekim akışı (~75 sn, tek çekim)

| Süre | Görüntü | Anlatım / altyazı |
|---|---|---|
| 0–10 sn | Kart, mikrofon, motor ve ekran | "T3-GEM-O1, USB mikrofon. Model kartta, internetsiz çalışıyor; ekranda hızlandırıcı/CPU yazıyor." |
| 10–25 sn | Sağlam pervane döner; ekranda **AYAR** (3 sn geri sayım + 6 sn dinleme) | "Model yalnızca açık veriyle eğitildi. Önce sağlam pervaneyi 6 sn dinleyip başlangıç noktasını ölçüyor (dara almak gibi)." |
| 25–35 sn | Ekran **SAĞLAM** | "Sağlam pervane." |
| 35–50 sn | Motoru durdur (ekran **SES YOK**), kesik pervaneyi tak, motoru aynı devirde çalıştır | "Ucu kesik pervaneyi takıyoruz." |
| 50–65 sn | Ekran **PERVANE HASARLI**, hasar sapması çubuğu dolu | "Hasarı birkaç saniyede yakaladı." |
| 65–80 sn | Aynı terminalde `bash degerlendir.sh` çıktısı (makro F1, fps, `tidl_hizlandirici`) | "Jüri test seti, eğitimde hiç kullanılmayan bir drone'un kayıtları; model o drone'u hiç duymadı." |

Çekim sırasında komut: `python3 src/canli_demo.py --cihaz plughw:1,0 --gunluk demo.csv`

## Neden ayar var, dürüstçe ne söylüyoruz

- Model TII ve KAIST açık verileriyle eğitildi; takımın tezgâhı, motoru ve mikrofonu eğitimde hiç yok.
- Görülmemiş bir drone'da (KAIST drone C) modelin sağlam seslere yanlış alarm verdiği görüldü. Ayar,
  sağlam pervanenin model çıktısını ölçüp kararı ona göre kaydırır; model ağırlıkları değişmez, ses
  kaydedilmez, eğitimde kullanılmaz.
- Bilgisayarda test setindeki sesleri mikrofon yerine çalarak yapılan denemede (README, "Sonuçlar"):
  tezgâh motoru M2'de ayarlı mod sağlamı %94, hasarlıyı %71 doğru buldu (ayarsız %95 / %60); KAIST
  drone C'de yerinde dönüş koşullarında iki sınıf da tam doğruydu. İleri uçuşta ve bazı motor
  devirlerinde model iki sınıfı zaten ayıramadığı için ayar da kurtaramadı.
- Model tezgâh verisinden yalnızca iki motorun (M1, M3) 400 penceresini gördü; sizin motor ve
  mikrofonunuzda sonucu ancak prova gösterir.
- Videoda "dengesiz" ve "gevşek montaj" gösterilmez; model bu sınıfları bilmez.

## Kartımız yoksa: T3 uzaktan erişim kartıyla çekim

Organizatörlerin forum yanıtlarına göre (community.t3gemstone.org, konu 1058, 1094, 1110; 11–17 Aralık
2026) fiziksel kart zorunlu değil: "Uzaktan erişim kapsam içindedir." ve "Uzaktan T3-GEM-O1
oturumunda canlı çıktıları gösteren kesintisiz ekran kaydı yeterlidir." Şart: "TIDL çıkarımı gerçekten
O1 üzerinde çalışıyorsa uygundur." Yerel kamera/mikrofon arayüzü ile uzak karttaki çıkarımın aynı
videoda gösterilmesi de kabul edildi (konu 1110).

Uzak kartlarda mikrofon yok. Bu yüzden ses dizüstünün mikrofonundan alınır, SSH ile karta aktarılır;
öznitelik çıkarımı ve model (TIDL) **kartta** çalışır, kartın ekranı dizüstü terminalinde görünür:

```
dizüstü mikrofonu --(SSH, ham 16 kHz ses)--> O1: src/canli_demo.py --stdin --> TIDL --> ekran (SSH ile geri)
```

1. **Erişim:** Takım Kaptanı support@t3gemstone.org'a takım adıyla yazar; bağlantı bilgileri yalnızca
   kaptana e-postayla gelir. Bağlantı bilgilerini repoya, videoya ya da ekrana yazmayın.
2. **Kartta (SSH ile bir kez):** takım klasörünü karta alın (`git clone <fork>` ya da `scp -r`), sonra
   ```bash
   cd challenge-01/takimlar/umay-aerospace
   # Uzak kartlar temiz imajla gelir; Edge AI paketi her randevuda kurulmalı (organizatör, konu 984
   # ve 1076: "ilgili apt paketini kurup reboot atarsanız erişim sağlayabileceksiniz"). Kart hazırlığı
   # 10-15 dk sürebilir; randevuyu buna göre alın.
   source /opt/t3-edgeai-env
   python3 src/ortam_kontrol.py         # "saglayici: TIDLExecutionProvider" görünmeli
   TEST_SETI=test-seti CIKTI_DIZINI=/tmp/pgz bash degerlendir.sh   # kartta jüri ölçümü
   ```
3. **Dizüstünde (Windows):** `pip install sounddevice numpy`, sonra
   ```powershell
   python src/mikrofon_aktar.py --liste      # mikrofon numarası
   python src/mikrofon_aktar.py --ssh <kullanici>@<sunucu> --port <port> --uzak-dizin challenge-01/takimlar/umay-aerospace -- --gunluk demo.csv
   ```
   Parolayı SSH kendisi sorar. Ekranın üstündeki `cihaz:` satırında kartın adı ve `aarch64`,
   `model: TIDL hizlandirici` görünmelidir; videoda bu satırlar okunabilir olmalı.
4. **Çekim:** telefonla tek kare, kesintisiz: dönen pervane + dizüstü mikrofonu + dizüstü ekranı.
   Akış yukarıdaki tabloyla aynı; ilk 10 sn'de "kart uzaktan erişimle bağlı, ses dizüstünden gidiyor,
   çıkarım O1'de" denir ve `cihaz:` satırı gösterilir. Son 15 sn'de kartta `degerlendir.sh` çıktısı.

Bu bilgisayarda 20 Aralık 2026'da uçtan uca denendi (O1 yerine WSL2 Ubuntu + TIDL benzetimi): ses SSH
ile gitti, `TIDLExecutionProvider` ile sınıflandı, ekran geri geldi. Gerçek O1'de henüz denenmedi.

## Yedek plan

Kart ya da mikrofon çekim günü çalışmazsa: kartta `python3 src/canli_demo.py --wav <sağlam.wav> <hasarlı.wav>`
ile kayıttan çalıştırmak **gerçek ortam** şartını tam karşılamaz; yalnızca son çare olarak ve videoda
açıkça söylenerek kullanılmalı.
