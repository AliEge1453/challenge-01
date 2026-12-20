# PervaneGöz: Pervane ve Rotorların Akıllı Dinamik Parmak İzi

Dönen bir pervanenin sesini T3-GEM-O1 üzerinde, internetsiz işleyerek pervanenin **sağlam** mı
yoksa **hasarlı** (kesik ya da kırık kanat) mı olduğunu söyleyen sistem.

> **Durum (20 Aralık 2026):** Model ve test seti yalnızca **açık veriyle** kuruldu. Test seti, eğitimde
> hiç kullanılmayan bir drone'un ve bir motorun kayıtlarından oluşur. Model TIDL için derlendi
> (`model/tidl/`, tüm katmanlar C7x'te) ve bilgisayardaki TIDL benzetiminde CPU ile aynı sonucu verdi.
> **Takımın T3-GEM-O1 kartı yok**; T3'ten uzaktan erişim istendi, teslime kadar yanıt gelmedi. Bu yüzden
> kod gerçek O1'de hiç çalıştırılmadı; demo videosu ve aşağıdaki süreler bilgisayarda (CPU) alındı.
> Görüntü kolunun kodu repoda hazır, modeli henüz eğitilmedi (bkz. [Final planı](#final-planı)).

## Problem ve kullanım senaryosu

İnsansız hava araçlarında ve pervaneli sistemlerde ucu kesik ya da kırık bir pervane titreşimi artırır,
motoru ve gövdeyi yıpratır ve uçuş güvenliğini tehlikeye atar. Bu tür kusurlar çoğu zaman gözle
görülmez; ancak pervane dönerken ses imzasında ortaya çıkar.

PervaneGöz, uçuş öncesi bir kontrol olarak çalışır: pervane döndürülür, USB mikrofonun sesi kart
üzerinde 0,5 saniyelik pencerelere bölünüp sınıflandırılır ve birkaç saniyede bir karar verilir.
İşlemin kartta yapılması sahada (hangar, tarla, atölye) internet gerektirmeden, düşük gecikmeyle ve
veriyi dışarı göndermeden kontrol yapılmasını sağlar.

**Kapsam sınırı:** Başlangıçta hedeflenen "dengesiz" ve "gevşek montaj" sınıfları için etiketli açık
drone ses verisi bulunamadı. Bu yüzden model iki sınıfla sınırlandırıldı; bu iki arıza türü için
başarı iddia edilmez.

## Donanım düzeneği

- T3-GEM-O1 (TI AM67A / J722S)
- USB mikrofon (ses 16 kHz tek kanala indirgenir; `src/ses_girdi.py`)
- Demo için: fırçasız motor + ESC + servo tester, sabit tezgâh, koruma kafesi; bir sağlam ve bir
  ucu kesilmiş pervane
- Takımın kendi kartı yok. Organizatörlerin forum yanıtlarına göre T3 Vakfı'nın uzaktan erişim kartı
  kapsam içinde; uzak kartta mikrofon olmadığı için ses bilgisayarın mikrofonundan alınıp SSH ile karta
  aktarılacak şekilde araçlar hazır (`src/mikrofon_aktar.py` → kartta `src/canli_demo.py --stdin`;
  ayrıntı [docs/DEMO.md](docs/DEMO.md)). Erişim teslime kadar gelmediği için bu yol henüz denenmedi.
- Teslimdeki demo düzeneği: drone (fırçasız motor, sağlam pervane), bilgisayarın dahili mikrofon dizisi
  (Windows "ses geliştirmeleri" kapalı; açıkken motor sesini gürültü sayıp siliyordu), kamera yalnızca
  gösterim için (`--kamera-goster`).

## Kurulum ve çalıştırma

Referans ortam: T3 Gemstone OS Minimal v2026.1 (Ubuntu 22.04) + t3-gem-o1-edgeai 11.0.

Kurulum tamamlandıktan sonra uygulama internet bağlantısı olmadan çalışmalıdır.

```bash
# Kurulum: değerlendirme ek paket gerektirmez (numpy ve onnxruntime referans ortamda hazır).
pip install -r requirements.txt

# Uygulamayı çalıştırma: USB mikrofondan canlı karar (önce 6 sn sağlam referans ayarı)
sudo apt install alsa-utils && arecord -l
python3 src/canli_demo.py --cihaz plughw:1,0
# Demo videosu için: ayrı pencerede canlı kamera görüntüsü ve üstünde karar şeridi (yalnızca gösterim)
python3 src/canli_demo.py --kamera-goster

# Uzaktan erişim kartında (mikrofonsuz): dizüstünde çalıştırılır, ses SSH ile karta gider
python src/mikrofon_aktar.py --ssh <kullanici>@<sunucu> --uzak-dizin challenge-01/takimlar/umay-aerospace

# Tek bir kaydı sınıflandırma (16/24 bit WAV; örnekleme hızı otomatik 16 kHz'e çevrilir)
python3 -c "import sys; sys.path.insert(0,'src'); from cikarim import SesSiniflandirici; print(SesSiniflandirici().dosya_tahmin('kayit.wav'))"

# test-seti/ ile değerlendirme (repo kök dizininden; degerlendir.sh'ı çalıştırır)
sudo python3 olcum/calistir.py --takim umay-aerospace
```

Eğitim araçları (`training/`) için: `pip install -r training/requirements-egitim.txt`.

Kartın referans ortama getirilmesi, değerlendirmenin kartta tekrarlanması ve TIDL derlemesi:
[docs/KART_KOMUTLARI.md](docs/KART_KOMUTLARI.md).

## Model

- **Mimari:** Log-mel spektrogram (16 kHz, 0,5 sn pencere, n_fft 2048, atlama 96; 3 kanal: mel, zaman
  türevi, frekans türevi; 64×64) üzerinde 4 bloklu küçük CNN (Conv-BN-ReLU-MaxPool ×4, GlobalAvgPool,
  Linear), 79 378 parametre. Kayıt kararı pencere olasılıklarının ortalamasıdır.
- **Model biçimi:** ONNX, opset 11, sabit giriş 1×3×64×64 (`mel`), çıkış 2 logit (`logit`).
- **Model dosyaları:** `model/pervanegoz_ses.onnx`, sınıf sırası `model/siniflar.txt`
  (`saglam`, `pervane_hasarli`).
- **Görev türü:** Sınıflandırma (2 sınıf), girdi ses.
- **Başarım metriği ve gerekçesi:** Makro F1. Sahada sağlam pervane çok daha sık görülür; doğruluk bu
  dengesizlikte yanıltır. Hasarı kaçırmak uçuş riski, sağlam pervaneye alarm vermek gereksiz bakım ve
  güven kaybı demektir; makro F1 iki sınıfın F1'ini eşit ağırlıkla ortalar ve iki hatayı da cezalandırır.
  Eşik gerektirmeyen AUC ek olarak raporlanır, ama sistem karar verdiği için ana metrik F1'dir.
- **Eğitim verisi:** Yalnızca açık veri.
  - TII UAV Propeller Anomaly Audio Data Set (Katta ve ark., ICASSP 2022): 293 uçuş kaydı, 16 kHz,
    Holybro X500; normal → `saglam`, 1/2/3/4 kırık pervane → `pervane_hasarli`. Lisansı belirtilmediği
    için repoda yoktur.
  - KAIST drone arıza sesi v1 (Yi, Choi, Lee; Zenodo 10.5281/zenodo.7779574; CC BY 4.0): 3 oyuncak
    drone, 0,5 sn klipler, kampüs gürültüsüyle 10–15 dB SNR'de karıştırılmış. N → `saglam`,
    PC1–4 (pervane kesiği) → `pervane_hasarli`. MF1–4 (motor arızası) eğitimde kullanılmadı.
  - Mendeley "Brushless DC Motor sound dataset for PdM" (Prieto Estacio, Universidad del Cauca, 2023;
    10.17632/j4yr5fmhv4.1; CC BY 4.0): tezgâhta A2212 fırçasız motorlar, ~10 sn, 16 kHz.
    Healthy → `saglam`, Propeller → `pervane_hasarli`; Bearing (rulman) kullanılmadı. Eğitimde motor
    M1 ve M3. Takımın demo tezgâhına en yakın açık veri budur.
  - Toplam 67 820 pencere (0,5 sn). Ayrıntı: `training/gorev_a/bolme.json`.
- **Test verisi:** `test-seti/` içinde 500 örnek: KAIST **drone C**'den 484 klip (242 sağlam, 242 pervane
  kesiği; 6 uçuş yönü ve 4 kesik düzeyine eşit paylı) ve Mendeley BLDC **motor M2**'nin 16 kaydı
  (8 sağlam, 8 pervane arızalı; farklı devirler). Drone C ve motor M2 eğitimde ve doğrulamada hiç
  kullanılmadı; bölme pencere değil drone / motor bazındadır. Her dosyanın özgün adı
  `test-seti/kaynaklar.csv`'de. Biçim: [test-seti/README.md](test-seti/README.md).
- **Eğitim süreci:** Bilgisayarda, CPU üzerinde (PyTorch), sıfırdan. `training/ses_veri_hazirla.py`
  pencere önbelleğini ve sabit bölmeyi kurar; `training/ses_gorev_a_egit.py` 12 epok eğitir (~7 dk).
  Her epokta her (kaynak, sınıf) hücresinden eşit sayıda pencere çekilir; SpecAugment ve zamanda
  kaydırma kullanılır. En iyi epok doğrulama kümesiyle seçilir (KAIST A ve B'nin "CC" yönü; TII'de
  ayrı kırık pervane konumları). Test kümesi model seçiminde kullanılmadı.
- **Hızlandırıcıya derleme:** TI edgeai-tidl-tools (SDK 11.0, SOC=am67a) ile INT8 derleme,
  `training/tidl_derle.py` (tek komut: `training/tidl_pc_kurulum.sh`). Kalibrasyon `training/kalibrasyon/`
  (KAIST A ve B eğitim bölümünden 64 klip, BLDC motor M1'den 4 kayıt). Çıktılar `model/tidl/`; `src/cikarim.py` bu klasörü bulursa
  `TIDLExecutionProvider` kullanır. 20 Aralık 2026'da edgeai-tidl-tools `11_00_06_00` ile (organizatörün
  forumda önerdiği sürüm; `11_00_08_00` ile de aynı sonuç alındı) WSL2 Ubuntu 22.04'te derlendi.
  TIDL oturumu açılamazsa ya da birkaç eğitim girdisinde CPU'dan belirgin farklı sonuç verirse
  (sürüm uyuşmazlığı) `src/cikarim.py` uyarı yazıp CPU'ya düşer; değerlendirme çökmez (bozuk derleme
  dosyasıyla denendi). Benzetimde TIDL ile CPU logitleri arasındaki en büyük fark 0,34. Derleyici ONNX'teki ara katman boyutlarını ister; `tidl_derle.py` bunları
  `onnx.shape_inference` ile model dosyasına yazar (hesaplama değişmez, CPU sonucu aynı kaldı).
- **Hızlandırıcıda / CPU'da çalışan kısım:** Derleme raporuna göre modelin 15 düğümünün 15'i tek bir
  alt grafikte C7x/MMA hızlandırıcısında (Conv, ReLU, MaxPool, GlobalAveragePool, Flatten, Gemm; BatchNorm
  dışa aktarımda Conv'a katlanmış). CPU'da kalan: ses okuma, yeniden örnekleme, log-mel öznitelik
  çıkarımı ve pencere ortalaması.
- **Hazır model kullanıldıysa:** Hazır model kullanılmadı; ağ sıfırdan eğitildi.

## Sonuçlar

`test-seti/` üzerinde (`src/degerlendir.py`, bilgisayarda CPU; kartta ölçülecek):

| | Değer |
|---|---|
| Makro F1 | 0,734 (sağlam F1 0,708, hasarlı F1 0,759; doğruluk 0,736) |
| Kaynak bazlı makro F1 | KAIST drone C 0,732 (484 klip); BLDC motor M2 0,733 (16 kayıt) |
| FPS (0,5 sn'lik ses penceresi, öznitelik + model) | 197 (bilgisayar) |
| Gecikme ortalama / p95 (ms) | 5,1 / 6,4 (bilgisayar; yalnızca model 0,23) |

Karışıklık matrisi (satır gerçek, sütun tahmin): sağlam [160, 90], hasarlı [42, 208]. Model hasarı
çoğunlukla yakalıyor ama görmediği drone'un sağlam sesinde hâlâ sık yanlış alarm veriyor. Drone C'nin
tamamında (9 600 pencere) makro F1 0,753'tür; test setindeki 484 klipte 0,732 çıkması alt küme
seçiminin etkisidir (farklı bir 500'lük seçimde 0,754 ölçüldü).

Kaynak bazlı ve çapraz kaynak sonuçları (pencere bazlı makro F1; `training/gorev_a/sonuc.json` ve
BLDC eklenmeden önceki deneyler `training/gorev_a/sonuc_bldcsiz_capraz.json`):

| Eğitim | TII testi (görülmemiş kırık konumları) | KAIST drone C (görülmemiş drone) | BLDC motor M2 (görülmemiş motor) |
|---|---|---|---|
| TII + KAIST + BLDC (teslim edilen model) | 0,999 | 0,753 (AUC 0,832) | 0,763 |
| TII + KAIST | 1,000 | 0,732 (AUC 0,859) | 0,496 |
| Yalnızca TII | 1,000 | 0,385 (her şeyi "hasarlı" diyor) | – |
| Yalnızca KAIST | 0,459 | 0,761 (AUC 0,839) | – |

- Aynı platform içinde ayrım kolay: TII'de kırık pervane konumu testte hiç görülmemişken bile hatasız.
- Görülmemiş drone'da başarı uçuş yönüne bağlı: yerinde dönüşte (C, CC) 0,89–0,94, ileri uçuşta 0,39.
- Bir veri setinden ötekine geçiş zayıf: drone verisiyle eğitilen model tezgâh motorunda yazı tura
  düzeyindeydi (0,496); tezgâh verisi (BLDC M1, M3) eklenince görülmemiş M2 motorunda 0,763'e çıktı.
  Yayımlanmış çalışmaların çoğu pencereleri rastgele bölerek %95–98 bildirir; drone ve kayıt bazlı
  bölmede bu sayıların düştüğü başka çalışmalarda da gösterilmiştir.
- KAIST'teki motor arızası (MF) klipleri eğitimde yoktu; modelin bunların %39–53'üne "hasarlı" demesi,
  modelin pervaneye özgü değil kısmen genel "anormal ses" öğrendiğini düşündürüyor.

Hızlandırıcılı (INT8) ve yalnız CPU (float32) çalışmanın karşılaştırması, bilgisayarda TI'nin TIDL
benzetimiyle (`training/tidl_pc_kurulum.sh`, 6. adım):

| | TIDL INT8 (benzetim) | Yalnız CPU |
|---|---|---|
| Makro F1 | 0,7335 | 0,7335 |
| Karışıklık matrisi | sağlam [160, 90], hasarlı [42, 208] | aynı |

INT8 nicemleme test setindeki hiçbir kararı değiştirmedi. Benzetim hızlandırıcıyı x86 üzerinde taklit
ettiği için süreleri kartı temsil etmez; kart üzerindeki gecikme ve FPS karşılaştırması
`docs/KART_KOMUTLARI.md` bölüm 4c ile ölçülüp buraya eklenecek.

**Canlı kullanımda sağlam referans ayarı** (`src/canli_demo.py`): Model, takımın tezgâhını ve mikrofonunu
hiç duymadı. Bu yüzden canlı çalışmada önce sağlam pervane 6 sn dinlenir; modelin hasar payı
(z = logit_hasarlı − logit_sağlam) için ortalama ve yayılım ölçülür ve karar "bu referanstan 3 yayılımdan
fazla sapma" olur. Model ağırlıkları değişmez, ses kaydedilmez. Jüri test seti (`degerlendir.sh`) bu ayar
olmadan, modelin kendi kararıyla değerlendirilir. Bilgisayarda test bölümündeki sesleri (drone C, motor M2)
mikrofon yerine sırayla çalarak yapılan deneme (sağlam → 1 sn sessizlik → hasarlı; 0,25 sn'de bir karar,
son 2 sn ortalaması):

| Ses (test bölümünden) | Ayarlı: sağlam doğru / hasarlı doğru | Ayarsız: sağlam doğru / hasarlı doğru |
|---|---|---|
| BLDC motor M2, 8 devir, her devirde sağlam ve arızalı aynı devirde | 151/160 (%94), 185/259 (%71) | 152/160 (%95), 156/259 (%60) |
| KAIST drone C, yön C (yerinde) | 42/42, 39/39 | 75/78, 39/39 |
| KAIST drone C, yön CC (yerinde dönüş) | 42/42, 39/39 | 72/78, 39/39 |
| KAIST drone C, yön L (sola uçuş) | 42/42, 22/39 | 78/78, 22/39 |
| KAIST drone C, yön F (ileri uçuş) | 42/42, 0/39 | 0/78, 39/39 |

BLDC M2'de devir 1400, 1450, 1650, 1850 ve 2000'de iki sınıf da tam doğru; 1550 ve 1750'de hasar hiç
yakalanmadı, 1950'de kısmen. Ayar yanlış alarmları azaltıyor ve hasarı yakalamayı artırıyor; model iki
sınıfı hiç ayıramadığında (ileri uçuş, bazı devirler) ise ayar da işe yaramıyor.

## Demo videosu

**Video:** <https://youtu.be/X2b7hyO9fUg> (YouTube, liste dışı)

Video ~85 sn'dir: kısa tanıtım kartları (proje, gerçek sağlam ve kesik pervane spektrogramları, görüntü
kolu planı, kartın neden kullanılamadığı), ardından **kesintisiz canlı çekim** ve kapanış. Canlı çekimde
`src/canli_demo.py --kamera-goster` bilgisayarda (CPU) çalışır: gerçek drone, sağlam pervane, canlı
mikrofon. Önce sağlam pervaneyle referans alınır, karar **SAĞLAM**; motor durunca **SES YOK**.

Dürüstçe belirtmemiz gerekenler:
- Kart olmadığı için canlı çekim O1'de değil, bilgisayarda yapıldı.
- Kesik pervanemiz kalmadığı için hasarlı durum videoda **canlı** gösterilemedi. Hasarlı sınıfın
  başarısı test setiyle ölçüldü (yukarıda); görülmemiş BLDC motor M2'nin sağlam ve kesik pervane
  kayıtlarıyla `canli_demo.py --wav` denemesinde 1400, 1450, 1650, 1850 ve 2000 devirde karar
  SAĞLAM → PERVANE HASARLI olarak doğru değişti.
- Kamera penceresi yalnızca gösterim içindir; kararlar sesten verilir.
- Tanıtım kartları ve kurgu (yalnızca baş/son kırpma, kartların eklenmesi) Claude ile hazırlandı,
  seslendirme ElevenLabs ile yapıldı. Canlı çekimin içi kesilmedi.

Çekim planı ve kontrol listesi: [docs/DEMO.md](docs/DEMO.md).

## Final planı

Finale kalınırsa 21 Ocak 2027'ye kadar yapılacaklar:
- **Kart:** Kodu gerçek O1'de çalıştırmak (`docs/KART_KOMUTLARI.md`), TIDL ile CPU arasındaki gecikme
  farkını kartta ölçüp buraya yazmak.
- **Kendi düzeneğimiz:** Sağlam ve kesik pervaneyle, farklı devirlerde kayıt; modeli bu kayıtlarla
  ince ayarlamak ve hasarlı durumu canlı göstermek.
- **Görüntü kolu (kod hazır, model yok):** dönen pervanenin disk izi (`src/goruntu_*.py`,
  `training/goruntu_egit.py`; kanat ucuna bant ile) ve uçuş öncesi duran pervane fotoğrafı
  (`src/foto_*.py`, `training/foto_egit.py`, `training/foto_donustur.py`). Açık görüntü verisi
  bulunamadı; kendi kayıtlarımızla eğitilecek.
- **Titreşim kolu:** O1'deki ICM-20948 IMU motor tezgâhına bağlanarak; açık DronePropB titreşim
  verisiyle (Mendeley, CC BY 4.0) ön eğitim. Uzaktan erişim kartının IMU'su düzeneğe bağlı olmadığı
  için bu teslimde yapılmadı.
- Ses, görüntü ve titreşim kararlarının birleştirilmesi.

## Bu yarışmadaki katkı

Proje bu yarışma için geliştirilmiştir.

## Kullanılan yapay zekâ araçları

Claude (Anthropic): literatür ve açık veri seti araştırması, kod yazımı (veri hazırlama, öznitelik
çıkarımı, eğitim ve değerlendirme betikleri), belgelerin taslağı, demo videosunun tanıtım kartları ve
kurgusu. ElevenLabs: demo videosunun seslendirmesi. Tüm çıktılar takım tarafından incelenmektedir.

## Takım ve lisans

- **Takım:** Umay Aerospace
- **Takım Kaptanı:** [@AliEge1453](https://github.com/AliEge1453)
- **Üyeler:** (GitHub kullanıcı adları eklenecek)
- **Danışman:** (var / yok)
- **Lisans:** Bu repodaki çalışmalar referans repodaki lisans koşullarına tabidir; [LICENSE](LICENSE) dosyasına bakın.
  `test-seti/` ve `training/kalibrasyon/` altındaki ses dosyaları KAIST ve Mendeley BLDC veri setlerinden
  türetilmiştir ve CC BY 4.0 lisansındadır (aşağıda).
- **Üçüncü taraf model, veri seti ve kütüphaneler:**
  - KAIST: W. Yi, J.-W. Choi, J.-W. Lee, "Sound-based drone fault classification using multi-task
    learning", veri seti, Zenodo, 2023, <https://doi.org/10.5281/zenodo.7779574>. Lisans CC BY 4.0
    (<https://creativecommons.org/licenses/by/4.0/>). Değişiklikler: 24 bit → 16 bit PCM, yeniden
    adlandırma, alt küme seçimi.
  - Mendeley BLDC: R. S. Prieto Estacio, "Brushless DC Motor sound dataset for PdM", Mendeley Data, V1,
    2023, <https://doi.org/10.17632/j4yr5fmhv4.1>. Lisans CC BY 4.0. Değişiklikler: stereo → mono
    (kanal ortalaması), yeniden adlandırma; test setine yalnızca motor M2 kayıtları kondu.
  - TII UAV Propeller Anomaly Audio Data Set, Katta ve ark., ICASSP 2022,
    <https://github.com/tiiuae/UAV-Propeller-Anomaly-Audio-Dataset>. Lisans belirtilmemiş; yalnızca
    eğitimde kullanıldı, veri repoda yer almaz.
  - NumPy (BSD-3-Clause), ONNX Runtime (MIT), PyTorch (BSD-3-Clause), scikit-learn (BSD-3-Clause),
    ONNX (Apache-2.0).
