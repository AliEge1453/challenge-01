# PervaneGöz Kayıt Protokolü

Bu belge, dört sınıflı eğitim ve test verisinin nasıl kaydedileceğini tanımlar. Amaç şu:
kaydı kim alırsa alsın aynı veri çıksın, model de pervanenin durumunu öğrensin; ışığı,
günü ya da hangi pervanenin takıldığını öğrenmesin.

Açık veri setlerinde gevşek montaj sınıfı yok, dengesizlik de çok az var (bkz.
`reports/Pervane arıza veri setleri.md`). Bu yüzden dört sınıfın hepsini kendimiz kaydediyoruz.

## 1. Sınıf tanımları

Her sınıfın ölçülebilir bir tanımı var. Hasarı "göz kararı" değil, ölçüyle oluşturun ve
ölçüyü `kayit_listesi.csv`'ye yazın.

| Sınıf (`--sinif`) | Nasıl oluşturulur | Alt etiket (CSV `alt_sinif`) |
|---|---|---|
| `saglam` | Yeni, hasarsız pervane, motora normal torkla takılı, montaj vidaları sıkı | `-` |
| `dengesiz` | Tek kanadın üst yüzüne, uca yakın, tartılmış elektrik bandı yapıştırılır | `bant_hafif` (~0,1 g), `bant_agir` (~0,3 g) |
| `uc_hasarli` | Tek kanadın ucu düz kesilir (maket bıçağı / yan keski) | `kesik_kucuk` (yarıçapın ~%5'i), `kesik_buyuk` (~%12'si) |
| `gevsek` | Sağlam pervane; motoru düzeneğe bağlayan vidalardan biri ya da ikisi gevşetilir | `vida_1` (1 vida 1 tur gevşek), `vida_2` (çapraz 2 vida 1 tur gevşek) |

Notlar:
- Bant kütlesini 0,01 g hassasiyetli terazide tartın. Ağırlık pervanenin boyutuna göre
  ayarlanabilir; önemli olan iki seviyenin olması ve ölçülerin kaydedilmesi.
  Yöntem Al-Haddad ve ark. (2025) veri setindeki bantla dengesizlik yaklaşımına dayanır.
- Kesik oranları Cinoğlu ve ark. (2024) çalışmasındaki 1 cm / 2,5 cm uç kesiklerinin
  küçük pervaneye ölçeklenmiş halidir. 5 inçlik (yarıçap ~63 mm) pervanede yaklaşık 3 mm ve 8 mm.
  Kesikten sonra kalan kanat uzunluğunu kumpasla ölçüp yazın.
- Gevşek montajda "1 tur" vidayı tam sıkı konumdan 1 tam tur geri çevirmek demektir.
  Vidanın düşmeyeceğinden emin olun (bkz. Güvenlik).

## 2. Pervane envanteri ve numaralandırma

Her fiziksel pervanenin kalıcı bir numarası olur; numarayı pervanenin göbeğine
kalıcı kalemle yazın. Bir pervane yalnızca bir sınıfa aittir.

| Sınıf | Eğitim pervaneleri | Test pervanesi |
|---|---|---|
| `saglam` | 01, 02, 03 | 04 |
| `dengesiz` | 05, 06, 07 | 08 |
| `uc_hasarli` | 09, 10, 11 | 12 |
| `gevsek` | 13, 14, 15 | 16 |

Toplam **16 pervane** (aynı model; birkaç yedekle ~20 adet alın).

**Test pervaneleri (04, 08, 12, 16) eğitimde hiçbir şekilde kullanılmaz.** Bu ayrım kayıttan
önce yapılır ve sonradan değiştirilmez. Jürinin değerlendireceği `test-seti/` bu pervanelerin
kayıtlarından oluşur.

## 3. Düzenek

- **Motor ve sürücü:** motor + ESC + servo tester, sabit bir tezgâha ya da ağır bir plakaya
  vidalı. Kafes kapalı.
- **Kamera:** tripodda sabit, pervaneye 20–40 cm, pervane eksenine dik bakar. Mesafeyi ölçüp yazın
  ve tüm kayıtlarda aynı tutun.
- **Mikrofon:** pervane düzleminin arkasında, motora ~15–30 cm, kamerayla aynı tarafta. Mesafe ve
  açı her oturumda aynı olmalı; yerini bantla işaretleyin.
- **Arka plan:** mat siyah karton/kumaş.
- **Işık:** DC beslemeli LED (şebekeden çalışan lamba 100 Hz titreşir ve kamera FFT'sine sahte tepe
  koyar). İki ışık ayarı tanımlayın: `a` (önden), `b` (yandan ya da daha loş).
- **Marker:** motor plakasına küçük dama desenli çıkartma.
- **Devir ölçümü (zorunlu):** ya optik takometre ya da kayıttaki sesten hesaplanan devir.
  Kamera 120–240 fps ile pervanenin dönüş hızının altında örnekler; kamera FFT'sindeki tepe
  gerçek frekans değil katlanmış (alias) frekanstır. Gerçek devri bilmeden kamera özniteliklerini
  yorumlayamayız.

## 4. Devir seviyeleri

`--devir` için üç seviye: `dusuk`, `orta`, `yuksek`.

- Her seviyeyi servo tester'da bir **gaz yüzdesi** olarak sabitleyin (ör. %25 / %40 / %55) ve
  bu yüzdeleri tüm sınıflarda aynı kullanın. Yüzdeyi CSV'ye yazın.
- **Dört sınıfın hepsi üç seviyede de kaydedilir.** Hasarlı pervaneler sadece düşük devirde
  kaydedilirse model hasarı değil devri öğrenir. Bu yüzden `yuksek` seviyesini, hasarlı ve gevşek
  pervanelerle de güvenle çalışabilecek bir değerde tutun.
- Seçtiğiniz devrin dönüş frekansı (devir/60) kamera fps'inin tam katına çok yakın düşmesin.
  Örneğin 120 fps'te 7200 rpm (120 Hz) pervaneyi "donmuş" gösterir. İlk denemede sesten devri
  okuyup gerekirse gaz yüzdesini biraz kaydırın.

## 5. Kayıt planı

Her pervane için: **3 devir × 2 ışık × 2 oturum = 12 kayıt**, her biri **60 sn**.

| | Kayıt sayısı | Süre |
|---|---|---|
| Sınıf başına (4 pervane) | 48 | 48 dk |
| Toplam (4 sınıf) | 192 | 3,2 saat ham kayıt |

120 fps'te 60 sn = 7200 kare; `ozellik.pencereler()` (64 kare, 32 adım) ile kayıt başına
~224 pencere çıkar. Eğitim pervanelerinden sınıf başına ~8000 pencere elde edilir.

**Oturum:** aynı gün içinde, düzenek sökülmeden yapılan kayıtlar. İki oturum **farklı günlerde**
yapılır. Her oturumun başında kalibrasyon (`kalibrasyon.py`) tekrar edilir.

### Kayıt sırası (önemli)
- Sınıfları **karışık sırayla** kaydedin; önce bütün sağlamları, sonra bütün dengesizleri
  kaydetmeyin. Aksi halde gün içindeki ışık, sıcaklık, pil gerilimi değişimi sınıfla karışır
  ve model bunu öğrenir. Her oturumun başında pervane sırasını rastgele belirleyin (zar, kâğıt
  çekme, `random.shuffle`).
- Her kayıttan önce pervaneyi **söküp yeniden takın**. Takma farkları tüm sınıflara eşit dağılsın.
- Bir pervaneyi taktıktan sonra üç devri peş peşe kaydedebilirsiniz; ışık değişimini de o anda yapın.

## 6. Kayıt komutu

Kart ve USB kamera ile:

```
python3 kaynak/kayit.py --sinif dengesiz --pervane 05 --devir orta --isik a --sure 60 --fps 120 --ses
```

Dosyalar `veri/ham/` altına `<sinif>_p<pervane>_<devir>_<isik>_<tarih>` adıyla yazılır
(`.mkv` video, `.csv` kare zaman damgaları, `.wav` ses).

Kart gelene kadar telefonla:

```
python3 kaynak/telefon_al.py VID_001.mp4 --sinif dengesiz --pervane 05 --devir orta --isik a --gercek-fps 240
```

Telefon verisi yalnızca yöntemi denemek ve ilk modeli kurmak içindir. Eğitim ve test verisinin
asıl kısmı kartın USB kamerası ve mikrofonuyla alınmalıdır.

## 7. Her kayıttan sonra

1. `kayit.py`'nin yazdığı **ölçülen fps** değerine bakın. Hedefin %90'ının altındaysa kaydı tekrarlayın.
2. `.wav` dosyasının boş olmadığını ve süresinin ~60 sn olduğunu kontrol edin.
3. Sesten devri okuyun (`ses.devir_tahmini`) ve CSV'ye `rpm_olculen` olarak yazın.
4. `kayit_listesi.csv`'ye satırı ekleyin.
5. Kayıt sırasında konuşma, kapı sesi, telefon bildirimi gibi bir şey olduysa `notlar`'a yazın.
   Kayıtlarda insan sesi bulunmamalı; repo açık kaynak olacak.

## 8. Meta veri: `veri/kayit_listesi.csv`

Her kayıt bir satırdır. Sütunlar:

| Sütun | Açıklama |
|---|---|
| `dosya` | `kayit.py`'nin verdiği ad (uzantısız) |
| `sinif` | `saglam` / `dengesiz` / `uc_hasarli` / `gevsek` |
| `alt_sinif` | Bölüm 1'deki alt etiket |
| `pervane` | 01–16 |
| `ayrim` | `egitim` ya da `test` (pervane numarasından belirlenir, Bölüm 2) |
| `oturum` | 1, 2, ... |
| `tarih` | YYYY-AA-GG |
| `devir` | `dusuk` / `orta` / `yuksek` |
| `gaz_yuzde` | servo tester ayarı |
| `rpm_olculen` | takometre ya da sesten |
| `isik` | `a` / `b` |
| `fps_hedef`, `fps_olculen` | |
| `cozunurluk` | ör. `320x240` |
| `kamera_mesafe_cm`, `mikrofon_mesafe_cm` | |
| `bant_kutle_g` | yalnız `dengesiz` |
| `kesik_mm` | yalnız `uc_hasarli` (kesilen uzunluk) |
| `gevsek_vida` | yalnız `gevsek` (ör. `1x1tur`) |
| `kaynak` | `kart` ya da `telefon` |
| `notlar` | serbest metin |

## 9. Eğitim / test ayrımı

- Ayrım **pervane bazında** yapılır: test pervaneleri (04, 08, 12, 16) yalnızca testte.
- Doğrulama (validation) da pervane bazında: eğitim pervanelerinden biri dışarıda bırakılarak
  çapraz doğrulama (leave-one-propeller-out).
- Aynı kaydın pencereleri asla hem eğitime hem teste düşmez. Rastgele pencere karıştırma ile yapılan
  bölme doğruluğu yapay olarak yükseltir; literatürdeki %96'lık sonuçların bir kısmı bu yüzden iyimserdir.
- Jüriye raporlanacak sayı: test pervanelerinde **makro F1** ve karışıklık matrisi.
  Makro F1 seçilmesinin nedeni dört sınıfa eşit ağırlık vermesidir; tek bir sınıfı ıskalayan model
  yüksek doğrulukla gizlenemez.

## 10. Jüri test seti (`test-seti/`)

Şartnameye göre test verisi repoda olmalı. Dosya boyutlarını küçük tutmak için:
- Test pervanelerinin kayıtlarından her sınıf × devir için birkaç **10 sn'lik kesit** alın.
- Her dosya GitHub'ın 100 MB sınırının çok altında kalmalı (320x240 gri FFV1, 10 sn, 120 fps
  yaklaşık birkaç on MB). Gerekirse kesit süresini kısaltın.
- Etiketler `test-seti/etiketler.csv` dosyasında; `degerlendir.sh` bu dosyayı okuyup
  `sonuc.json` yazar.

## 11. Zaman çizelgesi (teslim: 20 Aralık 2026)

| Gün | İş |
|---|---|
| 1 | Pervaneleri numaralandır, hasarları oluştur, ölçüleri yaz. Düzeneği kur, devir seviyelerini belirle, deneme kaydı al. |
| 2 | Oturum 1: 96 kayıt (~3 saat, söküp takma dahil) |
| 3 | Kayıtları kontrol et, ilk özellik çıkarımı ve ilk model |
| 4 | Oturum 2: 96 kayıt, farklı gün |
| 5 | Test seti kesitleri, tam eğitim |

## 12. Güvenlik

- Hasarlı pervaneleri kafes kapalıyken çalıştırın; koruyucu gözlük takın.
- Pervanenin dönme düzleminde durmayın.
- Gevşek montaj kayıtlarında vidayı en fazla 1 tur gevşetin. Her kayıttan önce vidanın hâlâ
  yuvasında olduğunu kontrol edin. Titreşim kontrolsüz büyürse gazı hemen kesin.
- Kesik pervanede çatlak varsa kullanmayın; yenisini kesin.
