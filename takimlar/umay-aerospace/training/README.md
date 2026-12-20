# training/

Eğitim bilgisayarda, CPU üzerinde yapılır (PyTorch). Bağımlılıklar: `requirements-egitim.txt`.
Eğitim verisi bu klasörde değildir (ayrıntılar ana README'nin "Model" başlığında).

| Betik | Ne yapar |
|---|---|
| `ses_on_egitim.py` | TII drone ses verisiyle log-mel CNN ön eğitimi; çıktılar `on_egitim/` |
| `ince_ayar_ses.py` | Ön eğitimli CNN'i kendi 4 sınıfımıza ince ayar yapar; `model/pervanegoz_ses.onnx` ve `model/siniflar.txt` yazar |
| `sentetik_veri.py` | **Geçici.** Gerçek kayıtlar gelene kadar 4 sınıf için yapay pervane sesi üretir |
| `ses_dene.py` | Ön eğitim modelini tek bir `.wav` üzerinde dener |
| `sentetik_test.py`, `ses_test.py` | Kamerasız / mikrofonsuz öznitelik testleri |

## Görev A: sağlam / pervane hasarlı (yalnızca açık veri)

| Betik | Ne yapar |
|---|---|
| `ses_veri_hazirla.py` | TII, KAIST v1 (`train/mic1`) ve varsa Mendeley BLDC'den 0,5 sn'lik pencere önbelleği kurar; eğitim/doğrulama/test bölmesini kayıt, drone ve motor bazında sabitler (`bolme.json`) |
| `ses_gorev_a_egit.py` | Önbellekten 2 sınıflı CNN'i sıfırdan eğitir; kaynak bazlı test ve çapraz kaynak deneyleri; `gorev_a/sonuc.json` ve `gorev_a/pervanegoz_ses_gorev_a.onnx` (teslim edilen `model/pervanegoz_ses.onnx` bunun kopyasıdır) |
| `test_seti_kur.py` | KAIST drone C'den (`--adet 242` ile 484 klip) ve BLDC motor M2'den (16 kayıt) `test-seti/`, eğitim bölümünden `kalibrasyon/` (68 dosya, TIDL için) kurar |

Model girdisi `src/ses_girdi.py` içinde: 16 kHz, 0,5 sn pencere, log-mel 64×64×3 (n_fft 2048, atlama 96).
Bölme: KAIST testi görülmemiş drone C, doğrulama A ve B'nin "CC" yönü; TII testi kırık konumu 1000, 1100, 1110
(+ 4_broken cw_f8) ve normal kayıtların ~%20'si.

İndirilen veriyi okuyan betikleri `-I` ile, veri klasörünün dışından çalıştırın:

```bash
python -I training/ses_veri_hazirla.py --tii <TII .../Dataset> --kaist <drone_X.tar klasoru> \
    --bldc <Mendeley BLDC klasoru> --cikti <onbellek>
python -I training/ses_gorev_a_egit.py --onbellek <onbellek> --cikti training/gorev_a
```

Sonuçlar (17 Aralık 2026, 12 epok, pencere bazlı makro F1):

| Deney | TII testi | KAIST drone C (görülmemiş drone) | BLDC motor M2 (görülmemiş motor) |
|---|---|---|---|
| TII + KAIST + BLDC (teslim edilen model, `gorev_a/ana.pt`) | 0,999 | 0,753 (AUC 0,832) | 0,763 |
| TII + KAIST (`gorev_a/ana_bldcsiz.pt`) | 1,000 (kayıt bazlı 1,000) | 0,732 (AUC 0,859) | 0,496 |
| Yalnızca TII | 1,000 | 0,385 (her şeyi "hasarlı" diyor) | – |
| Yalnızca KAIST | 0,459 (sağlamların %95'i "hasarlı") | 0,761 (AUC 0,839) | – |

Kaynak içinde ayrım kolay, kaynaklar ve dronelar arası geçiş zayıf. Ayrıntı: `gorev_a/sonuc.json`
(teslim edilen model) ve `gorev_a/sonuc_bldcsiz_capraz.json` (BLDC'siz ve çapraz kaynak deneyleri).
BLDC için önbellek `--bldc <Mendeley BLDC zip'inin klasoru>` ile kurulur; test seti
`test_seti_kur.py --bldc <zip>` ile.

## Eski akış (kendi kayıtlarla ince ayar, iptal)

```bash
python training/ses_on_egitim.py --veri <TII .../Dataset> --onbellek ../veri/onbellek --cikti training/on_egitim
python training/ince_ayar_ses.py --veri <kendi kayitlarimiz: <kok>/<sinif>/*.wav>
```
