# test-seti/

Jürinin modeli test etmesi için 500 ses örneği: 250 `saglam`, 250 `pervane_hasarli`.

| Kaynak | Örnek | Ne |
|---|---|---|
| KAIST drone C | 484 klip (0,5 sn) | 242 sağlam (N), 242 pervane kesiği (PC1–PC4); 6 uçuş yönü |
| Mendeley BLDC motor M2 | 16 kayıt (~10 sn) | 8 sağlam (Healthy), 8 pervane arızalı (Propeller); farklı devirler |

## Kaynaklar ve lisans

Bu klasördeki ses dosyaları repodaki kodun lisansına değil, **CC BY 4.0** lisansına tabidir
(<https://creativecommons.org/licenses/by/4.0/>).

- W. Yi, J.-W. Choi, J.-W. Lee, "Sound-based drone fault classification using multi-task learning",
  Zenodo, 2023, <https://doi.org/10.5281/zenodo.7779574>. Değişiklikler: 24 bit PCM → 16 bit PCM,
  yeniden adlandırma, alt küme seçimi.
- R. S. Prieto Estacio, "Brushless DC Motor sound dataset for PdM", Mendeley Data, V1, 2023,
  <https://doi.org/10.17632/j4yr5fmhv4.1>. Değişiklikler: stereo → mono (kanal ortalaması), yeniden
  adlandırma; yalnızca motor M2.

Seçim `training/test_seti_kur.py --adet 242` ile yapıldı (tohum 0). Her dosyanın özgün adı ve özellikleri
(kaynak, yön ya da motor, arıza kodu, arka plan gürültüsü, SNR) `kaynaklar.csv`'dedir.

## Eğitimden ayrılması

- KAIST: model yalnızca drone A ve B ile eğitildi; drone C eğitimde, doğrulamada ve TIDL
  kalibrasyonunda hiç kullanılmadı. `N` → `saglam`; `PC1`–`PC4` → `pervane_hasarli`. Sağlam klipler 6 uçuş
  yönüne, hasarlı klipler 4 kesik düzeyi × 6 yöne eşit paylı dağıtıldı. Klipler, yankısız odada kaydedilmiş
  drone sesinin kampüs gürültüsüyle 10–15 dB SNR'de karıştırılmasıyla oluşturulmuştur (veri seti böyle
  yayımlanmıştır).
- BLDC: model motor M1 ve M3 ile eğitildi; motor M2 eğitimde ve doğrulamada hiç kullanılmadı.
  Dosya adındaki sayı (1400–2000) veri setindeki dosya adıdır; birimi veri setinde açıklanmamıştır
  (büyük olasılıkla motor sürücü ayarı).
- Kayıtlarda insan sesi ya da kişisel veri bulunmaz.

## Biçim

Görev bir **sınıflandırma** görevidir ama girdiler görüntü değil ses kaydıdır. Bu yüzden
[Test Seti Biçimleri](https://docs.t3gemstone.org/tr/competitions/t3-gemstone-challenge/edge-ai/test-set-formats)
sayfasındaki sınıflandırma biçimi, `goruntuler/` yerine `ornekler/` kullanılarak uyarlanmıştır:

```
test-seti/
├── siniflar.txt          saglam, pervane_hasarli (modelin sınıf sırası)
├── kaynaklar.csv         her dosyanın özgün adı ve özellikleri
└── ornekler/
    ├── saglam/           kaist_c_<yon>_n_<no>.wav, bldc_m2_healthy_<no>.wav
    └── pervane_hasarli/  kaist_c_<yon>_pc<duzey>_<no>.wav, bldc_m2_propeller_<no>.wav
```

- Her `.wav`: 16 bit PCM, mono, 16 kHz.
- Etiket, dosyanın bulunduğu sınıf klasörüdür. Bir kaydın kararı, 0,5 sn'lik pencerelerin
  olasılıklarının ortalamasıdır.
- `sonuc.json` içinde `ek_metrikler.makro_F1_kaist` ve `makro_F1_bldc` kaynak bazlı sonuçları verir.
