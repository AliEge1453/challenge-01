# training/kalibrasyon/

TIDL INT8 nicemlemesinin kalibrasyonu için 68 ses dosyası (`training/tidl_derle.py` varsayılanı):
KAIST drone A ve B'nin **eğitim** bölümünden 64 klip (doğrulama yönü "CC" ve test drone'u C hariç) ve
Mendeley BLDC motor M1'den 4 kayıt (2 Healthy, 2 Propeller; M1 eğitim bölümündedir). `test-seti/` ile
ortak dosya yoktur. Özgün dosya adları `kaynaklar.csv`'de.

Mendeley BLDC: R. S. Prieto Estacio, "Brushless DC Motor sound dataset for PdM", Mendeley Data, V1, 2023,
<https://doi.org/10.17632/j4yr5fmhv4.1>, CC BY 4.0; değişiklik: stereo → mono, yeniden adlandırma.

Kaynak: W. Yi, J.-W. Choi, J.-W. Lee, "Sound-based drone fault classification using multi-task learning",
Zenodo, 2023, <https://doi.org/10.5281/zenodo.7779574>. Lisans: CC BY 4.0
(<https://creativecommons.org/licenses/by/4.0/>). Değişiklikler: 24 bit → 16 bit PCM, yeniden adlandırma,
alt küme seçimi (`training/test_seti_kur.py`, tohum 0).
