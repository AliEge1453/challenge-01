#!/usr/bin/env bash
# PervaneGöz değerlendirme betiği. olcum/calistir.py bu dosyayı takım klasöründe çalıştırır
# (ayrıntılar: olcum/README.md). İnternet bağlantısı olmadan çalışır.
#
# Tanımlı ortam değişkenleri:
#   TAKIM_DIZINI   takım klasörünün çalışma kopyası (betik bu klasörde başlar)
#   TEST_SETI      test-seti/ klasörünün yolu
#   CIKTI_DIZINI   sonuçların yazılacağı klasör
#
# Modeli test-seti/ornekler/<sinif>/*.wav kayıtlarıyla çalıştırır ve $CIKTI_DIZINI/sonuc.json yazar
# (metrik: makro F1). Ayrıca tahminler.csv ve bilgi.json (karışıklık matrisi, kullanılan sağlayıcı) yazar.
set -euo pipefail

cd "${TAKIM_DIZINI:-$(dirname "$0")}"
python3 src/degerlendir.py --test-seti "${TEST_SETI:-test-seti}" --cikti "${CIKTI_DIZINI:-cikti}"
