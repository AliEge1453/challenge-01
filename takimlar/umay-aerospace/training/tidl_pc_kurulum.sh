#!/usr/bin/env bash
# PervaneGöz: TIDL derlemesini x86 Ubuntu 22.04 bilgisayarda tek komutla yapar.
#
# Kullanım (takım klasöründen):
#   bash training/tidl_pc_kurulum.sh
#
# İsteğe bağlı ortam değişkenleri:
#   ARACLAR_DIZINI   TI araçlarının kurulacağı yer        (varsayılan: ~/ti-araclar)
#   TIDL_ETIKET      edgeai-tidl-tools sürüm etiketi       (varsayılan: 11_00_06_00, organizatörün önerdiği)
#   KALIBRASYON      kalibrasyon verisi <kok>/<sinif>/*.wav (varsayılan: training/kalibrasyon)
#
# Yaptıkları:
#   1. Bilgisayarı denetler (x86_64, Ubuntu 22.04, Python 3.10, venv)
#   2. Ayrı bir Python sanal ortamı açar (sistem paketlerine dokunmaz)
#   3. TI edgeai-tidl-tools'u indirir, SDK 11.0 sürümüne geçer, SOC=am67a ile kurar
#   4. Kalibrasyon verisini hazırlar (EĞİTİM verisi; test-seti/ asla kullanılmaz)
#   5. model/pervanegoz_ses.onnx'i derler -> model/tidl/
#   6. Derlenmiş modeli bilgisayarda TIDL benzetimiyle test-seti/ üzerinde dener
#
# Tüm çıktı ~/ti-araclar/kurulum.log dosyasına da yazılır. Hata olursa bu dosyayı gönderin.
# NOT: Bu betik henüz gerçek bir bilgisayarda denenmedi. TI'nin setup.sh'ı sürüme göre farklı
# davranabilir; betik bu yüzden her adımın sonucunu ayrıca denetler.
set -eo pipefail

TAKIM_DIZINI="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
ARACLAR_DIZINI="${ARACLAR_DIZINI:-$HOME/ti-araclar}"
mkdir -p "$ARACLAR_DIZINI"
LOG="$ARACLAR_DIZINI/kurulum.log"
exec > >(tee -a "$LOG") 2>&1

adim() { echo; echo "==================== $* ===================="; }
dur()  { echo; echo "HATA: $*"; echo "Ayrıntı: $LOG"; exit 1; }

echo "Başlangıç: $(date)"
echo "Takım klasörü: $TAKIM_DIZINI"
echo "Araçlar: $ARACLAR_DIZINI"

# ---------------------------------------------------------------------------------------------
adim "1/6 Bilgisayar denetimi"
[ "$(uname -m)" = "x86_64" ] || dur "Bu bilgisayar x86_64 değil ($(uname -m)). TIDL araçları yalnızca x86_64'te çalışır."
SURUM="$(. /etc/os-release && echo "${VERSION_ID:-?}")"
echo "Ubuntu sürümü: $SURUM"
if [ "$SURUM" != "22.04" ]; then
    echo "UYARI: TIDL araçları SDK 11.0 için Ubuntu 22.04'te denenmiştir; bu bilgisayar $SURUM."
    echo "       Devam ediliyor; kurulum başarısız olursa Docker içinde 22.04 kullanmak gerekebilir."
fi
command -v python3 >/dev/null || dur "python3 yok: sudo apt install python3"
command -v git >/dev/null     || dur "git yok: sudo apt install git"
echo "Python: $(python3 --version)"
python3 -c "import venv, ensurepip" 2>/dev/null || dur "python3-venv yok: sudo apt install python3-venv"
[ -f "$TAKIM_DIZINI/model/pervanegoz_ses.onnx" ] || dur "model/pervanegoz_ses.onnx bulunamadı"
BOS_GB=$(df -BG --output=avail "$ARACLAR_DIZINI" | tail -1 | tr -dc '0-9')
echo "Boş disk: ${BOS_GB} GB"
[ "${BOS_GB:-0}" -ge 10 ] || echo "UYARI: 10 GB'tan az boş yer var; kurulum yarıda kalabilir."

# ---------------------------------------------------------------------------------------------
adim "2/6 Python sanal ortamı"
VENV="$ARACLAR_DIZINI/venv"
if [ ! -d "$VENV" ]; then
    python3 -m venv "$VENV"
fi
# shellcheck disable=SC1091
source "$VENV/bin/activate"
python3 -m pip install --upgrade pip >/dev/null
echo "Sanal ortam: $VENV ($(python3 --version))"

# ---------------------------------------------------------------------------------------------
adim "3/6 TI edgeai-tidl-tools"
cd "$ARACLAR_DIZINI"
TI_DEPO=https://github.com/TexasInstruments/edgeai-tidl-tools.git
# Organizatörün önerdiği sürüm (forum, konu 984, 1 Aralık 2026: "edgeai-tidl-tools 11_00_06_00 ile
# derleyip çalışabilirsiniz"). Derlenmiş dosyalar sürüme bağlıdır; kartla aynı sürüm kullanılmalı.
TIDL_ETIKET="${TIDL_ETIKET:-11_00_06_00}"
if [ -d edgeai-tidl-tools ] && ! git -C edgeai-tidl-tools describe --tags --exact-match 2>/dev/null | grep -qx "$TIDL_ETIKET"; then
    dur "$ARACLAR_DIZINI/edgeai-tidl-tools başka bir sürümde; silin ya da ARACLAR_DIZINI ile ayrı klasör verin."
fi
echo "Sürüm etiketi: $TIDL_ETIKET"
if [ ! -d edgeai-tidl-tools ]; then
    # Yalnızca seçilen sürüm indirilir (tüm geçmiş yüzlerce MB).
    git clone --quiet --depth 1 --branch "$TIDL_ETIKET" "$TI_DEPO"
fi
cd edgeai-tidl-tools

# TI'nin indirme sunucusu (software-dl.ti.com) bazı kurum ağlarında engelli (Akamai "Access Denied").
# (curl'ün HEAD isteğine 403 döner; TI'nin setup.sh'ı gibi wget kullanılır.)
command -v wget >/dev/null || dur "wget yok: sudo apt install wget"
if ! wget -q --spider --timeout=30 "https://software-dl.ti.com/jacinto7/esd/tidl-tools/$TIDL_ETIKET/TIDL_TOOLS/AM67A/tidl_tools.tar.gz" >/dev/null; then
    dur "software-dl.ti.com erişilemiyor (ağ engeli ya da sertifika denetimi). Başka bir ağdan (ör. telefon hotspot) tekrar çalıştırın."
fi

export SOC=am67a
# setup.sh araçları tools/AM67A/tidl_tools altına kurar.
if [ ! -d tools/AM67A/tidl_tools ] && [ ! -d tidl_tools ]; then
    echo "setup.sh çalışıyor (birkaç dakika sürebilir)..."
    # Derleme için yalnızca numpy + onnxruntime-tidl gerekir: TI'nin requirements_pc.txt'i (torch, timm,
    # gluoncv...) ve C++ örnek bağımlılıkları atlanır. numpy<2: onnxruntime-tidl 1.15 numpy 1.x ile derli.
    python3 -m pip install "numpy==1.23.0" "protobuf==3.20.3" "onnx==1.14.0" pyyaml pybind11
    # Ayrı bir bash'te çalıştırılır: setup.sh içindeki bir 'exit' bu betiği kapatmasın.
    set +e
    bash ./setup.sh --skip_x86_python_install --skip_cpp_deps --skip_arm_gcc_download --skip_model_optimizer
    KURULUM_KODU=$?
    set -e
    echo "setup.sh çıkış kodu: $KURULUM_KODU"
else
    echo "tidl_tools zaten var, setup.sh atlanıyor (yeniden kurmak için klasörü silin)."
fi

TIDL_TOOLS_PATH="$(pwd)/tidl_tools"
if [ ! -d "$TIDL_TOOLS_PATH" ]; then
    BULUNAN="$(find . -maxdepth 3 -type d -name tidl_tools | head -1)"
    [ -n "$BULUNAN" ] || dur "tidl_tools klasörü oluşmadı; setup.sh çıktısına bakın."
    TIDL_TOOLS_PATH="$(cd "$BULUNAN" && pwd)"
fi
export TIDL_TOOLS_PATH
export LD_LIBRARY_PATH="$TIDL_TOOLS_PATH:${LD_LIBRARY_PATH:-}"
echo "TIDL_TOOLS_PATH=$TIDL_TOOLS_PATH"

python3 - <<'PY' || dur "onnxruntime TIDLCompilationProvider içermiyor; setup.sh onnxruntime-tidl paketini kurmamış."
import onnxruntime as ort
s = ort.get_available_providers()
print("onnxruntime", ort.__version__, s)
assert "TIDLCompilationProvider" in s
PY

# ---------------------------------------------------------------------------------------------
adim "4/6 Kalibrasyon verisi"
cd "$TAKIM_DIZINI"
python3 -c "import numpy" 2>/dev/null || python3 -m pip install numpy
# Varsayılan: repodaki training/kalibrasyon/ (KAIST drone A ve B eğitim bölümünden 64 klip, CC BY 4.0).
KALIBRASYON="${KALIBRASYON:-$TAKIM_DIZINI/training/kalibrasyon}"
while read -r s; do
    [ -z "$s" ] && continue
    [ -d "$KALIBRASYON/$s" ] || dur "$KALIBRASYON/$s klasörü yok (beklenen: <kok>/<sinif>/*.wav)"
done < model/siniflar.txt
case "$(cd "$KALIBRASYON" && pwd)" in
    "$TAKIM_DIZINI/test-seti"*) dur "Kalibrasyon için test-seti/ kullanılamaz; eğitim verisini verin." ;;
esac
echo "Kalibrasyon: $KALIBRASYON"

# ---------------------------------------------------------------------------------------------
adim "5/6 Derleme"
python3 training/tidl_derle.py --kalibrasyon "$KALIBRASYON"
[ -n "$(ls -A model/tidl 2>/dev/null)" ] || dur "model/tidl/ boş kaldı; derleme çıktısına bakın."
du -sh model/tidl

# ---------------------------------------------------------------------------------------------
adim "6/6 Bilgisayarda TIDL benzetimiyle deneme"
# PC'deki onnxruntime-tidl, TIDLExecutionProvider'ı benzetimle çalıştırır: INT8 doğruluğu kartla
# aynı olmalı, süreler ise kartı temsil etmez.
set +e
TEST_SETI=test-seti CIKTI_DIZINI="$ARACLAR_DIZINI/deneme_tidl" python3 src/degerlendir.py \
    --test-seti test-seti --cikti "$ARACLAR_DIZINI/deneme_tidl"
BENZETIM_KODU=$?
PERVANEGOZ_CPU=1 python3 src/degerlendir.py --test-seti test-seti --cikti "$ARACLAR_DIZINI/deneme_cpu" >/dev/null
set -e
if [ $BENZETIM_KODU -eq 0 ]; then
    echo
    echo "Makro F1  TIDL benzetimi: $(grep metrik_degeri "$ARACLAR_DIZINI/deneme_tidl/sonuc.json")"
    echo "Makro F1  yalnız CPU    : $(grep metrik_degeri "$ARACLAR_DIZINI/deneme_cpu/sonuc.json")"
else
    echo "UYARI: benzetim denemesi başarısız oldu; derleme yine de tamamlandı. Kartta deneyin."
fi

echo
echo "BİTTİ. Sırada:"
echo "  cd $TAKIM_DIZINI"
echo "  git add model/tidl && git commit -m 'TIDL derlemesi ($TIDL_ETIKET, am67a)' && git push"
echo "Ardından kartta: git pull ve docs/KART_KOMUTLARI.md bölüm 4c."
echo "Log: $LOG"
