"""Mikrofonsuz test: yapay motor sesiyle ses.py ciktisini kontrol eder.  python3 kaynak/ses_test.py"""
import sys, os, numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
import ses
sr, sure, f_rot = 44100, 0.5, 120.0  # 7200 rpm
t = np.arange(int(sr*sure))/sr
rng = np.random.default_rng(1)
def uret(h1, h3, gurultu):
    x = 1.0*np.sin(2*np.pi*2*f_rot*t) + 0.4*np.sin(2*np.pi*4*f_rot*t) + 0.2*np.sin(2*np.pi*6*f_rot*t)
    x += h1*np.sin(2*np.pi*f_rot*t+0.3) + h3*np.sin(2*np.pi*3*f_rot*t)
    x += 0.15*np.sin(2*np.pi*14*f_rot*t)  # motor elektrik tonu
    return (x + gurultu*rng.normal(size=len(t))).astype(np.float32)*0.2
ad = ses.ozellik_adlari()
for isim, h1, h3, gr in [("saglam",.03,.02,.05),("dengesiz",.6,.03,.05),("uc_hasarli",.25,.35,.25)]:
    x = uret(h1,h3,gr)
    v = dict(zip(ad, ses.ses_ozellikleri(x, sr)))
    M = ses.log_mel(x, sr)
    print(f"{isim:11s} rpm={v['f_rot_khz']*60000:6.0f} h1={v['h1_oran']:.3f} h3={v['h3_oran']:.3f} tek/cift={v['tek_cift']:.3f} duzluk={v['duzluk']:.4f} mel{M.shape}")
