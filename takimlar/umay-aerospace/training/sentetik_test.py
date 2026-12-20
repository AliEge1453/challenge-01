"""Kamerasiz test: yapay pervane videosu uretip ozellik.py ciktisini kontrol eder.

    python3 kaynak/sentetik_test.py

Beklenen: dengesizde marker_dx_rms saglamin ~10 kati, uc hasarlida dis halka daha soluk.
"""
import sys, numpy as np, cv2
import os; sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
import ozellik as oz

FPS, T, S = 120, 64, 4
def video(denge_genlik, uc_kisa, f_rot=33.3, seed=0):
    rng = np.random.default_rng(seed)
    out = []
    for i in range(T):
        t = i / FPS
        ox = denge_genlik * np.sin(2*np.pi*f_rot*t); oy = 0.5*denge_genlik*np.cos(2*np.pi*f_rot*t)
        img = np.full((240*S, 320*S), 20, np.uint8)
        cx, cy = (160+ox)*S, (120+oy)*S
        # marker: dama 16x16 at (250,180)
        for a in range(4):
            for b in range(4):
                if (a+b)%2==0:
                    x0, y0 = (250+ox+a*4)*S, (180+oy+b*4)*S
                    cv2.rectangle(img, (int(x0), int(y0)), (int(x0+4*S), int(y0+4*S)), 230, -1)
        ang = 2*np.pi*f_rot*t
        for k, L in enumerate([80, 80 - uc_kisa]):
            a = ang + k*np.pi
            p2 = (int(cx + L*S*np.cos(a)), int(cy + L*S*np.sin(a)))
            cv2.line(img, (int(cx), int(cy)), p2, 200, 6*S)
        cv2.circle(img, (int(cx), int(cy)), 8*S, 150, -1)
        small = cv2.resize(img, (320, 240), interpolation=cv2.INTER_AREA).astype(np.float32)
        small += rng.normal(0, 2, small.shape)
        out.append(np.clip(small, 0, 255).astype(np.uint8))
    return np.stack(out)

roi = {"disk": [70, 30, 180, 180], "marker": [244, 174, 28, 28], "parlaklik": [225, 112, 12, 16]}
adlar = oz.ozellik_adlari()
print("ozellik sayisi", len(adlar))
for ad, dg, uk in [("saglam", 0.1, 0), ("dengesiz", 1.5, 0), ("uc_hasarli", 0.1, 20)]:
    v = video(dg, uk)
    A = oz.disk_izi(v, roi["disk"])
    B = oz.spektral_ozellikler(v, FPS, roi)
    d = dict(zip(adlar, B))
    dx, dy = oz.marker_kaymasi(v, roi["marker"])
    # dis halka ortalama parlakligi (yaricap 70-80 px)
    yy, xx = np.mgrid[:224, :224]; r = np.hypot(xx-112, yy-112)*180/224
    halka = A[..., 0][(r > 70) & (r < 78)].mean()
    print(f"{ad:11s} A{A.shape} dis_halka={halka:6.1f} dx_rms={d['marker_dx_rms']:.3f} "
          f"dx_tepe={d['marker_dx_tepe1_f']*FPS/2:5.1f}Hz p_tepe={d['parlaklik_tepe1_f']*FPS/2:5.1f}Hz dx_pp={dx.max()-dx.min():.2f}")
    cv2.imwrite(f"disk_izi_{ad}.png", A)
