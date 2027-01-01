"""
C5-P1 ② SGL のぼけ方を書き、64×64 の架空の惑星をぼかす(戻すのは次の段階)

光の点から距離 ρ だけ離れた所で、口径 d の望遠鏡が受ける光(中心を1とする):

    ρ <= d/2 :  μ = (2/π) E(k²)                          k = 2ρ/d
    ρ >  d/2 :  μ = (2/π) [E(k²) - (1-k²) K(k²)] / k     k = d/(2ρ)
    遠く     :  μ → d/(4ρ)

K, E は第1種・第2種の完全楕円積分。元になるのは、SGL の像の明るさが(細かい縞をならすと)
1/ρ で薄れること。それを望遠鏡の丸い口で平均したものが μ になる。

実行:  .venv/bin/python phase1/sgl_blur.py
出力:  figures/phase1_sgl_blur_ja.png(日本語)、figures/phase1_sgl_blur_en.png(英語)
"""

import os

import matplotlib.pyplot as plt
import numpy as np
from scipy.ndimage import gaussian_filter
from scipy.signal import fftconvolve
from scipy.special import ellipe, ellipk

plt.rcParams["font.family"] = "Hiragino Sans"
plt.rcParams["axes.unicode_minus"] = False

# ============================================================
# 条件(図にもそのまま書く)
# ============================================================

APERTURE = 1.0          # 望遠鏡の口径 d (m)
IMAGE_DIAMETER = 1340.0  # 惑星の像の直径 (m)。30pc 先の地球を 650AU で見たとき
N = 64                  # 画素数(1辺)。惑星の直径がちょうど 64 画素
PIXEL = IMAGE_DIAMETER / N   # 画素の間隔 (m)
GAUSS_SIGMA = 1.0       # 比べるガウスのぼかしの幅(画素)。①と同じ
SEED = 3                # 架空の惑星の模様の種

FIG_PATH = os.path.join(os.path.dirname(__file__), "..", "figures", "phase1_sgl_blur_{lang}.png")


# ============================================================
# 1. SGL のぼけ方
# ============================================================

def sgl_psf(rho, d):
    """
    光の点から rho (m) 離れた所で、口径 d (m) の望遠鏡が受ける光。中心を1とする。
    """
    rho = np.asarray(rho, dtype=float)
    inside = rho <= d / 2
    # 内側は k = 2ρ/d、外側は k = d/(2ρ)。どちらも 0〜1 に収まる
    k = np.where(inside, 2 * rho / d, d / (2 * np.maximum(rho, d / 2)))
    m = k ** 2
    near = ellipe(m)
    with np.errstate(divide="ignore", invalid="ignore"):
        far = (ellipe(m) - (1 - m) * ellipk(m)) / k
    return 2 / np.pi * np.where(inside, near, far)


# ============================================================
# 確かめ
# ============================================================

def psf_by_integration(rho, d, n=4000):
    """
    式を使わず、1/(光の点からの距離) を望遠鏡の丸い口の上で直接平均する(答え合わせ用)。
    光の点を中心に角度で刻むと、各方向の寄与は「口を横切る長さ」になる。
    """
    a = d / 2
    if rho < a:
        t = (np.arange(n) + 0.5) * 2 * np.pi / n
        length = -rho * np.cos(t) + np.sqrt(a**2 - (rho * np.sin(t)) ** 2)
        total = length.sum() * 2 * np.pi / n
    else:
        # 口が見える角度の範囲だけを刻む。sin(t) = (a/ρ) sin(u) と置いて端をなめらかにする
        u = (np.arange(n) + 0.5) * np.pi / n - np.pi / 2
        s = a / rho
        length = 2 * a * np.cos(u)
        total = (length * s * np.cos(u) / np.sqrt(1 - (s * np.sin(u)) ** 2)).sum() * np.pi / n
    return total / (2 * np.pi * a)   # 中心(ρ=0)の値で割る


def check_psf(d):
    """
    確かめ1: 式が、直接の平均と一致する
    確かめ2: 遠く(ρ >= 10d)で d/(4ρ) に 0.1% 以内で一致する
    """
    rhos = np.array([0, 0.2, 0.45, 0.55, 1, 3, 10, 100]) * d
    diff = max(abs(float(sgl_psf(r, d)) - psf_by_integration(r, d)) for r in rhos)
    ok1 = diff < 1e-5
    print(f"確かめ1 直接の平均と比べる: 最大の差 {diff:.1e}  {'OK' if ok1 else 'NG'}")

    print("確かめ2 遠くで d/(4ρ) になるか")
    for r in np.array([1, 2, 5, 10, 100, 1000]) * d:
        v, approx = float(sgl_psf(r, d)), d / (4 * r)
        print(f"  ρ = {r:>6.0f} m   式 {v:.6f}   d/(4ρ) {approx:.6f}   ずれ {v / approx - 1:+.3%}")
    far = np.geomspace(10, 1000, 200) * d
    worst = np.abs(sgl_psf(far, d) / (d / (4 * far)) - 1).max()
    ok2 = worst < 1e-3
    print(f"  ρ >= 10d での最大のずれ {worst:.3%}  {'OK' if ok2 else 'NG'}")
    return ok1 and ok2


# ============================================================
# 2. 架空の惑星
# ============================================================

def make_planet(n, seed):
    """
    海(0.3)、大陸(1.0)、雲(1.5)の架空の惑星。円の外は宇宙(0)。
    """
    rng = np.random.default_rng(seed)
    noise = lambda s: (lambda g: (g - g.mean()) / g.std())(gaussian_filter(rng.normal(size=(n, n)), s))
    planet = np.full((n, n), 0.3)
    planet[noise(6) > 0.3] = 1.0
    planet[noise((1.5, 5)) > 1.4] = 1.5
    c = np.arange(n) - (n - 1) / 2
    planet[np.hypot(*np.meshgrid(c, c)) > n / 2] = 0.0
    return planet


# ============================================================
# 3. ぼかす
# ============================================================

def make_kernel(n, pixel, d, center_cells=400):
    """
    「k 画素離れた画素1枚から、画素の中心に置いた望遠鏡へ届く光」の表。(2n-1)×(2n-1)

    画素は約21m四方で口径1mよりずっと大きいので、中心1点の値ではなく、画素の面積で足す。
    """
    def pixel_sum(dx, dy, cells):
        s = ((np.arange(cells) + 0.5) / cells - 0.5) * pixel
        gx, gy = np.meshgrid(dx + s, dy + s)
        return sgl_psf(np.hypot(gx, gy), d).mean() * pixel**2

    # 上下・左右で対称なので、4分の1だけ計算して折り返す
    quarter = np.array([[pixel_sum(i * pixel, j * pixel, 8) for i in range(n)] for j in range(n)])
    k = np.abs(np.arange(-(n - 1), n))
    kernel = quarter[np.ix_(k, k)]
    kernel[n - 1, n - 1] = pixel_sum(0, 0, center_cells)   # 真正面の画素は変化が急なので細かく刻む
    return kernel


# ============================================================
# 図
# ============================================================

TEXT = {
    "ja": {
        "titles": ["元の惑星", "①のぼかし(ガウス)", "SGL のぼかし"],
        "suptitle": "架空の惑星を2通りにぼかす(ノイズなし)",
        "note": "それぞれ一番明るい所を白にした。{n}×{n}画素、像の直径 {D:.0f}m、口径 {d:.0f}m、ガウス σ = {s:.0f}画素、惑星だけの光(コロナなし)",
    },
    "en": {
        "titles": ["original planet", "Step 1 blur (Gaussian)", "SGL blur"],
        "suptitle": "A fictional planet blurred in two ways (no noise)",
        "note": "Each image is scaled so its brightest pixel is white. {n}×{n} pixels, image diameter {D:.0f} m, aperture {d:.0f} m, "
                "Gaussian σ = {s:.0f} px, planet light only (no corona)",
    },
}


def plot(images, lang):
    t = TEXT[lang]
    fig, axes = plt.subplots(1, 3, figsize=(13, 5.4))
    for ax, img, title in zip(axes, images, t["titles"]):
        ax.imshow(img / img.max(), cmap="gray", vmin=0, vmax=1)
        ax.set_title(title, fontsize=13)
        ax.set_xticks([])
        ax.set_yticks([])
    fig.suptitle(t["suptitle"], fontsize=14)
    fig.text(0.5, 0.02, t["note"].format(n=N, D=IMAGE_DIAMETER, d=APERTURE, s=GAUSS_SIGMA),
             ha="center", fontsize=9, color="dimgray")
    fig.tight_layout(rect=(0, 0.05, 1, 0.94))
    path = FIG_PATH.format(lang=lang)
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"図を保存: {os.path.normpath(path)}")


# ============================================================
# メイン実行
# ============================================================

if __name__ == "__main__":
    ok = check_psf(APERTURE)

    planet = make_planet(N, SEED)
    kernel = make_kernel(N, PIXEL, APERTURE)
    sgl = fftconvolve(planet, kernel, mode="full")[N - 1:2 * N - 1, N - 1:2 * N - 1]
    gauss = gaussian_filter(planet, GAUSS_SIGMA, mode="constant")

    # 確かめ3: FFT の結果が、1画素ずつ足した結果と一致する
    j, i = 20, 37
    direct = sum(planet[b, a] * kernel[j - b + N - 1, i - a + N - 1] for b in range(N) for a in range(N))
    ok3 = abs(sgl[j, i] / direct - 1) < 1e-10
    print(f"確かめ3 1画素ずつの足し算と比べる: ずれ {sgl[j, i] / direct - 1:.1e}  {'OK' if ok3 else 'NG'}")

    own = planet * kernel[N - 1, N - 1] / sgl
    print(f"受けた光のうち、真正面の画素から来た割合: 惑星の中心付近で {own[28:36, 28:36].mean():.1%}")
    for lang in ["ja", "en"]:
        plot([planet, gauss, sgl], lang)
    print(f"\n確かめ: {'全部OK' if ok and ok3 else 'NGあり'}")
