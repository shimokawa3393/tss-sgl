"""
C5-P1 ③ の入口: ぼけを画素の「面積」で計算するのと、「中心の1点」で計算するのを比べる

面積    : 画素 j の広さ全体から来る光を足す(sgl_blur.py の make_kernel)
中心1点 : 画素 j の光がすべて画素の中心から来ると考える(論文の方式)

それぞれの行列でぼかし、同じ割合のノイズを足し、それぞれ同じ行列で戻す。
「自分の式で撮って、自分の式で戻す」比較なので、どちらが本物の惑星に近いかの評価ではない。

実行:  .venv/bin/python phase1/sgl_point_vs_area.py
出力:  figures/phase1_sgl_point_vs_area_ja.png(日本語)、figures/phase1_sgl_point_vs_area_en.png(英語)
"""

import os

import matplotlib.pyplot as plt
import numpy as np
from scipy.linalg import lu_factor, lu_solve

from sgl_blur import APERTURE, IMAGE_DIAMETER, N, PIXEL, SEED, make_kernel, make_planet, sgl_psf
from sgl_deconv import make_blur_matrix

NOISE_LEVEL = 0.01   # ぼけた像の平均の明るさに対する割合。sgl_noise.py と同じ
NOISE_SEED = 0
N_TRIALS = 200       # 理論と比べるために乱数で試す回数
WHITE = 1.5          # この明るさ(雲)を白にする

FIG_PATH = os.path.join(os.path.dirname(__file__), "..", "figures", "phase1_sgl_point_vs_area_{lang}.png")


def make_point_kernel(n, pixel, d):
    """
    make_kernel の「中心の1点」版。画素の中心どうしの距離で μ を1回だけ計算し、画素の面積を掛ける。
    """
    offset = np.arange(-(n - 1), n) * pixel
    dx, dy = np.meshgrid(offset, offset)
    return sgl_psf(np.hypot(dx, dy), d) * pixel**2


TEXT = {
    "ja": {
        "titles": ["元の惑星", "面積で計算", "中心の1点で計算"],
        "suptitle": "ぼけの計算のしかたで、戻した地図はどう変わるか(ノイズ {lv:.0%})",
        "err": "誤差 {e:.1%}",
        "note": "3枚とも同じ明るさの目盛り(黒 0、白 {w})。{n}×{n}画素、像の直径 {D:.0f}m、口径 {d:.0f}m、白色ガウスノイズ、フィルタなし。\n"
                "それぞれの式でぼかし、同じ式で戻した。誤差は惑星の平均の明るさに対する割合(理論値)",
    },
    "en": {
        "titles": ["original planet", "averaged over pixel area", "pixel centre only"],
        "suptitle": "How the blur model changes the recovered map ({lv:.0%} noise)",
        "err": "error {e:.1%}",
        "note": "All panels use the same scale (black 0, white {w}). {n}×{n} pixels, image diameter {D:.0f} m, aperture {d:.0f} m, white Gaussian noise, no filter.\n"
                "Each model is used both to blur and to recover. Error is relative to the planet's mean brightness (theory)",
    },
}


def plot(images, errors, lang):
    t = TEXT[lang]
    fig, axes = plt.subplots(1, 3, figsize=(13, 5.6))
    for ax, img, title, e in zip(axes, images, t["titles"], [None] + errors):
        ax.imshow(img, cmap="gray", vmin=0, vmax=WHITE)
        ax.set_title(title if e is None else f"{title}  ({t['err'].format(e=e)})", fontsize=13)
        ax.set_xticks([])
        ax.set_yticks([])
    fig.suptitle(t["suptitle"].format(lv=NOISE_LEVEL), fontsize=14)
    fig.text(0.5, 0.015, t["note"].format(n=N, D=IMAGE_DIAMETER, d=APERTURE, w=WHITE), ha="center", fontsize=8.5, color="dimgray")
    fig.tight_layout(rect=(0, 0.07, 1, 0.94))
    path = FIG_PATH.format(lang=lang)
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"図を保存: {os.path.normpath(path)}")


def recover(kernel, planet, name):
    """ぼかす → ノイズを足す → 戻す。戻した地図、誤差(理論値)、確かめの結果を返す。"""
    H = make_blur_matrix(kernel, N)
    blurred = H @ planet.ravel()
    lu = lu_factor(H)
    disk = planet > 0
    mean = planet[disk].mean()

    clean = lu_solve(lu, blurred).reshape(N, N)
    ok1 = np.abs(clean - planet).max() < 1e-9

    eig = np.linalg.eigvalsh(H)
    gain = np.sqrt(np.mean(1 / eig**2))
    rng = np.random.default_rng(NOISE_SEED + 1)
    measured = lu_solve(lu, rng.normal(size=(N * N, N_TRIALS))).std()
    ok2 = abs(measured / gain - 1) < 0.01

    sigma = NOISE_LEVEL * blurred.mean()
    noise = np.random.default_rng(NOISE_SEED).normal(0, sigma, N * N)
    r = lu_solve(lu, blurred + noise).reshape(N, N)
    error = gain * sigma / mean

    own = planet * kernel[N - 1, N - 1] / blurred.reshape(N, N)
    print(f"[{name}]")
    print(f"  確かめ ノイズなしで戻る {'OK' if ok1 else 'NG'}、誤差の倍率が理論と合う(ずれ {measured / gain - 1:+.2%}) {'OK' if ok2 else 'NG'}")
    print(f"  真正面の画素から届く光 {kernel[N - 1, N - 1]:.1f}、隣の画素から {kernel[N - 1, N]:.2f}")
    print(f"  受けた光のうち真正面の割合(中心付近) {own[28:36, 28:36].mean():.1%}")
    print(f"  ノイズの倍率 {error / NOISE_LEVEL:.2f} 倍 → ノイズ {NOISE_LEVEL:.0%} で誤差 {error:.1%}(図の1回分 {(r - planet).std() / mean:.1%})")
    return r, error, ok1 and ok2


if __name__ == "__main__":
    planet = make_planet(N, SEED)
    area_kernel = make_kernel(N, PIXEL, APERTURE)
    point_kernel = make_point_kernel(N, PIXEL, APERTURE)
    area, e_area, ok_a = recover(area_kernel, planet, "面積")
    point, e_point, ok_p = recover(point_kernel, planet, "中心1点")

    ratio = point_kernel / area_kernel
    print(f"中心1点 ÷ 面積: 真正面 {ratio[N - 1, N - 1]:.1f} 倍、隣 {ratio[N - 1, N]:.3f} 倍、10画素先 {ratio[N - 1, N + 9]:.4f} 倍")
    print(f"誤差の比(面積 ÷ 中心1点) {e_area / e_point:.1f} 倍")
    for lang in ["ja", "en"]:
        plot([planet, area, point], [e_area, e_point], lang)
    print(f"\n確かめ: {'全部OK' if ok_a and ok_p else 'NGあり'}")
