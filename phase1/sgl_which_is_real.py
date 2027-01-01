"""
C5-P1 ③ の入口: 「面積」と「中心の1点」のどちらが、本物の観測に近いか

本物の惑星は画素に分かれていない。そこで、なめらかな架空の惑星を1画素あたり 15×15 に細かく刻み、
その全部から来る光を足したものを「本物の観測」とする。それを2つの式で戻して、元の惑星と比べる。
ノイズは足さない(式の違いだけを見る)。

実行:  .venv/bin/python phase1/sgl_which_is_real.py
出力:  figures/phase1_sgl_which_is_real_ja.png(日本語)、figures/phase1_sgl_which_is_real_en.png(英語)
"""

import os

import matplotlib.pyplot as plt
import numpy as np
from scipy.signal import fftconvolve

from sgl_blur import APERTURE, IMAGE_DIAMETER, N, PIXEL, make_kernel, sgl_psf
from sgl_deconv import make_blur_matrix
from sgl_point_vs_area import make_point_kernel

FINE = 15            # 1画素を縦横いくつに刻むか(奇数。画素の中心が刻みの中心に来る)
FINE_CHECK = 9       # 刻み方を変えても答えが同じかを確かめる用
PLANET_SEED = 3
WHITE = 1.5

FIG_PATH = os.path.join(os.path.dirname(__file__), "..", "figures", "phase1_sgl_which_is_real_{lang}.png")


def smooth_planet(n_fine, seed=PLANET_SEED):
    """なめらかな惑星。式で決めているので、どの細かさで刻んでも同じ惑星になる。長さの単位は画素。"""
    rng = np.random.default_rng(seed)
    c = (np.arange(n_fine) + 0.5) * N / n_fine - N / 2
    x, y = np.meshgrid(c, c)
    land = sum(np.cos(2 * np.pi * (np.cos(t) * x + np.sin(t) * y) / w + p)
               for t, w, p in zip(rng.uniform(0, np.pi, 12), rng.uniform(14, 45, 12), rng.uniform(0, 2 * np.pi, 12)))
    surface = 0.3 + 0.7 / (1 + np.exp(-land * 2))           # 海 0.3 〜 大陸 1.0
    limb = 1 / (1 + np.exp((np.hypot(x, y) - (N / 2 - 3)) / 0.5))  # 縁は約2画素かけて暗くなる
    return surface * limb


def real_observation(planet_fine, fine):
    """細かく刻んだ惑星の全部から来る光を足して、各画素の中心に置いた望遠鏡が受ける光を出す。"""
    n = N * fine
    h = PIXEL / fine
    offset = np.arange(-(n - 1), n) * h
    dx, dy = np.meshgrid(offset, offset)
    kernel = sgl_psf(np.hypot(dx, dy), APERTURE) * h**2
    # 望遠鏡の近く(10刻み以内)は変化が急なので、刻みの中もさらに細かく平均する
    for j in range(n - 11, n + 10):
        for i in range(n - 11, n + 10):
            cells = 200 if i == j == n - 1 else 20
            s = ((np.arange(cells) + 0.5) / cells - 0.5) * h
            gx, gy = np.meshgrid(offset[i] + s, offset[j] + s)
            kernel[j, i] = sgl_psf(np.hypot(gx, gy), APERTURE).mean() * h**2
    full = fftconvolve(planet_fine, kernel, mode="full")[n - 1:2 * n - 1, n - 1:2 * n - 1]
    return full[fine // 2::fine, fine // 2::fine]


def to_pixels(planet_fine, fine):
    return planet_fine.reshape(N, fine, N, fine).mean(axis=(1, 3))


TEXT = {
    "ja": {
        "titles": ["元の惑星", "面積の式で戻す", "中心の1点の式で戻す"],
        "suptitle": "本物に近い観測を、2つの式で戻す(ノイズなし)",
        "err": "誤差 {e:.1%}",
        "note": "3枚とも同じ明るさの目盛り(黒 0、白 {w})。{n}×{n}画素、像の直径 {D:.0f}m、口径 {d:.0f}m、フィルタなし。\n"
                "観測は、なめらかな架空の惑星を1画素あたり{f}×{f}に刻んで計算した。誤差は惑星の平均の明るさに対する割合",
    },
    "en": {
        "titles": ["original planet", "recovered with pixel-area model", "recovered with pixel-centre model"],
        "suptitle": "Recovering a realistic observation with two models (no noise)",
        "err": "error {e:.1%}",
        "note": "All panels use the same scale (black 0, white {w}). {n}×{n} pixels, image diameter {D:.0f} m, aperture {d:.0f} m, no filter.\n"
                "The observation is computed from a smooth fictional planet with {f}×{f} samples per pixel. Error is relative to the planet's mean brightness",
    },
}


def plot(images, errors, lang):
    t = TEXT[lang]
    fig, axes = plt.subplots(1, 3, figsize=(13, 5.6))
    for ax, img, title, e in zip(axes, images, t["titles"], [None] + errors):
        ax.imshow(img, cmap="gray", vmin=0, vmax=WHITE)
        ax.set_title(title if e is None else f"{title}  ({t['err'].format(e=e)})", fontsize=12)
        ax.set_xticks([])
        ax.set_yticks([])
    fig.suptitle(t["suptitle"], fontsize=14)
    fig.text(0.5, 0.015, t["note"].format(n=N, D=IMAGE_DIAMETER, d=APERTURE, w=WHITE, f=FINE), ha="center", fontsize=8.5, color="dimgray")
    fig.tight_layout(rect=(0, 0.07, 1, 0.94))
    path = FIG_PATH.format(lang=lang)
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"図を保存: {os.path.normpath(path)}")


if __name__ == "__main__":
    fine_planet = smooth_planet(N * FINE)
    truth = to_pixels(fine_planet, FINE)
    observed = real_observation(fine_planet, FINE)
    disk = truth > 0.1
    mean = truth[disk].mean()

    # 確かめ: 刻み方を変えても「本物の観測」が変わらない
    other = real_observation(smooth_planet(N * FINE_CHECK), FINE_CHECK)
    diff = np.abs(other / observed - 1)[disk].max()
    ok = diff < 1e-3
    print(f"確かめ 1画素を {FINE}×{FINE} と {FINE_CHECK}×{FINE_CHECK} に刻んで比べる: 最大のずれ {diff:.3%}  {'OK' if ok else 'NG'}")

    maps, errors = [], []
    for name, kernel in [("面積", make_kernel(N, PIXEL, APERTURE)), ("中心1点", make_point_kernel(N, PIXEL, APERTURE))]:
        H = make_blur_matrix(kernel, N)
        predicted = (H @ truth.ravel()).reshape(N, N)
        off = np.abs(predicted / observed - 1)[disk]
        r = np.linalg.solve(H, observed.ravel()).reshape(N, N)
        e = np.sqrt(np.mean((r - truth)[disk] ** 2)) / mean
        print(f"[{name}] 式が予想する観測と本物の観測のずれ: 平均 {off.mean():.2%}、最大 {off.max():.2%}")
        print(f"        本物の観測から戻した地図: 誤差 {e:.1%}、平均の明るさは元の {r[disk].mean() / mean:.2f} 倍、"
              f"元との相関 {np.corrcoef(r[disk], truth[disk])[0, 1]:.3f}")
        maps.append(r)
        errors.append(e)
    for lang in ["ja", "en"]:
        plot([truth] + maps, errors, lang)
    print(f"\n確かめ: {'OK' if ok else 'NGあり'}")
