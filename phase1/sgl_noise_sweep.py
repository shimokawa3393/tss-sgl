"""
C5-P1 ② ノイズの量を変えて戻し、どこで大陸が見えなくなるかを見る(フィルタなし)

ノイズの模様は全部同じで、大きさだけを変える。1% の絵は sgl_noise.py と同じ結果になる。
目で見た印象のほかに、「海か大陸か」を1画素ずつ当てられた割合も出す(でたらめに答えると約50%)。

実行:  .venv/bin/python phase1/sgl_noise_sweep.py
出力:  figures/phase1_sgl_noise_sweep_ja.png(日本語)、figures/phase1_sgl_noise_sweep_en.png(英語)
"""

import os

import matplotlib.pyplot as plt
import numpy as np
from scipy.linalg import lu_factor, lu_solve
from scipy.stats import norm

from sgl_blur import APERTURE, IMAGE_DIAMETER, N, PIXEL, SEED, make_kernel, make_planet
from sgl_deconv import make_blur_matrix
from sgl_noise import NOISE_SEED, WHITE

LEVELS = [0.001, 0.01, 0.02, 0.05, 0.10]
SEA, LAND = 0.3, 1.0
BORDER = (SEA + LAND) / 2   # これより明るければ大陸、暗ければ海と答える
N_TRIALS = 100              # 当てた割合を確かめるために乱数で試す回数

FIG_PATH = os.path.join(os.path.dirname(__file__), "..", "figures", "phase1_sgl_noise_sweep_{lang}.png")

TEXT = {
    "ja": {
        "original": "元の惑星",
        "panel": "ノイズ {lv:.3g}%",
        "suptitle": "ノイズを増やすと、戻した惑星はどう崩れるか",
        "note": "どれも同じ明るさの目盛り(黒 0、白 {w})。はみ出す値は黒と白に張り付けた。{n}×{n}画素、像の直径 {D:.0f}m、口径 {d:.0f}m、白色ガウスノイズ、フィルタなし",
    },
    "en": {
        "original": "original planet",
        "panel": "{lv:.3g}% noise",
        "suptitle": "How the recovered planet breaks down as noise grows",
        "note": "All panels use the same scale (black 0, white {w}); values outside are clipped. {n}×{n} pixels, image diameter {D:.0f} m, "
                "aperture {d:.0f} m, white Gaussian noise, no filter",
    },
}


def plot(planet, maps, lang):
    t = TEXT[lang]
    titles = [t["original"]] + [t["panel"].format(lv=lv * 100) for lv in LEVELS]
    fig, axes = plt.subplots(2, 3, figsize=(13, 9.6))
    for ax, img, title in zip(axes.ravel(), [planet] + maps, titles):
        ax.imshow(img, cmap="gray", vmin=0, vmax=WHITE)
        ax.set_title(title, fontsize=14)
        ax.set_xticks([])
        ax.set_yticks([])
    fig.suptitle(t["suptitle"], fontsize=15)
    fig.text(0.5, 0.012, t["note"].format(n=N, D=IMAGE_DIAMETER, d=APERTURE, w=WHITE), ha="center", fontsize=8.5, color="dimgray")
    fig.subplots_adjust(left=0.02, right=0.98, bottom=0.05, top=0.9, wspace=0.04, hspace=0.12)
    path = FIG_PATH.format(lang=lang)
    fig.savefig(path, dpi=130)
    plt.close(fig)
    print(f"図を保存: {os.path.normpath(path)}")


if __name__ == "__main__":
    planet = make_planet(N, SEED)
    x = planet.ravel()
    H = make_blur_matrix(make_kernel(N, PIXEL, APERTURE), N)
    blurred = H @ x
    lu = lu_factor(H)

    # 誤差 H⁻¹ n はノイズに比例する。割合 1(=100%)のときの誤差を作り、あとは掛けるだけ
    unit = lu_solve(lu, np.random.default_rng(NOISE_SEED).normal(0, blurred.mean(), N * N))
    trials = lu_solve(lu, np.random.default_rng(NOISE_SEED + 1).normal(0, blurred.mean(), (N * N, N_TRIALS)))
    # 画素ごとの誤差の標準偏差(理論): H⁻¹ の各行の長さ × ノイズ
    std = np.linalg.norm(lu_solve(lu, np.eye(N * N)), axis=1) * blurred.mean()

    sea_or_land = np.isclose(x, SEA) | np.isclose(x, LAND)
    is_land = np.isclose(x, LAND)[sea_or_land]
    disk = x > 0
    margin = (LAND - SEA) / 2

    print("ノイズ   誤差   当てた割合(理論)  (測定)   元との相関(図の1回分)")
    maps, ok = [], True
    for lv in LEVELS:
        maps.append((x + lv * unit).reshape(N, N))
        theory = norm.cdf(margin / (lv * std[sea_or_land])).mean()
        tried = x[:, None] + lv * trials
        measured = ((tried[sea_or_land] > BORDER) == is_land[:, None]).mean()
        ok &= abs(measured - theory) < 0.01
        corr = np.corrcoef((x + lv * unit)[disk], x[disk])[0, 1]
        print(f"{lv:>6.1%} {lv * np.sqrt(np.mean(std**2)) / x[disk].mean():>6.0%} {theory:>12.1%} {measured:>12.1%} {corr:>12.2f}")
    print(f"確かめ 当てた割合が理論と1ポイント以内で一致: {'OK' if ok else 'NG'}")

    for lang in ["ja", "en"]:
        plot(planet, maps, lang)
