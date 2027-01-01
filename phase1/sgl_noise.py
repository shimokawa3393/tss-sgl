"""
C5-P1 ② SGL でぼけた惑星にノイズを足して、逆算で戻す(フィルタなし)

    観測 y = H x + n
    戻す x̂ = H⁻¹ y = x + H⁻¹ n

ノイズは白色ガウス。標準偏差 = 割合 × (ぼけた像の平均の明るさ)。①と同じ決め方。
誤差の理論値は ①と同じ σ·sqrt(tr((HᵀH)⁻¹)/N)。

実行:  .venv/bin/python phase1/sgl_noise.py
出力:  figures/phase1_sgl_noise_ja.png(日本語)、figures/phase1_sgl_noise_en.png(英語)
"""

import os

import matplotlib.pyplot as plt
import numpy as np
from scipy.linalg import lu_factor, lu_solve

from sgl_blur import APERTURE, IMAGE_DIAMETER, N, PIXEL, SEED, make_kernel, make_planet
from sgl_deconv import make_blur_matrix

NOISE_LEVEL = 0.01      # 図に描くノイズの割合
TABLE_LEVELS = [0.0001, 0.001, 0.01]
N_TRIALS = 300          # 理論と比べるために乱数で試す回数
NOISE_SEED = 0
WHITE = 1.5             # この明るさ(雲)を白にする。0 より暗い値は黒、これより明るい値は白に張り付く

FIG_PATH = os.path.join(os.path.dirname(__file__), "..", "figures", "phase1_sgl_noise_{lang}.png")

TEXT = {
    "ja": {
        "titles": ["元の惑星", "SGL でぼけた像 + ノイズ {lv:.0%}", "逆算で戻した惑星"],
        "suptitle": "ノイズを {lv:.0%} 足してから戻す",
        "note": "左右の絵は同じ明るさの目盛り(黒 0、白 {w})。はみ出す値は黒と白に張り付けた。{n}×{n}画素、像の直径 {D:.0f}m、口径 {d:.0f}m、白色ガウスノイズ、フィルタなし",
    },
    "en": {
        "titles": ["original planet", "blurred by the SGL + {lv:.0%} noise", "recovered by inversion"],
        "suptitle": "Recovering the planet after adding {lv:.0%} noise",
        "note": "Left and right use the same scale (black 0, white {w}); values outside are clipped. {n}×{n} pixels, image diameter {D:.0f} m, "
                "aperture {d:.0f} m, white Gaussian noise, no filter",
    },
}


def plot(planet, observed, recovered, lang):
    t = TEXT[lang]
    fig, axes = plt.subplots(1, 3, figsize=(13, 5.4))
    for ax, img, top, title in zip(axes, [planet, observed, recovered], [WHITE, observed.max(), WHITE], t["titles"]):
        ax.imshow(img, cmap="gray", vmin=0, vmax=top)
        ax.set_title(title.format(lv=NOISE_LEVEL), fontsize=13)
        ax.set_xticks([])
        ax.set_yticks([])
    fig.suptitle(t["suptitle"].format(lv=NOISE_LEVEL), fontsize=14)
    fig.text(0.5, 0.02, t["note"].format(n=N, D=IMAGE_DIAMETER, d=APERTURE, w=WHITE), ha="center", fontsize=8.5, color="dimgray")
    fig.tight_layout(rect=(0, 0.05, 1, 0.94))
    path = FIG_PATH.format(lang=lang)
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"図を保存: {os.path.normpath(path)}")


if __name__ == "__main__":
    planet = make_planet(N, SEED)
    H = make_blur_matrix(make_kernel(N, PIXEL, APERTURE), N)
    blurred = H @ planet.ravel()
    lu = lu_factor(H)

    # H は対称なので、tr((HᵀH)⁻¹) は固有値の逆数の2乗の和になる
    eig = np.linalg.eigvalsh(H)
    gain = np.sqrt(np.mean(1 / eig**2))

    # 確かめ: 理論の倍率と、乱数で試した倍率が一致する(誤差はノイズに比例するので、σ=1 で試せば十分)
    rng = np.random.default_rng(NOISE_SEED + 1)
    measured = lu_solve(lu, rng.normal(size=(N * N, N_TRIALS))).std()
    ok = abs(measured / gain - 1) < 0.01
    print(f"確かめ 誤差の倍率: 理論 {gain:.4e}  測定({N_TRIALS}回) {measured:.4e}  ずれ {measured / gain - 1:+.2%}  {'OK' if ok else 'NG'}")

    disk = planet > 0
    amplify = gain * blurred.mean() / planet[disk].mean()
    print(f"行列の条件数 {np.abs(eig).max() / np.abs(eig).min():.0f}、割合で見たノイズの倍率 {amplify:.0f} 倍")
    for lv in TABLE_LEVELS:
        print(f"  ノイズ {lv:.2%} → 戻した地図の誤差 {lv * amplify:.0%}(惑星の平均の明るさに対して)")

    noise = np.random.default_rng(NOISE_SEED).normal(0, NOISE_LEVEL * blurred.mean(), N * N)
    observed = blurred + noise
    recovered = lu_solve(lu, observed)
    r = recovered.reshape(N, N)
    print(f"図の1回分: 誤差 {(r - planet).std() / planet[disk].mean():.0%}、値の範囲 {r.min():.1f} 〜 {r.max():.1f}、"
          f"元との相関(惑星の中) {np.corrcoef(r[disk], planet[disk])[0, 1]:.2f}")
    for lang in ["ja", "en"]:
        plot(planet, observed.reshape(N, N), r, lang)
