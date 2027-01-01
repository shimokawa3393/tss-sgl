"""
C5-P1 ② SGL でぼけた惑星を、逆算で戻す(ノイズなし)

ぼかす計算は sgl_blur.py と同じ。64×64 = 4096 画素を1列に並べると、①と同じ形になる。

    観測 y = H x        (H: 4096×4096 のぼかしの行列)
    戻す x̂ = H⁻¹ y

同じ H で撮って戻すので、これは「式の上で戻せるか」の確かめ。実力の評価ではない。

実行:  .venv/bin/python phase1/sgl_deconv.py
出力:  figures/phase1_sgl_deconv_ja.png(日本語)、figures/phase1_sgl_deconv_en.png(英語)
"""

import os

import matplotlib.pyplot as plt
import numpy as np
from scipy.signal import fftconvolve

from sgl_blur import APERTURE, IMAGE_DIAMETER, N, PIXEL, SEED, make_kernel, make_planet

FIG_PATH = os.path.join(os.path.dirname(__file__), "..", "figures", "phase1_sgl_deconv_{lang}.png")


def make_blur_matrix(kernel, n):
    """
    ぼかしの行列。H[i, j] = 画素 j の光が、画素 i に置いた望遠鏡へどれだけ届くか。
    """
    row, col = np.divmod(np.arange(n * n), n)
    return kernel[row[:, None] - row[None, :] + n - 1, col[:, None] - col[None, :] + n - 1]


TEXT = {
    "ja": {
        "titles": ["元の惑星", "SGL でぼけた像", "逆算で戻した惑星"],
        "suptitle": "SGL でぼけた惑星を、逆算で戻す(ノイズなし)",
        "note": "それぞれ一番明るい所を白にした。{n}×{n}画素、像の直径 {D:.0f}m、口径 {d:.0f}m、フィルタなし。ぼかす計算と戻す計算に同じ式を使用",
    },
    "en": {
        "titles": ["original planet", "blurred by the SGL", "recovered by inversion"],
        "suptitle": "Recovering a planet blurred by the SGL (no noise)",
        "note": "Each image is scaled so its brightest pixel is white. {n}×{n} pixels, image diameter {D:.0f} m, aperture {d:.0f} m, "
                "no filter. The same model is used to blur and to recover",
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
    fig.text(0.5, 0.02, t["note"].format(n=N, D=IMAGE_DIAMETER, d=APERTURE), ha="center", fontsize=9, color="dimgray")
    fig.tight_layout(rect=(0, 0.05, 1, 0.94))
    path = FIG_PATH.format(lang=lang)
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"図を保存: {os.path.normpath(path)}")


if __name__ == "__main__":
    planet = make_planet(N, SEED)
    kernel = make_kernel(N, PIXEL, APERTURE)
    H = make_blur_matrix(kernel, N)

    blurred = (H @ planet.ravel()).reshape(N, N)
    # 確かめ1: 行列でぼかした結果が、FFT でぼかした結果と一致する
    fft = fftconvolve(planet, kernel, mode="full")[N - 1:2 * N - 1, N - 1:2 * N - 1]
    diff = np.abs(blurred / fft - 1).max()
    ok1 = diff < 1e-10
    print(f"確かめ1 行列と FFT のぼかしを比べる: 最大のずれ {diff:.1e}  {'OK' if ok1 else 'NG'}")

    recovered = np.linalg.solve(H, blurred.ravel()).reshape(N, N)
    # 確かめ2: ノイズがなければ元に戻る(計算の丸め誤差だけ)
    err = np.abs(recovered - planet).max()
    ok2 = err < 1e-9
    print(f"確かめ2 戻した惑星と元の惑星: 最大の差 {err:.1e}  {'OK' if ok2 else 'NG'}")

    for lang in ["ja", "en"]:
        plot([planet, blurred, recovered], lang)
    print(f"\n確かめ: {'全部OK' if ok1 and ok2 else 'NGあり'}")
