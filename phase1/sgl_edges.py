"""
C5-P1 ③ 画面の端の扱いで、論文の図4の SNR_R がどれだけ変わるか

FFT をそのまま使うと、画面の右端と左端、上端と下端がつながり、反対側の光も混ざる(つながる扱い)。
本物の宇宙には反対側はないので、余白を足して計算するとつながらない(つながらない扱い)。

論文(arXiv:2012.05477)は端をどう扱ったかを書いていない。ここで分かるのは
「つながる扱いなら論文の値に近い」ことまでで、論文がそうしたという証拠ではない。

条件は図4と同じ: 128×128、口径1m、SNR_C 50、フィルタなし、中心の1点。

実行:  .venv/bin/python phase1/sgl_edges.py
出力:  figures/phase1_sgl_edges_ja.png(日本語)、figures/phase1_sgl_edges_en.png(英語)
"""

import os

import matplotlib.pyplot as plt
import numpy as np
from scipy.fft import fft2, ifft2

from sgl_blur import APERTURE, IMAGE_DIAMETER, SEED, make_planet, sgl_psf
from sgl_fig4 import N_TRIALS, NOISE_SEED, SNR_C, make_blur, recover
from sgl_fig5 import WIDTH, make_transfer
from sgl_point_vs_area import make_point_kernel

N = 128
PAPER = 4.1          # 論文の図4の SNR_R

FIG_PATH = os.path.join(os.path.dirname(__file__), "..", "figures", "phase1_sgl_edges_{lang}.png")


def open_edges(planet, width):
    """端がつながらない扱い。ぼけた像と SNR_R を返す。"""
    n = planet.shape[0]
    pixel = width / n
    blur = make_blur(make_point_kernel(n, pixel, APERTURE) / pixel**2, n)
    image = blur(planet.ravel())
    # ノイズだけを何度も戻して、大きさが何倍になるか測る
    rng = np.random.default_rng(NOISE_SEED + 1)
    gain = np.sqrt(np.mean([recover(blur, rng.normal(size=n * n))[0]**2 for _ in range(N_TRIALS)]))
    return image.reshape(n, n), planet.mean() / (gain * image.mean() / SNR_C)


def wrapped_edges(planet, width):
    """端が反対側とつながる扱い。ノイズの倍率は sqrt(1/P² の平均) でちょうど求まる。"""
    P = make_transfer(planet.shape[0], width, APERTURE)
    image = ifft2(fft2(planet) * P).real
    gain = np.sqrt(np.mean(1 / P**2))
    return image, planet.mean() / (gain * image.mean() / SNR_C)


def direct_sum(planet, width, j, i, wrap):
    """答え合わせ用。FFT を使わず、画素 (j, i) に届く光を全部の画素から1つずつ足す。"""
    n = planet.shape[0]
    dy, dx = np.abs(np.arange(n) - j), np.abs(np.arange(n) - i)
    if wrap:
        dy, dx = np.minimum(dy, n - dy), np.minimum(dx, n - dx)   # 反対側から回る方が近ければそちら
    return (planet * sgl_psf(np.hypot(*np.meshgrid(dx, dy)) * width / n, APERTURE)).sum()


TEXT = {
    "ja": {
        "titles": ["つながらない(本物に近い)\nSNR_R {a:.2f}", "つながる(FFT をそのまま)\nSNR_R {b:.2f}", "つながることで増えた光\n(左の絵に対する割合)"],
        "suptitle": "画面の端の扱いで、ぼけた像はどう変わるか(論文の図4は SNR_R {p})",
        "note": "左と中央は同じ目盛り(黒 0)で、ノイズを足す前の像。SNR_R はノイズを足して戻したときの値。架空の惑星、{n}×{n}画素、像の幅 {D:.0f}m、口径 {d:.0f}m、\n"
                "SNR_C {s}、白色ガウスノイズ、フィルタなし。画素の中心の1点でぼけ方を計算し、同じ式で戻した。SNR_R は画像全体の平均の明るさ ÷ 誤差",
    },
    "en": {
        "titles": ["open edges (closer to reality)\nSNR_R {a:.2f}", "wrapped edges (plain FFT)\nSNR_R {b:.2f}", "light added by wrapping\n(relative to the left image)"],
        "suptitle": "How edge handling changes the blurred image (the paper's Figure 4 reports SNR_R {p})",
        "note": "Left and centre share one scale (black 0) and show the image before noise is added; SNR_R is the value after adding noise and inverting. Fictional planet, {n}×{n} pixels,\n"
                "image width {D:.0f} m, aperture {d:.0f} m, SNR_C {s}, white Gaussian noise, no filter. Blur evaluated at pixel centres, same model for inversion. SNR_R = mean of the whole image / error",
    },
}


def plot(a, b, snr_a, snr_b, lang):
    t = TEXT[lang]
    fig, axes = plt.subplots(1, 3, figsize=(15, 6.6), layout="constrained")
    fig.get_layout_engine().set(rect=(0, 0.08, 1, 0.84))
    for ax, title in zip(axes, t["titles"]):
        ax.set_title(title.format(a=snr_a, b=snr_b), fontsize=14)
        ax.set_xticks([])
        ax.set_yticks([])
    top = max(a.max(), b.max())
    axes[0].imshow(a, cmap="gray", vmin=0, vmax=top)
    axes[1].imshow(b, cmap="gray", vmin=0, vmax=top)
    extra = axes[2].imshow((b / a - 1) * 100, cmap="Blues", vmin=0)
    fig.colorbar(extra, ax=axes[2], format="%d%%", shrink=0.8)
    fig.text(0.5, 0.95, t["suptitle"].format(p=PAPER), ha="center", fontsize=15)
    fig.text(0.5, 0.015, t["note"].format(n=N, D=WIDTH, d=APERTURE, s=SNR_C), ha="center", fontsize=8.5, color="dimgray")
    path = FIG_PATH.format(lang=lang)
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"図を保存: {os.path.normpath(path)}")


if __name__ == "__main__":
    planet = np.kron(make_planet(N // 2, SEED), np.ones((2, 2)))   # 図4と同じ惑星

    for width in (IMAGE_DIAMETER, WIDTH):
        a, snr_a = open_edges(planet, width)
        b, snr_b = wrapped_edges(planet, width)
        print(f"像の幅 {width:.0f}m: つながらない {snr_a:.2f}、つながる {snr_b:.2f}(論文 {PAPER})")
        print(f"  届く光の平均 {a.mean():.2f} → {b.mean():.2f}({b.mean() / a.mean() - 1:+.1%})、"
              f"増え方は画素により {(b / a - 1).min():.1%}〜{(b / a - 1).max():.1%}")

    # 確かめ: FFT でぼかした結果が、1画素ずつの足し算と一致する(端と中心の2か所)
    worst = max(abs(img[j, i] / direct_sum(planet, WIDTH, j, i, wrap) - 1)
                for img, wrap in ((a, False), (b, True)) for j, i in ((64, 2), (60, 70)))
    print(f"確かめ 1画素ずつの足し算とのずれ 最大 {worst:.1e}  {'OK' if worst < 1e-10 else 'NG'}")

    for lang in ["ja", "en"]:
        plot(a, b, snr_a, snr_b, lang)
