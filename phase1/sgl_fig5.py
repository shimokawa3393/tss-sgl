"""
C5-P1 ④ 論文の図5の条件で、フィルタ(ウィーナーフィルタ)の強さを変えて見比べる

512×512、口径2m、像の幅1300m、SNR_C 50(ノイズ2%)。Toth & Turyshev 2021 (arXiv:2012.05477) の式(21)と同じ形:

    戻す模様 = 観測の模様 / P × P² / (P² + K)      P: ぼけ方を模様の細かさごとに分けた強さ

P が大きい(よく届く)模様はそのまま戻し、P² が K より小さい(弱くしか届かない)模様は消す。
K = 0 がフィルタなし。K は論文と同じく、手で動かして選ぶ。

ぼけ方は画素の中心の1点で計算する。FFT をそのまま使うので、画面の端は反対側とつながる。
論文は端の扱いを書いていないが、図4の条件ではこの扱いで論文の SNR_R に近い値になる。
同じ式で撮って同じ式で戻すので、本物の望遠鏡で同じ画質が出るという意味ではない。

実行:  .venv/bin/python phase1/sgl_fig5.py
出力:  figures/phase1_sgl_fig5_ja.png(日本語)、figures/phase1_sgl_fig5_en.png(英語)
"""

import os

import matplotlib.pyplot as plt
import numpy as np
from scipy.fft import fft2, ifft2
from scipy.ndimage import gaussian_filter

from sgl_blur import SEED, sgl_psf
from sgl_point_vs_area import WHITE

N = 512
WIDTH = 1300.0       # 像の幅 (m)。論文の値
APERTURE = 2.0       # 望遠鏡の口径 (m)
SNR_C = 50
NOISE_SEED = 0
STRENGTHS = {"A": 1.0, "B": 30.0, "C": 1000.0}   # 見比べるフィルタの強さ K

FIG_PATH = os.path.join(os.path.dirname(__file__), "..", "figures", "phase1_sgl_fig5_{lang}.png")


def make_detailed_planet(n, seed):
    """海(0.3)、大陸(1.0)、雲(1.5)の架空の惑星。大きな形に細かい海岸線を重ねる。"""
    rng = np.random.default_rng(seed)

    def pattern(sizes, stretch=1):
        total = 0
        for size, weight in sizes:
            g = gaussian_filter(rng.normal(size=(n, n)), (size * n, size * n * stretch), mode="wrap")
            total = total + weight * (g - g.mean()) / g.std()
        return (total - total.mean()) / total.std()

    planet = np.full((n, n), 0.3)
    planet[pattern([(0.09, 1), (0.03, 0.4), (0.01, 0.15)]) > 0.3] = 1.0
    planet[pattern([(0.02, 1), (0.006, 0.4)], stretch=3) > 1.4] = 1.5
    c = np.arange(n) - (n - 1) / 2
    planet[np.hypot(*np.meshgrid(c, c)) > n / 2] = 0.0
    return planet


def make_transfer(n, width, d):
    """ぼけ方を、模様の細かさごとの強さ P に直す(真正面の画素 = 1)。"""
    k = np.minimum(np.arange(n), n - np.arange(n)) * width / n
    return fft2(sgl_psf(np.hypot(*np.meshgrid(k, k)), d)).real


def wiener(observed, P, K):
    """フィルタをかけて戻す。K = 0 ならフィルタなし。"""
    return ifft2(fft2(observed) * P / (P**2 + K)).real


def snr(recovered, planet):
    """論文と同じ「平均の明るさ ÷ 誤差」。誤差は元の惑星との差の二乗平均の平方根。"""
    return planet.mean() / np.sqrt(np.mean((recovered - planet) ** 2))


TEXT = {
    "ja": {
        "titles": ["元の惑星", "観測(SNR 50)", "フィルタなしで戻した", "A(弱い)", "B(中くらい)", "C(強い)"],
        "suptitle": "フィルタの強さを変えると、戻した惑星はどう見えるか",
        "note": "観測だけ、一番暗い所を黒、一番明るい所を白にした。ほかは同じ目盛り(黒 0、白 {w})で、はみ出す値は黒と白に張り付けた。架空の惑星、{n}×{n}画素、像の幅 {D:.0f}m、口径 {d:.0f}m、白色ガウスノイズ。\n"
                "画素の中心の1点でぼけ方を計算し、同じ式で戻した。画面の端は反対側とつながる扱い。フィルタの強さ K は A = {A:g}、B = {B:g}、C = {C:g}",
    },
    "en": {
        "titles": ["original planet", "observation (SNR 50)", "recovered, no filter", "A (weak)", "B (medium)", "C (strong)"],
        "suptitle": "How the recovered planet changes with filter strength",
        "note": "The observation is scaled from its darkest to its brightest pixel; other panels share one scale (black 0, white {w}), clipped. Fictional planet, {n}×{n} pixels, image width {D:.0f} m, aperture {d:.0f} m, white Gaussian noise.\n"
                "Blur evaluated at pixel centres and inverted with the same model; image edges wrap around. Wiener filter strength K: A = {A:g}, B = {B:g}, C = {C:g}",
    },
}


def plot(images, lang):
    t = TEXT[lang]
    fig, axes = plt.subplots(2, 3, figsize=(15, 11))
    for ax, img, title in zip(axes.ravel(), images, t["titles"]):
        ax.imshow(img, cmap="gray", vmin=0, vmax=WHITE)
        ax.set_title(title, fontsize=15)
        ax.set_xticks([])
        ax.set_yticks([])
    fig.suptitle(t["suptitle"], fontsize=16)
    fig.text(0.5, 0.012, t["note"].format(n=N, D=WIDTH, d=APERTURE, w=WHITE, **STRENGTHS), ha="center", fontsize=8.5, color="dimgray")
    fig.subplots_adjust(left=0.02, right=0.98, bottom=0.06, top=0.92, wspace=0.04, hspace=0.1)
    path = FIG_PATH.format(lang=lang)
    fig.savefig(path, dpi=130)
    plt.close(fig)
    print(f"図を保存: {os.path.normpath(path)}")


if __name__ == "__main__":
    # 確かめ1: 画素の間隔 = 口径のとき、論文が測った SNR_R/SNR_C = 0.878/(1辺の画素数) と比べる
    for n in (128, 256, 512):
        P = make_transfer(n, n * 1.0, 1.0)
        print(f"確かめ1 {n}×{n}: SNR_R/SNR_C × {n} = {n / (P[0, 0] * np.sqrt(np.mean(1 / P**2))):.3f}(論文 0.878 ± 0.003)")

    planet = make_detailed_planet(N, SEED)
    P = make_transfer(N, WIDTH, APERTURE)
    clean = ifft2(fft2(planet) * P).real
    ok = np.abs(wiener(clean, P, 0) - planet).max() < 1e-9
    print(f"確かめ2 ノイズなしで戻る {'OK' if ok else 'NG'}、P の最小 {P.min():.3f}、最大 {P.max():.1f}")
    noisy = clean + np.random.default_rng(NOISE_SEED).normal(0, clean.mean() / SNR_C, (N, N))

    raw = wiener(noisy, P, 0)
    print(f"フィルタなし SNR_R {snr(raw, planet):.2f}(論文 0.26)")
    ks = np.geomspace(0.1, 1e5, 61)
    s = [snr(wiener(noisy, P, K), planet) for K in ks]
    print(f"SNR_R が最大になる K = {ks[np.argmax(s)]:.0f}、そのとき {max(s):.2f}(論文 3.1)")
    maps = []
    for name, K in STRENGTHS.items():
        maps.append(wiener(noisy, P, K))
        print(f"  {name}: K = {K:g}、SNR_R {snr(maps[-1], planet):.2f}")

    shown = (noisy - noisy.min()) / (noisy.max() - noisy.min()) * WHITE
    for lang in ["ja", "en"]:
        plot([planet, shown, raw] + maps, lang)
