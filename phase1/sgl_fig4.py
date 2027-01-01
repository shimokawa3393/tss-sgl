"""
C5-P1 ③ 論文の図4の再現: 128×128、口径1m、SNR_C 50(ノイズ2%)、フィルタなし

Toth & Turyshev 2021 (arXiv:2012.05477) の図4と同じ「中心の1点」のぼけ方を使う。
SN比は論文と同じ「平均の明るさ ÷ ノイズ(誤差)の標準偏差」。

128×128 の行列は約2GBになるので作らない。「仮の惑星をぼかして観測と比べ、差が減るように直す」を
くり返して H x = y を解く(共役勾配法)。ぼかす計算は FFT で行う。

同じ式で撮って同じ式で戻すので、本物の望遠鏡で同じ画質が出るという意味ではない
(sgl_which_is_real.py を参照)。

実行:  .venv/bin/python phase1/sgl_fig4.py
出力:  figures/phase1_sgl_fig4_ja.png(日本語)、figures/phase1_sgl_fig4_en.png(英語)
"""

import os

import matplotlib.pyplot as plt
import numpy as np
from scipy.fft import irfft2, rfft2
from scipy.linalg import lu_factor, lu_solve
from scipy.sparse.linalg import LinearOperator, cg

from sgl_blur import APERTURE, IMAGE_DIAMETER, SEED, make_planet
from sgl_deconv import make_blur_matrix
from sgl_point_vs_area import WHITE, make_point_kernel

SNR_C = 50
NOISE_SEED = 0
N_TRIALS = 20        # 誤差の倍率を測るために乱数で試す回数

FIG_PATH = os.path.join(os.path.dirname(__file__), "..", "figures", "phase1_sgl_fig4_{lang}.png")


def make_blur(kernel, n):
    """行列を作らずにぼかす関数を返す。結果は「行列 × 惑星」と同じ。"""
    size = 3 * n
    K = rfft2(kernel, (size, size))

    def blur(x):
        full = irfft2(rfft2(x.reshape(n, n), (size, size)) * K, (size, size))
        return full[n - 1:2 * n - 1, n - 1:2 * n - 1].ravel()
    return blur


def recover(blur, y):
    """ぼかすと y になる惑星を探す。ぼかした結果と y の差が 1e-10 になるまで直し続ける。"""
    steps = []
    H = LinearOperator((y.size, y.size), matvec=blur, dtype=float)
    x, info = cg(H, y, rtol=1e-10, atol=0, maxiter=5000, callback=lambda _: steps.append(1))
    if info != 0:
        raise RuntimeError("くり返しが収束しなかった")
    return x, len(steps)


def run(planet):
    """ぼかす → ノイズを足す → 戻す。"""
    n = planet.shape[0]
    pixel = IMAGE_DIAMETER / n
    kernel = make_point_kernel(n, pixel, APERTURE) / pixel**2   # 真正面 = 1
    blur = make_blur(kernel, n)
    x = planet.ravel()
    clean = blur(x)
    sigma = clean.mean() / SNR_C
    noisy = clean + np.random.default_rng(NOISE_SEED).normal(0, sigma, n * n)
    recovered, steps = recover(blur, noisy)

    back, _ = recover(blur, clean)
    ok_clean = np.abs(back - x).max() < 1e-6

    # 誤差の倍率: ノイズだけを何度も戻して、大きさが何倍になるか測る
    rng = np.random.default_rng(NOISE_SEED + 1)
    gain = np.sqrt(np.mean([recover(blur, rng.normal(size=n * n))[0]**2 for _ in range(N_TRIALS)]))
    err = gain * sigma
    disk = x > 0
    r = {
        "n": n, "kernel": kernel, "noisy": noisy, "recovered": recovered,
        "error": err / x[disk].mean(), "snr_disk": x[disk].mean() / err, "snr_square": x.mean() / err,
        "one": (recovered - x).std() / x[disk].mean(),
    }
    print(f"[{n}×{n}] 画素 {pixel:.2f}m、隣から混ざる強さ {kernel[n - 1, n]:.4f}(真正面 = 1)、くり返し {steps} 回")
    print(f"  ノイズなしで戻る {'OK' if ok_clean else 'NG'}(最大の差 {np.abs(back - x).max():.1e})")
    print(f"  観測の平均 {clean.mean():.2f}(惑星の平均 {x.mean():.2f})、うち真正面から {x.mean() / clean.mean():.1%}")
    print(f"  ノイズの標準偏差 {sigma:.4f} → 戻すと {gain:.3f} 倍の {err:.4f}")
    print(f"  誤差 {r['error']:.1%}(惑星の円の平均に対して。図の1回分 {r['one']:.1%})")
    print(f"  SNR_R: 円の中の平均で {r['snr_disk']:.2f}、正方形全体の平均で {r['snr_square']:.2f}")
    print(f"  論文の予測式 0.891·D/(N·d)·SNR_C = {0.891 * IMAGE_DIAMETER / (n * n * APERTURE) * SNR_C:.2f}")
    return r, ok_clean


TEXT = {
    "ja": {
        "titles": ["元の惑星", "128×128 の観測(SNR 50)", "64×64 で戻した", "128×128 で戻した"],
        "suptitle": "論文の図4の条件で、ぼけた惑星を戻す(ノイズ 2%)",
        "err": "誤差 {e:.0%}、SNR {s:.1f}",
        "note": "観測だけ、一番暗い所を黒、一番明るい所を白にした。ほかの3枚は同じ目盛り(黒 0、白 {w})。架空の惑星、像の直径 {D:.0f}m、口径 {d:.0f}m、白色ガウスノイズ、フィルタなし。\n"
                "画素の中心の1点でぼけ方を計算(論文の方式)し、同じ式で戻した。誤差は惑星の円の中の平均の明るさ、SNR は円の外も含む画像全体の平均の明るさに対する値",
    },
    "en": {
        "titles": ["original planet", "128×128 observation (SNR 50)", "recovered at 64×64", "recovered at 128×128"],
        "suptitle": "Recovering a blurred planet under the conditions of the paper's Figure 4 (2% noise)",
        "err": "error {e:.0%}, SNR {s:.1f}",
        "note": "The observation is scaled from its darkest to its brightest pixel; the other panels share one scale (black 0, white {w}). Fictional planet, image diameter {D:.0f} m, aperture {d:.0f} m, white Gaussian noise, no filter.\n"
                "Blur evaluated at pixel centres (the paper's method) and inverted with the same model. Error is relative to the mean inside the planet's disk; SNR uses the mean of the whole square image",
    },
}


def plot(planet, small, big, lang):
    t = TEXT[lang]
    fig, axes = plt.subplots(1, 4, figsize=(17, 5.6))
    obs = big["noisy"]
    images = [planet, (obs - obs.min()) / (obs.max() - obs.min()) * WHITE, small["recovered"], big["recovered"]]
    for ax, img, title, r in zip(axes, images, t["titles"], [None, None, small, big]):
        n = int(np.sqrt(img.size))
        ax.imshow(img.reshape(n, n), cmap="gray", vmin=0, vmax=WHITE)
        ax.set_title(title if r is None else f"{title}\n{t['err'].format(e=r['error'], s=r['snr_square'])}", fontsize=13)
        ax.set_xticks([])
        ax.set_yticks([])
    fig.suptitle(t["suptitle"], fontsize=14)
    fig.text(0.5, 0.015, t["note"].format(D=IMAGE_DIAMETER, d=APERTURE, w=WHITE), ha="center", fontsize=8.5, color="dimgray")
    fig.tight_layout(rect=(0, 0.07, 1, 0.96))
    path = FIG_PATH.format(lang=lang)
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"図を保存: {os.path.normpath(path)}")


if __name__ == "__main__":
    planet64 = make_planet(64, SEED)
    planet128 = np.kron(planet64, np.ones((2, 2)))   # 同じ惑星を縦横2倍の画素で撮る

    small, ok1 = run(planet64)
    H = make_blur_matrix(small["kernel"], 64)
    direct = lu_solve(lu_factor(H), small["noisy"])
    diff = np.abs(direct - small["recovered"]).max()
    exact = np.sqrt(np.mean(1 / np.linalg.eigvalsh(H)**2)) * small["noisy"].mean() / SNR_C / planet64[planet64 > 0].mean()
    ok2 = diff < 1e-6 and abs(small["error"] / exact - 1) < 0.02
    print(f"  確かめ 逆行列で戻した地図との最大の差 {diff:.1e}、誤差の理論値 {exact:.2%}  {'OK' if ok2 else 'NG'}")
    del H

    big, ok3 = run(planet128)
    for lang in ["ja", "en"]:
        plot(planet64, small, big, lang)
    print(f"\n確かめ: {'全部OK' if ok1 and ok2 and ok3 else 'NGあり'}")
