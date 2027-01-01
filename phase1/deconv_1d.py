"""
C5-P1 ① 1次元で「ぼかして、戻す」

20個の数字の列(1次元の「惑星」)をぼかし、ノイズを足し、行列の逆算で戻す。
フィルタも正則化も使わない、いちばん単純な戻し方。

    観測 y = H x + n        (H: ぼかしの行列、n: ノイズ)
    戻す x̂ = H⁻¹ y = x + H⁻¹ n

戻した地図の誤差は H⁻¹ n だけなので、ノイズが H⁻¹ で何倍になるかが全て。
その倍率は理論で出せる(下の predict_error_std)。乱数で何千回も試した値と
理論が一致することを、このスクリプトの確かめにする。

実行:  .venv/bin/python phase1/deconv_1d.py
出力:  figures/phase1_deconv_1d_ja.png(日本語)、figures/phase1_deconv_1d_en.png(英語)
       figures/phase1_deconv_1d_gray_ja.png、_gray_en.png(数字を灰色の帯にした図)
"""

import os

import matplotlib.pyplot as plt
import numpy as np

# 図のフォントは macOS のヒラギノ(日本語版も英語版も同じ)。マイナス記号が豆腐にならないようにする
plt.rcParams["font.family"] = "Hiragino Sans"
plt.rcParams["axes.unicode_minus"] = False

# ============================================================
# 条件(図にもそのまま書く)
# ============================================================

N_PIXELS = 20           # 数字の個数
BLUR_SIGMA = 1.0        # ぼかしの幅(画素)。ガウス形
NOISE_LEVELS = [0.01, 0.02, 0.03, 0.04, 0.05]   # ノイズ(観測の平均の明るさに対する割合)
N_TRIALS = 5000         # 乱数で試す回数
SEED = 0                # 乱数の種(同じ図が毎回出るように固定)

FIG_PATH = os.path.join(os.path.dirname(__file__), "..", "figures", "phase1_deconv_1d_{lang}.png")


# ============================================================
# 1. 元の「惑星」を作る
# ============================================================

def make_signal(n):
    """
    1次元の架空の惑星を作る。海(0.3)、大陸(1.0)、明るい点(1.5)

    戻り値：
        長さ n の配列
    """
    x = np.full(n, 0.3)          # 海
    x[6:13] = 1.0                # 大陸
    x[15] = 1.5                  # 明るい点(雲など)
    return x


# ============================================================
# 2. ぼかしの行列を作る
# ============================================================

def make_blur_matrix(n, sigma):
    """
    ガウス形のぼかしを行列にする。

    H[i, j] = 画素 j の光が、画素 i にどれだけ入るか。
    各行の和を1にして、ぼかしても明るさの合計が(ほぼ)変わらないようにする。
    端の外は暗い(0)とみなす。

    引数：
        n     : 画素数
        sigma : ぼかしの幅(画素)

    戻り値：
        n×n の行列
    """
    i = np.arange(n)
    distance = i[:, None] - i[None, :]
    H = np.exp(-0.5 * (distance / sigma) ** 2)
    H /= H.sum(axis=1, keepdims=True)
    return H


# ============================================================
# 3. 観測する(ぼかし + ノイズ)
# ============================================================

def observe(H, x, noise_level, rng):
    """
    y = H x + n を作る。ノイズは白色ガウス。
    標準偏差 = noise_level × (ぼかした像の平均の明るさ)

    戻り値：
        (y, ノイズの標準偏差)
    """
    blurred = H @ x
    noise_std = noise_level * blurred.mean()
    y = blurred + rng.normal(0.0, noise_std, size=blurred.shape)
    return y, noise_std


# ============================================================
# 4. 戻す(逆行列。フィルタなし)
# ============================================================

def deconvolve(H, y):
    """
    H x̂ = y を解く。逆行列を作らずに連立方程式として解く(同じ答えで、誤差が小さい)。
    """
    return np.linalg.solve(H, y)


# ============================================================
# 5. 誤差の理論値
# ============================================================

def noise_gain(H):
    """
    ノイズが何倍に膨らむか(画素で平均した値)。

    誤差 e = H⁻¹ n。n の各成分が独立で標準偏差 σ なら、
    e の分散の平均 = σ² × trace((HᵀH)⁻¹) / N
    なので、倍率は sqrt(trace((HᵀH)⁻¹) / N)。
    """
    n = H.shape[0]
    return np.sqrt(np.trace(np.linalg.inv(H.T @ H)) / n)


def predict_error_std(H, noise_std):
    """戻した地図の誤差の標準偏差(理論値)"""
    return noise_std * noise_gain(H)


# ============================================================
# 確かめ
# ============================================================

def check_noiseless(H, x):
    """
    確かめ1: ノイズがなければ、完全に戻るはず(計算の丸め誤差だけ)
    """
    x_hat = deconvolve(H, H @ x)
    max_err = np.abs(x_hat - x).max()
    ok = max_err < 1e-10
    print(f"確かめ1 ノイズなしで戻す: 最大誤差 {max_err:.2e}  {'OK' if ok else 'NG'}")
    return ok


def measure_error_std(H, x, noise_level, n_trials, rng):
    """
    乱数で n_trials 回観測して戻し、誤差の標準偏差を測る。

    戻り値：
        (測った誤差の標準偏差, 理論値)
    """
    errors = []
    noise_std = None
    for _ in range(n_trials):
        y, noise_std = observe(H, x, noise_level, rng)
        errors.append(deconvolve(H, y) - x)
    measured = np.std(np.array(errors))
    return measured, predict_error_std(H, noise_std)


# ============================================================
# 表
# ============================================================

def print_table(H, x, rng):
    """
    ノイズの割合ごとに、誤差の理論値と測った値、SN比を並べる。
    SN比 = 平均の明るさ ÷ 誤差の標準偏差(ロードマップの試算と同じ定義)

    戻り値：
        確かめ2(理論と測定が3%以内で一致)が全部通ったか
    """
    print(f"\n条件: {N_PIXELS}画素、ぼかし σ={BLUR_SIGMA}画素(ガウス)、白色ガウスノイズ、フィルタなし、{N_TRIALS}回")
    print(f"ぼかしの行列の条件数 {np.linalg.cond(H):.1f}、ノイズの倍率(理論) {noise_gain(H):.2f}")
    print("-" * 72)
    print(f"{'ノイズ':>6} {'SNR_C':>7} {'誤差(理論)':>11} {'誤差(測定)':>11} {'ずれ':>7} {'SNR_R':>7}  確かめ2")
    print("-" * 72)

    all_ok = True
    for level in NOISE_LEVELS:
        measured, predicted = measure_error_std(H, x, level, N_TRIALS, rng)
        diff = measured / predicted - 1
        ok = abs(diff) < 0.03
        all_ok &= ok
        snr_c = 1 / level
        snr_r = x.mean() / measured
        print(f"{level:>6.0%} {snr_c:>7.0f} {predicted:>11.4f} {measured:>11.4f} {diff:>+7.1%} {snr_r:>7.2f}  {'OK' if ok else 'NG'}")
    print("-" * 72)
    return all_ok


# ============================================================
# 図
# ============================================================

# 図の文字。日本語版と英語版の2枚を出す
TEXT = {
    "ja": {
        "original": "元の惑星 x",
        "blurred": "ぼかした像 Hx(ノイズなし)",
        "title_a": "(a) 元の惑星とぼかした像",
        "pixel": "画素",
        "observed": "観測 y",
        "recovered": r"戻した地図 $H^{-1}y$",
        "title_bcd": "({panel}) ノイズ {level:.0%}(誤差の理論値 σ = {err:.2f})",
        "title_e": "(e) ぼかしの行列 H の特異値\n(各成分のノイズは 1/s 倍に膨らむ)",
        "mode": "成分(なめらか → 細かい模様)",
        "singular": "特異値 s",
        "theory": r"理論 $\sigma\sqrt{\mathrm{tr}((H^{T}H)^{-1})/N}$",
        "measured": "測定(1000回)",
        "mean": "平均の明るさ(SNR_R = 1)",
        "title_f": "(f) 戻した地図の誤差",
        "noise_axis": "ノイズ(観測の平均の明るさに対する %)",
        "error_axis": "誤差の標準偏差",
        "suptitle": "1次元の逆算(フィルタなし) — {n}画素、ガウスのぼかし σ = {sigma}画素、"
                    "条件数 {cond:.0f}、白色ガウスノイズ、乱数の種 {seed}",
    },
    "en": {
        "original": "original x",
        "blurred": "blurred Hx (no noise)",
        "title_a": "(a) original and blurred",
        "pixel": "pixel",
        "observed": "observed y",
        "recovered": r"recovered $H^{-1}y$",
        "title_bcd": "({panel}) noise {level:.0%} (predicted error σ = {err:.2f})",
        "title_e": "(e) singular values of H\n(noise in each mode is amplified by 1/s)",
        "mode": "mode (smooth → fine)",
        "singular": "singular value s",
        "theory": r"theory $\sigma\sqrt{\mathrm{tr}((H^{T}H)^{-1})/N}$",
        "measured": "measured (1000 trials)",
        "mean": "mean brightness (SNR_R = 1)",
        "title_f": "(f) error of the recovered map",
        "noise_axis": "noise (% of mean observed brightness)",
        "error_axis": "error std",
        "suptitle": "1D deconvolution without regularization — {n} pixels, Gaussian blur σ = {sigma} px, "
                    "cond(H) = {cond:.0f}, white Gaussian noise, seed {seed}",
    },
}


def plot(H, x, lang):
    """
    (a) 元とぼかした像  (b)(c)(d) ノイズ1%・3%・5%で戻した結果
    (e) ぼかしの行列の特異値  (f) ノイズの割合と誤差

    引数：
        lang : "ja" か "en"。図の中身は同じで、文字だけが変わる
    """
    t = TEXT[lang]
    # 日本語版と英語版で同じ乱数の結果を描くため、図ごとに種を固定し直す
    rng = np.random.default_rng(SEED)
    pixels = np.arange(N_PIXELS)
    fig, axes = plt.subplots(2, 3, figsize=(14, 8))

    # (a) 元とぼかした像
    ax = axes[0, 0]
    ax.step(pixels, x, where="mid", color="black", label=t["original"])
    ax.plot(pixels, H @ x, "o-", color="tab:blue", label=t["blurred"])
    ax.set_title(t["title_a"])
    ax.set_xlabel(t["pixel"])
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)

    # (b)(c)(d) 戻した結果(1回分)
    for ax, panel, level in zip([axes[0, 1], axes[0, 2], axes[1, 0]], "bcd", [0.01, 0.03, 0.05]):
        y, noise_std = observe(H, x, level, rng)
        x_hat = deconvolve(H, y)
        ax.step(pixels, x, where="mid", color="black", label=t["original"])
        ax.plot(pixels, y, ".", color="tab:blue", label=t["observed"])
        ax.plot(pixels, x_hat, "o-", color="tab:red", label=t["recovered"])
        err = predict_error_std(H, noise_std)
        ax.set_title(t["title_bcd"].format(panel=panel, level=level, err=err))
        ax.set_ylim(-1.5, 3.0)
        ax.set_xlabel(t["pixel"])
        ax.legend(fontsize=8, loc="upper left")
        ax.grid(True, alpha=0.3)

    # (e) 特異値: 小さい成分ほど、戻すときに大きく割られる
    ax = axes[1, 1]
    s = np.linalg.svd(H, compute_uv=False)
    ax.semilogy(np.arange(1, len(s) + 1), s, "o-", color="tab:purple")
    ax.set_title(t["title_e"])
    ax.set_xlabel(t["mode"])
    ax.set_ylabel(t["singular"])
    ax.grid(True, alpha=0.3, which="both")

    # (f) ノイズの割合と誤差: 理論の直線と乱数の測定
    ax = axes[1, 2]
    levels = np.array(NOISE_LEVELS)
    predicted = [predict_error_std(H, lv * (H @ x).mean()) for lv in levels]
    measured = [measure_error_std(H, x, lv, 1000, rng)[0] for lv in levels]
    ax.plot(levels * 100, predicted, "-", color="gray", label=t["theory"])
    ax.plot(levels * 100, measured, "o", color="tab:red", label=t["measured"])
    ax.axhline(x.mean(), color="black", ls=":", label=t["mean"])
    ax.set_title(t["title_f"])
    ax.set_xlabel(t["noise_axis"])
    ax.set_ylabel(t["error_axis"])
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)

    fig.suptitle(
        t["suptitle"].format(n=N_PIXELS, sigma=BLUR_SIGMA, cond=np.linalg.cond(H), seed=SEED),
        fontsize=11,
    )
    fig.tight_layout()
    path = FIG_PATH.format(lang=lang)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"図を保存: {os.path.normpath(path)}")


# ============================================================
# 灰色の帯の図: 数字を明るさ(黒 0 〜 白 1.5)にして並べる
# ============================================================

GRAY_PATH = os.path.join(os.path.dirname(__file__), "..", "figures", "phase1_deconv_1d_gray_{lang}.png")
GRAY_MAX = 1.5   # この明るさを白にする。0 より暗い値は黒、1.5 より明るい値は白に張り付く

GRAY_TEXT = {
    "ja": {
        "rows": ["元の惑星 x", "観測(ノイズなし)", "観測(ノイズ 1%)", "戻した地図(ノイズ 1%)",
                 "観測(ノイズ 5%)", "戻した地図(ノイズ 5%)"],
        "pixel": "画素",
        "title": "数字を灰色の濃さにした図(黒 = 0、白 = {vmax})。マスの数字が明るさ",
        "note": "0 より小さい値と {vmax} より大きい値は、黒と白に張り付けて描いた(数字はそのまま)。"
                "乱数は (b)・(d) と同じ。{n}画素、ガウスのぼかし σ = {sigma}画素、フィルタなし",
    },
    "en": {
        "rows": ["original x", "observed (no noise)", "observed (noise 1%)", "recovered (noise 1%)",
                 "observed (noise 5%)", "recovered (noise 5%)"],
        "pixel": "pixel",
        "title": "Values shown as gray levels (black = 0, white = {vmax}); numbers are the brightness",
        "note": "Values below 0 or above {vmax} are drawn as black or white (numbers unchanged). "
                "Same noise as panels (b) and (d). {n} pixels, Gaussian blur σ = {sigma} px, no filter",
    },
}


def plot_gray(H, x, lang):
    """
    20画素の数字を灰色の帯にして、上から
    元の惑星 / 観測(ノイズなし) / 観測と戻した地図(1%) / 観測と戻した地図(5%) を並べる。
    """
    t = GRAY_TEXT[lang]
    # plot() と同じ順に乱数を引く(1% → 3% → 5%)。3% は描かないが、引く順をそろえて同じノイズにする
    rng = np.random.default_rng(SEED)
    y1, _ = observe(H, x, 0.01, rng)
    observe(H, x, 0.03, rng)
    y5, _ = observe(H, x, 0.05, rng)
    rows = [x, H @ x, y1, deconvolve(H, y1), y5, deconvolve(H, y5)]

    fig, axes = plt.subplots(len(rows), 1, figsize=(13, 7.2))
    for ax, name, v in zip(axes, t["rows"], rows):
        ax.imshow(v[None, :], cmap="gray", vmin=0, vmax=GRAY_MAX, aspect="auto",
                  extent=(-0.5, N_PIXELS - 0.5, 0, 1))
        for k, val in enumerate(v):
            # 明るいマスには黒い字、暗いマスには白い字
            color = "black" if val > GRAY_MAX * 0.55 else "white"
            ax.text(k, 0.5, f"{val:.2f}", ha="center", va="center", fontsize=9, color=color)
        ax.set_yticks([])
        ax.set_ylabel(name, rotation=0, ha="right", va="center", fontsize=11)
        ax.set_xticks(range(N_PIXELS))
        ax.tick_params(axis="x", labelsize=8, length=0)
        # 画素の境目に細い線
        for k in range(1, N_PIXELS):
            ax.axvline(k - 0.5, color="tab:gray", lw=0.4)
    axes[-1].set_xlabel(t["pixel"])
    fig.suptitle(t["title"].format(vmax=GRAY_MAX), fontsize=12)
    fig.text(0.5, 0.01, t["note"].format(vmax=GRAY_MAX, n=N_PIXELS, sigma=BLUR_SIGMA),
             ha="center", fontsize=9, color="dimgray")
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    path = GRAY_PATH.format(lang=lang)
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"図を保存: {os.path.normpath(path)}")


# ============================================================
# メイン実行
# ============================================================

if __name__ == "__main__":
    rng = np.random.default_rng(SEED)
    x = make_signal(N_PIXELS)
    H = make_blur_matrix(N_PIXELS, BLUR_SIGMA)

    ok1 = check_noiseless(H, x)
    ok2 = print_table(H, x, rng)
    for lang in ["ja", "en"]:
        plot(H, x, lang)
        plot_gray(H, x, lang)

    print(f"\n確かめ: {'全部OK' if ok1 and ok2 else 'NGあり'}")
