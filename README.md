# tss-sgl

Image reconstruction for the solar gravitational lens (SGL).
太陽重力レンズ(SGL)で撮った系外惑星の像を、計算で元の地図に戻す。

## What this is / これは何か

The SGL blurs an exoplanet's image with a point-spread function whose tail falls off only as `1/ρ`, so every measurement mixes light from the whole planet. Recovering the map is an inverse problem: deconvolution under very low signal-to-noise.

SGLのぼけ方は遠くでも `1/ρ` でしか弱まらないので、1点で測る明るさには惑星全体の光が混ざる。そこから地図を戻すのは、SN比のとても低い条件でのデコンボリューション(逆問題)になる。

## Plan / 進め方

| Phase | Goal | 中身 | Status / 状態 |
|---|---|---|---|
| 5-1 | Reproduce Figs. 4 and 5 of Toth & Turyshev (2021) | 論文の図を自分で再現する | Figures computed; differences from the paper still to be explained / 図の計算は済。論文との値の差の説明はこれから |
| 5-2 | Cross-check against other public SGL codes | 他のコードと突き合わせる | Not started / これから |
| 5-3 | Jointly estimate pointing errors and the map | 位置のずれと地図を同時に求める | Not started / これから |

Every figure in this repository states its conditions (distance, pixel count, SNR, noise model).
図には必ず条件(距離・画素数・SN比・ノイズの種類)を付ける。

## Results so far / ここまでの結果

Recovery of a made-up planet under the paper's Figure 4 conditions (128×128 pixels, 30 pc, 650 AU, SNR 50 in the observation, no filter). The SNR of the recovered map is 4.7; the paper reports 4.1. Code: `phase1/sgl_fig4.py`.
論文の図4の条件(128×128画素、30pc、650AU、観測のSN比50、フィルタなし)で、架空の惑星を戻した。戻した地図のSN比は4.7で、論文の値は4.1。

![Recovery under the Figure 4 conditions](figures/phase1_sgl_fig4_en.png)

How images are treated at the edges may explain part of the gap (`phase1/sgl_edges.py`), but the paper does not say which treatment it used.
差の一部は画面の端の扱いで説明できるかもしれない(`phase1/sgl_edges.py`)。論文がどちらの扱いかは書かれていないので、断定はしない。

Figure 5 conditions with a Wiener filter: `phase1/sgl_fig5.py`. All figures are in `figures/` (`_ja` and `_en`).
図5の条件とウィーナーフィルタは `phase1/sgl_fig5.py`。図はすべて `figures/` にある。

## Requirements

Python 3, NumPy, SciPy, matplotlib.

```
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/python phase1/sgl_fig4.py
```

## Use of AI / AIの利用

Parts of this repository are written with AI assistance (Claude). Each use is recorded in [`AI_USAGE.md`](AI_USAGE.md), and AI-written code is checked against problems with known answers before it is used.

## References

- Toth & Turyshev 2021, "Image recovery with the solar gravitational lens", [arXiv:2012.05477](https://arxiv.org/abs/2012.05477)
- Turyshev 2026, [arXiv:2606.14899](https://arxiv.org/abs/2606.14899)
- Toth & Turyshev 2023, [arXiv:2306.07832](https://arxiv.org/abs/2306.07832)

## License

MIT
