# tss-sgl

Image reconstruction for the solar gravitational lens (SGL).
太陽重力レンズ(SGL)で撮った系外惑星の像を、計算で元の地図に戻す。

## What this is / これは何か

The SGL blurs an exoplanet's image with a point-spread function whose tail falls off only as $1/\rho$, so every measurement mixes light from the whole planet. Recovering the map is an inverse problem: deconvolution under very low signal-to-noise.

SGLのぼけ方は遠くでも $1/\rho$ でしか弱まらないので、1点で測る明るさには惑星全体の光が混ざる。そこから地図を戻すのは、SN比のとても低い条件でのデコンボリューション(逆問題)になる。

## Plan / 進め方

| Phase | Goal | 中身 |
|---|---|---|
| 5-1 | Reproduce Figs. 4 and 5 of Toth & Turyshev (2021) | 論文の図を自分で再現する |
| 5-2 | Cross-check against other public SGL codes | 他のコードと突き合わせる |
| 5-3 | Jointly estimate pointing errors and the map | 位置のずれと地図を同時に求める |

Every figure in this repository states its conditions (distance, pixel count, SNR, noise model).
図には必ず条件(距離・画素数・SN比・ノイズの種類)を付ける。

## Status / 現在地

See [`進捗報告書.md`](進捗報告書.md) (in Japanese). / 進捗は [`進捗報告書.md`](進捗報告書.md) を見る。

## Requirements

Python 3, NumPy, SciPy, matplotlib.

## Use of AI / AIの利用

Parts of this repository are written with AI assistance (Claude). Each use is recorded in [`AI_USAGE.md`](AI_USAGE.md), and AI-written code is checked against problems with known answers before it is used.

## References

- Toth & Turyshev 2021, "Image recovery with the solar gravitational lens", [arXiv:2012.05477](https://arxiv.org/abs/2012.05477)
- Turyshev 2026, [arXiv:2606.14899](https://arxiv.org/abs/2606.14899)
- Toth & Turyshev 2023, [arXiv:2306.07832](https://arxiv.org/abs/2306.07832)

## License

MIT
