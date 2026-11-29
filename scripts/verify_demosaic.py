"""demosaic の動作検証スクリプト。

colour-demosaicing の Menon との一致確認と、各 CFA の CPSNR を測る。
検証用の依存は pyproject に入れていないので、次のように一時的に追加して実行する:

    uv run --with colour-demosaicing --with scikit-image python scripts/verify_demosaic.py
"""

import time

import numpy as np
from colour_demosaicing import demosaicing_CFA_Bayer_bilinear, demosaicing_CFA_Bayer_Menon2007
from skimage import data

from image_processing.demosaic import _masks, cfa_pattern, demosaic


def cpsnr(a, b, bd=8):
    a, b = a[bd:-bd, bd:-bd], b[bd:-bd, bd:-bd]
    return 10 * np.log10(1.0 / np.mean((a - b) ** 2))


imgs = {
    "astronaut": data.astronaut()[:, :, :3] / 255.0,
    "coffee": data.coffee()[:, :400, :3] / 255.0,
    "chelsea": data.chelsea()[:, :, :3] / 255.0,
}

for name, gt in imgs.items():
    h, w = (s - s % 4 for s in gt.shape[:2])
    gt = gt[:h, :w]
    ir_gt = 0.3 * gt.mean(axis=2) + 0.1  # 疑似 IR
    print(f"== {name} {gt.shape}")

    # Menon 一致確認
    m = _masks(gt[..., 0], cfa_pattern("rggb"))
    raw = sum(gt[..., i] * m[c] for i, c in enumerate("rgb"))
    ref = demosaicing_CFA_Bayer_Menon2007(raw, "RGGB")
    mine, _ = demosaic(raw, "rggb")
    print(f"  Menon max|diff| vs colour = {np.abs(ref - mine).max():.2e}")
    print(f"  bilinear(colour)          CPSNR = {cpsnr(demosaicing_CFA_Bayer_bilinear(raw, 'RGGB'), gt):.2f}")
    print(f"  Menon(colour)             CPSNR = {cpsnr(ref, gt):.2f}")

    for label, cfa, quad in [
        ("Bayer (Menon)", "rggb", False),
        ("Bayer RGBX", "rgxb", False),
        ("Quad Bayer", "rggb", True),
        ("Quad RGBX", "rxgb", True),
    ]:
        m = _masks(gt[..., 0], cfa_pattern(cfa, quad))
        raw = sum(gt[..., i] * m[c] for i, c in enumerate("rgb") if c in m)
        if "x" in m:
            raw = raw + ir_gt * m["x"]
        t = time.perf_counter()
        rgb, ir = demosaic(raw, cfa, quad)
        dt = time.perf_counter() - t
        rgb0, _ = demosaic(raw, cfa, quad, fc_size=0)
        s = f"  {label:<14} CPSNR = {cpsnr(rgb, gt):.2f} (fc off {cpsnr(rgb0, gt):.2f})"
        if ir is not None:
            s += f"  IR PSNR = {cpsnr(ir, ir_gt):.2f}"
        print(s + f"  [{dt * 1e3:.0f} ms]")

# IR 漏れ除去の確認: R,G,B に IR が 10% 漏れ、X に可視が 5% 漏れる
gt = imgs["astronaut"][:512, :512]
ir_gt = 0.3 * gt.mean(axis=2) + 0.1
mix = np.eye(4)
mix[:3, 3] = 0.10
mix[3, :3] = 0.05
m = _masks(gt[..., 0], cfa_pattern("rxgb", True))
tr = np.concatenate([gt, ir_gt[..., None]], axis=2)
meas = tr @ mix.T
raw = sum(meas[..., i] * m[c] for i, c in enumerate("rgbx"))
a, _ = demosaic(raw, "rxgb", True)
b, ir = demosaic(raw, "rxgb", True, ir_mix=mix)
print(f"== IR unmix: off {cpsnr(a, gt):.2f} / on {cpsnr(b, gt):.2f}, IR PSNR {cpsnr(ir, ir_gt):.2f}")

# phase_gain の確認: Quad 内サブ画素の感度差を与えて補正
pg = 1 + 0.05 * np.random.default_rng(0).standard_normal((4, 4))
m = _masks(gt[..., 0], cfa_pattern("rggb", True))
raw = sum(gt[..., i] * m[c] for i, c in enumerate("rgb"))
raw_d = raw * np.tile(pg, (128, 128))
a, _ = demosaic(raw_d, "rggb", True)
b, _ = demosaic(raw_d, "rggb", True, phase_gain=1 / pg)
print(f"== phase_gain: off {cpsnr(a, gt):.2f} / on {cpsnr(b, gt):.2f}")
