"""CFA 配列に応じて処理パイプラインを切り替えるデモザイク処理。

対応する CFA (入力は WB 補正済みの線形 RAW):
    - Bayer       : cfa="rggb" など             → Menon (2007) DDFAPD + リファイン
    - Bayer RGBX  : cfa="rgxb" など             → 疑似輝度 (PPID) ベースの汎用パイプライン
    - Quad Bayer  : cfa="rggb", quad=True       → 同上
    - Quad RGBX   : cfa="rxgb", quad=True など  → 同上

汎用パイプラインの段構成:
    ① 位相別ゲイン補正 (任意) → ①' IR 漏れの低域アンミキシング (任意)
    → ② 疑似輝度 L 生成 (X 位置の穴は方向補間) → ③ L 上の方向判定
    → ④ 色差 (C - L) の方向補間 → ⑤ 偽色抑制。X (IR) は RGB とは独立に補間して出力する。
"""

from typing import cast

import numpy as np
from scipy.ndimage import convolve, convolve1d, median_filter

from image_processing.image_processing import split_channels

_CH = "rgbx"


def cfa_pattern(cfa: str | np.ndarray = "rggb", quad: bool = False) -> np.ndarray:
    """CFA の 1 周期分のパターンを返す。

    Args:
        cfa: 2x2 配列を左上から行順に並べた文字列 (例: "rggb", "rgxb") または 2 次元のパターン配列。
        quad: True なら各画素を 2x2 に拡張して Quad 配列にする。

    Returns:
        "r", "g", "b", "x" からなる 2 次元配列。

    Raises:
        ValueError: パターンの形式や色名が不正な場合。
    """
    if isinstance(cfa, str):
        if len(cfa) != 4:
            raise ValueError(f"CFA 文字列は 4 文字 (2x2) で指定してください: {cfa}")
        p = np.array(list(cfa.lower())).reshape(2, 2)
    else:
        p = np.char.lower(np.asarray(cfa).astype(str))
    if p.ndim != 2:
        raise ValueError("CFA パターンは 2 次元配列で指定してください。")
    cs = set(p.ravel())
    if not cs <= set(_CH) or not {"r", "g", "b"} <= cs:
        raise ValueError(f"CFA パターンは r, g, b (+x) で構成してください: {sorted(cs)}")
    if quad:
        p = p.repeat(2, axis=0).repeat(2, axis=1)
    return p


def demosaic(
    raw: np.ndarray,
    cfa: str | np.ndarray = "rggb",
    quad: bool = False,
    phase_gain: np.ndarray | None = None,
    ir_mix: np.ndarray | None = None,
    fc_size: int = 3,
    refine: bool = True,
) -> tuple[np.ndarray, np.ndarray | None]:
    """WB 補正済み RAW をデモザイクして RGB 画像 (と IR 画像) を返す。

    Args:
        raw: 入力 RAW 画像 (H, W)。WB 補正済みの線形値。
        cfa: CFA パターン。cfa_pattern() と同じ指定方法。
        quad: True なら Quad 配列として扱う。
        phase_gain: CFA 1 周期と同じ形状の位相別ゲイン (Quad 内サブ画素の感度差補正)。None なら補正なし。
        ir_mix: R, G, B, X の順の 4x4 混色行列 M (観測 = M @ 真値)。None なら IR 漏れ除去なし。
        fc_size: 偽色抑制のメディアンサイズ。0 なら無効。Bayer (Menon) では使わない。
        refine: Bayer (Menon) のリファイン段を使うか。

    Returns:
        RGB 画像 (H, W, 3) と IR 画像 (H, W)。X 画素がない CFA では IR は None。

    Raises:
        ValueError: 引数の形状が CFA と合わない場合。
    """
    pat = cfa_pattern(cfa, quad)
    img = np.asarray(raw, dtype=np.float64)
    if img.ndim != 2:
        raise ValueError(f"raw は 2 次元配列で指定してください: {img.shape}")
    m = _masks(img, pat)

    if phase_gain is not None:
        g = np.asarray(phase_gain, dtype=np.float64)
        if g.shape != pat.shape:
            raise ValueError(f"phase_gain の形状 {g.shape} が CFA 周期 {pat.shape} と一致しません。")
        # subpix マスクは周期内の位置 (y, x) の行順に並ぶので、g.ravel() と順序が一致する
        mk = _masks(img, pat, subpix=True)
        img = img * sum(gi * mi for gi, mi in zip(g.ravel(), mk.values(), strict=True))

    if _is_bayer(pat):
        return _menon(img, m, refine), None

    n = max(pat.shape)
    k = _tent(n)
    if ir_mix is not None:
        if "x" not in m:
            raise ValueError("ir_mix は X 画素を含む CFA でのみ指定できます。")
        img = _unmix_ir(img, m, ir_mix, k)

    lum = _pseudo_lum(img, m, k, n)
    wh, wv = _dir_weights(lum, n)
    kl = _tent(2 * n)
    rgb = np.stack([lum + _interp_diff(img - lum, m[c], k, kl, wh, wv) for c in "rgb"], axis=-1)
    if fc_size > 1:
        rgb = _suppress_false_color(rgb, img, m, fc_size)

    ir = _nconv(img, m["x"], k, k) if "x" in m else None
    return rgb, ir


# ---------------------------------------------------------------------------
# 共通ヘルパー
# ---------------------------------------------------------------------------
def _masks(img: np.ndarray, pat: np.ndarray, subpix: bool = False) -> dict[str, np.ndarray]:
    """split_channels で色 (subpix=True なら周期内の位置) ごとの bool マスクを得る。"""
    return cast(dict[str, np.ndarray], split_channels(img, pat, full_size=True, subpix=subpix, as_mask=True))


def _is_bayer(pat: np.ndarray) -> bool:
    if pat.shape != (2, 2):
        return False
    d, a = {pat[0, 0], pat[1, 1]}, {pat[0, 1], pat[1, 0]}
    return (d == {"g"} and a == {"r", "b"}) or (a == {"g"} and d == {"r", "b"})


def _tent(r: int) -> np.ndarray:
    """長さ 2r-1 の三角カーネル (線形補間カーネル) を返す。"""
    t = r - np.abs(np.arange(-r + 1, r, dtype=np.float64))
    return t / t.sum()


def _sep(img: np.ndarray, ky: np.ndarray, kx: np.ndarray) -> np.ndarray:
    return convolve1d(convolve1d(img, ky, axis=0, mode="mirror"), kx, axis=1, mode="mirror")


def _nconv(img: np.ndarray, m: np.ndarray, ky: np.ndarray, kx: np.ndarray) -> np.ndarray:
    """マスク画素だけを使った正規化畳み込み。

    Args:
        img: 入力画像。
        m: 有効画素のマスク。
        ky: 縦方向カーネル。
        kx: 横方向カーネル。

    Returns:
        補間結果。カーネル内に有効画素がない位置は NaN。
    """
    mf = m.astype(np.float64)
    den = _sep(mf, ky, kx)
    num = _sep(img * mf, ky, kx)
    return np.divide(num, den, out=np.full_like(num, np.nan), where=den > 1e-9)


# ---------------------------------------------------------------------------
# 汎用パイプライン (Bayer RGBX / Quad Bayer / Quad RGBX)
# ---------------------------------------------------------------------------
def _unmix_ir(img: np.ndarray, m: dict[str, np.ndarray], mix: np.ndarray, k: np.ndarray) -> np.ndarray:
    """低域の混色量を M^-1 で推定し、各画素から差し引く (①')。"""
    mix = np.asarray(mix, dtype=np.float64)
    if mix.shape != (4, 4):
        raise ValueError(f"ir_mix は 4x4 行列で指定してください: {mix.shape}")
    mu = np.stack([_nconv(img, m[c], k, k) for c in _CH], axis=-1)
    tr = mu @ np.linalg.inv(mix).T
    out = img.copy()
    for i, c in enumerate(_CH):
        out[m[c]] += (tr[..., i] - mu[..., i])[m[c]]
    return out


def _pseudo_lum(img: np.ndarray, m: dict[str, np.ndarray], k: np.ndarray, n: int) -> np.ndarray:
    """RGB 画素から差分型 PPID で疑似輝度 L を作り、X 位置の穴を方向補間で埋める (②)。"""
    mu = {c: _nconv(img, m[c], k, k) for c in "rgb"}
    mu_l = (mu["r"] + mu["g"] + mu["b"]) / 3
    lum = np.zeros_like(img)
    ok = np.zeros(img.shape, dtype=bool)
    for c in "rgb":
        lum[m[c]] = (img + mu_l - mu[c])[m[c]]
        ok |= m[c]
    if ok.all():
        return lum

    one = np.ones(1)
    iso = _nconv(lum, ok, k, k)
    lh = _nconv(lum, ok, one, k)
    lv = _nconv(lum, ok, k, one)
    lh = np.where(np.isnan(lh), iso, lh)
    lv = np.where(np.isnan(lv), iso, lv)
    wh, wv = _dir_weights(np.where(ok, lum, iso), n)
    return np.where(ok, lum, wh * lh + wv * lv)


def _dir_weights(lum: np.ndarray, n: int) -> tuple[np.ndarray, np.ndarray]:
    """L の勾配から水平・垂直補間の重みを求める (③)。勾配が小さい方向ほど重みが大きい。"""
    d = np.array([1.0, 0.0, -1.0])
    b = np.ones(n + 1)
    dh = _sep(np.abs(convolve1d(lum, d, axis=1, mode="mirror")), b, b)
    dv = _sep(np.abs(convolve1d(lum, d, axis=0, mode="mirror")), b, b)
    eps = 1e-6 * max(float(np.abs(lum).max()), 1e-12)
    wh = 1.0 / (dh + eps) ** 2
    wv = 1.0 / (dv + eps) ** 2
    s = wh + wv
    return wh / s, wv / s


def _interp_diff(
    d: np.ndarray, m: np.ndarray, k: np.ndarray, kl: np.ndarray, wh: np.ndarray, wv: np.ndarray
) -> np.ndarray:
    """疎な色差 d = C - L を、水平・垂直に長いカーネルで補間して方向重みで合成する (④)。"""
    out = wh * _nconv(d, m, k, kl) + wv * _nconv(d, m, kl, k)
    out[m] = d[m]
    return out


def _suppress_false_color(rgb: np.ndarray, img: np.ndarray, m: dict[str, np.ndarray], size: int) -> np.ndarray:
    """色差 (R-G, B-G) にメディアンをかけて偽色を抑える (⑤)。実測画素の値は保持する。"""
    g = rgb[..., 1]
    out = rgb.copy()
    for i in (0, 2):
        out[..., i] = g + median_filter(rgb[..., i] - g, size=size, mode="mirror")
    for i, c in enumerate("rgb"):
        out[..., i][m[c]] = img[m[c]]
    return out


# ---------------------------------------------------------------------------
# Bayer: Menon (2007) DDFAPD
# ---------------------------------------------------------------------------
def _ch(img: np.ndarray, k: np.ndarray) -> np.ndarray:
    return convolve1d(img, k, axis=1, mode="mirror")


def _cv(img: np.ndarray, k: np.ndarray) -> np.ndarray:
    return convolve1d(img, k, axis=0, mode="mirror")


def _menon(img: np.ndarray, m: dict[str, np.ndarray], refine: bool) -> np.ndarray:
    """Menon (2007) の方向別補間 + 事後判定でデモザイクする。

    Args:
        img: Bayer RAW 画像。
        m: 色ごとのマスク。
        refine: リファイン段を使うか。

    Returns:
        RGB 画像 (H, W, 3)。
    """
    rm, gm, bm = m["r"], m["g"], m["b"]
    h0 = np.array([0.0, 0.5, 0.0, 0.5, 0.0])
    h1 = np.array([-0.25, 0.0, 0.5, 0.0, -0.25])

    # G の水平・垂直候補
    g = img * gm
    gh = np.where(gm, g, _ch(img, h0) + _ch(img, h1))
    gv = np.where(gm, g, _cv(img, h0) + _cv(img, h1))

    # 色差勾配で方向判定
    dh = np.where(gm, 0.0, img - gh)
    dv = np.where(gm, 0.0, img - gv)
    dh = np.abs(dh - np.pad(dh, ((0, 0), (0, 2)), mode="reflect")[:, 2:])
    dv = np.abs(dv - np.pad(dv, ((0, 2), (0, 0)), mode="reflect")[2:, :])
    kd = np.array(
        [
            [0, 0, 1, 0, 1],
            [0, 0, 0, 1, 0],
            [0, 0, 3, 0, 3],
            [0, 0, 0, 1, 0],
            [0, 0, 1, 0, 1],
        ],
        dtype=np.float64,
    )
    sh = convolve(dh, kd, mode="constant")
    sv = convolve(dv, kd.T, mode="constant")
    hor = sv >= sh
    g = np.where(hor, gh, gv)

    # R / B の補間
    r = img * rm
    b = img * bm
    rr = np.broadcast_to(rm.any(axis=1)[:, None], img.shape)
    br = np.broadcast_to(bm.any(axis=1)[:, None], img.shape)
    kb = np.array([0.5, 0.0, 0.5])

    r = np.where(gm & rr, g + _ch(r, kb) - _ch(g, kb), r)
    r = np.where(gm & br, g + _cv(r, kb) - _cv(g, kb), r)
    b = np.where(gm & br, g + _ch(b, kb) - _ch(g, kb), b)
    b = np.where(gm & rr, g + _cv(b, kb) - _cv(g, kb), b)
    r = np.where(bm, np.where(hor, b + _ch(r, kb) - _ch(b, kb), b + _cv(r, kb) - _cv(b, kb)), r)
    b = np.where(rm, np.where(hor, r + _ch(b, kb) - _ch(r, kb), r + _cv(b, kb) - _cv(r, kb)), b)

    if refine:
        r, g, b = _menon_refine(r, g, b, m, hor)
    return np.stack([r, g, b], axis=-1)


def _menon_refine(
    r: np.ndarray, g: np.ndarray, b: np.ndarray, m: dict[str, np.ndarray], hor: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Menon (2007) のリファイン段。判定方向に沿った色差の平滑化で G, R, B を補正する。"""
    rm, gm, bm = m["r"], m["g"], m["b"]
    f = np.ones(3) / 3

    def dsm(x: np.ndarray) -> np.ndarray:
        return np.where(hor, _ch(x, f), _cv(x, f))

    # R / B 位置の G を更新
    rg, bg = dsm(r - g), dsm(b - g)
    g = np.where(rm, r - rg, g)
    g = np.where(bm, b - bg, g)

    # G 位置の R / B を更新
    rr = np.broadcast_to(rm.any(axis=1)[:, None], g.shape)
    rc = np.broadcast_to(rm.any(axis=0)[None, :], g.shape)
    br = np.broadcast_to(bm.any(axis=1)[:, None], g.shape)
    bc = np.broadcast_to(bm.any(axis=0)[None, :], g.shape)
    kb = np.array([0.5, 0.0, 0.5])
    rg, bg = r - g, b - g
    r = np.where(gm & br, g + _cv(rg, kb), r)
    r = np.where(gm & bc, g + _ch(rg, kb), r)
    b = np.where(gm & rr, g + _cv(bg, kb), b)
    b = np.where(gm & rc, g + _ch(bg, kb), b)

    # B 位置の R、R 位置の B を更新
    rb = dsm(r - b)
    r = np.where(bm, b + rb, r)
    b = np.where(rm, r - rb, b)
    return r, g, b
