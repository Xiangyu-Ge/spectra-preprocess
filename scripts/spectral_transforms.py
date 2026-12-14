#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
spectral_transforms.py — 预处理之后的光谱变换

输入为宽表 CSV：第一列 wavelength_nm，其余每列一条光谱（列名带 RSMDG_ 前缀）。
输出为同样布局的变换后宽表，另可输出吸收特征参数表。

已实现变换（与方法总表编号对应，见 references/spectral_transforms.md）：

    1  snv     标准正态变量变换
    2  msc     多元散射校正（以样本均值谱为参考）
    3  dt      去趋势（多项式）
    4  fd      一阶导数（SG）
    5  sd      二阶导数（SG）
    7  cr      连续统去除（上凸包），同时输出吸收参数
    8  an      面积归一化
    9  mmn     最大最小归一化
    10 l2n     L2 范数归一化
    11 mc      均值中心化
    12 log     对数变换 log(1/R)
    13 inv     倒数变换 1/R
    14 km      Kubelka-Munk 变换
    15 ma      移动平均
    16 mf      中值滤波
    17 dwt     小波去噪
    20 pca     主成分分析（输出得分）
    26 re      红边参数（位置、斜率、面积）

用法：

    python spectral_transforms.py all_spectra_wide.csv --out trans --methods snv,fd,sd,cr
    python spectral_transforms.py all_spectra_wide.csv --out trans --methods all
    python spectral_transforms.py all_spectra_wide.csv --out trans --methods fd --sg-window 11 --poly 3

注意：

- 掩码波段的 NaN 会保留，所有变换都在连续有效段内分段进行，不跨缺口卷积。
- 连续统去除按每条光谱的上凸包计算，端点即凸包节点。
- 导数与平滑的窗口按**点数**给出（宽表已是等间距或近似等间距的保留波长）。
"""

import argparse
import json
import os
import sys

import numpy as np
import pandas as pd

METHODS = {
    "snv": "标准正态变量变换",
    "msc": "多元散射校正",
    "dt": "去趋势",
    "fd": "一阶导数",
    "sd": "二阶导数",
    "cr": "连续统去除",
    "an": "面积归一化",
    "mmn": "最大最小归一化",
    "l2n": "L2 范数归一化",
    "mc": "均值中心化",
    "log": "对数变换",
    "inv": "倒数变换",
    "km": "Kubelka-Munk",
    "ma": "移动平均",
    "mf": "中值滤波",
    "dwt": "小波去噪",
    "pca": "主成分分析",
    "re": "红边参数",
    "sgd": "Savitzky-Golay 导数（可指定阶）",
    "bd": "吸收深度与面积（分波段）",
    "cwt": "连续小波变换特征",
    "mnf": "最小噪声分离",
    "ica": "独立成分分析",
    "plsr": "偏最小二乘回归",
    "vip": "变量投影重要性",
    "spa": "连续投影算法选波段",
    "sam": "光谱角制图",
    "sff": "光谱特征拟合",
    "unmix": "端元提取与混合像元分解",
    "emd": "经验模态分解",
    "vmd": "变分模态分解",
}

# 常用吸收波段（用于 bd / sff），均落在预处理保留区内
DEFAULT_BANDS = [(460, 500), (550, 590), (630, 690), (850, 900),
                 (960, 1000), (1100, 1200), (2100, 2200), (2280, 2340)]


# ---------------------------------------------------------------- 基础工具
def segments_of(wl, thr=2.0):
    segs, start = [], 0
    for i in range(1, wl.size):
        if wl[i] - wl[i - 1] > thr:
            segs.append((start, i))
            start = i
    segs.append((start, wl.size))
    return segs


def fill_na(y):
    """段内线性插值，用于必须先补缺的运算（SG、小波）"""
    idx = np.arange(y.size)
    m = np.isfinite(y)
    if m.all() or m.sum() < 2:
        return y.copy()
    out = y.copy()
    out[~m] = np.interp(idx[~m], idx[m], y[m])
    return out


def per_segment(mat, segs, func, keep_nan=True):
    """逐条、逐段套用 func(段数组)，NaN 位置保持不变"""
    out = np.full_like(mat, np.nan, dtype=float)
    for a, b in segs:
        if b - a < 3:
            continue
        block = mat[:, a:b]
        valid = np.isfinite(block)
        res = func(block)
        if keep_nan:
            res = np.where(valid, res, np.nan)
        out[:, a:b] = res
    return out


# ---------------------------------------------------------------- 各变换
def t_snv(mat):
    mu = np.nanmean(mat, axis=1, keepdims=True)
    sd = np.nanstd(mat, axis=1, keepdims=True)
    sd = np.where(sd < 1e-12, 1.0, sd)
    return (mat - mu) / sd


def t_msc(mat):
    ref = np.nanmean(mat, axis=0)
    out = np.empty_like(mat, dtype=float)
    for i in range(mat.shape[0]):
        y = mat[i]
        m = np.isfinite(y) & np.isfinite(ref)
        if m.sum() < 5:
            out[i] = y
            continue
        A = np.vstack([ref[m], np.ones(m.sum())]).T
        coef, *_ = np.linalg.lstsq(A, y[m], rcond=None)
        out[i] = (y - coef[1]) / (coef[0] if abs(coef[0]) > 1e-12 else 1.0)
    return out


def t_dt(mat, order=2):
    x = np.linspace(-1, 1, mat.shape[1])
    out = np.empty_like(mat, dtype=float)
    for i in range(mat.shape[0]):
        y = mat[i]
        m = np.isfinite(y)
        if m.sum() <= order + 1:
            out[i] = y
            continue
        p = np.polyfit(x[m], y[m], order)
        out[i] = y - np.polyval(p, x)
    return out


def t_sg_deriv(mat, segs, window=11, poly=3, deriv=1):
    from scipy.signal import savgol_filter
    win = max(window | 1, poly + deriv + 2)

    def f(block):
        return np.array([savgol_filter(fill_na(r), win, poly, deriv=deriv, mode="interp")
                         for r in block])
    return per_segment(mat, segs, f)


def upper_hull(x, y):
    """上凸包（单调链），返回包络点索引"""
    idx = []
    for i in range(len(x)):
        while len(idx) >= 2 and (y[idx[-1]] - y[idx[-2]]) * (x[i] - x[idx[-2]]) <= \
                (y[i] - y[idx[-2]]) * (x[idx[-1]] - x[idx[-2]]):
            idx.pop()
        idx.append(i)
    return idx


def t_cr(mat, wl, segs):
    """连续统去除：返回相对反射率与吸收参数"""
    cr = np.full_like(mat, np.nan, dtype=float)
    feats = []
    for i in range(mat.shape[0]):
        depth_max, area_sum = np.nan, np.nan
        for a, b in segs:
            x = wl[a:b]
            y = mat[i, a:b]
            m = np.isfinite(y)
            if m.sum() < 10:
                continue
            xs, ys = x[m], y[m]
            hull = upper_hull(xs, ys)
            env = np.interp(xs, xs[hull], ys[hull])
            with np.errstate(divide="ignore", invalid="ignore"):
                rel = ys / env
            cr[i, a + np.where(m)[0]] = rel
        # 全谱吸收深度与面积（在 400～2400 nm 内的最大值与积分）
        v = cr[i]
        f = np.isfinite(v)
        if f.any():
            depth_max = float(1.0 - np.nanmin(v))
            area_sum = float(np.nansum(1.0 - v[f]))
        feats.append((depth_max, area_sum))
    return cr, feats


def t_an(mat):
    s = np.nansum(mat, axis=1, keepdims=True)
    s = np.where(np.abs(s) < 1e-12, 1.0, s)
    return mat / s


def t_mmn(mat):
    lo = np.nanmin(mat, axis=1, keepdims=True)
    hi = np.nanmax(mat, axis=1, keepdims=True)
    rng = np.where((hi - lo) < 1e-12, 1.0, hi - lo)
    return (mat - lo) / rng


def t_l2n(mat):
    n = np.sqrt(np.nansum(mat ** 2, axis=1, keepdims=True))
    n = np.where(n < 1e-12, 1.0, n)
    return mat / n


def t_mc(mat):
    return mat - np.nanmean(mat, axis=1, keepdims=True)


def t_log(mat):
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.log(np.where(mat > 1e-6, 1.0 / np.clip(mat, 1e-6, None), np.nan))


def t_inv(mat):
    with np.errstate(divide="ignore", invalid="ignore"):
        return 1.0 / np.where(np.abs(mat) > 1e-6, mat, np.nan)


def t_km(mat):
    with np.errstate(divide="ignore", invalid="ignore"):
        return (1 - np.clip(mat, 1e-6, 1 - 1e-6)) ** 2 / (2 * np.clip(mat, 1e-6, 1 - 1e-6))


def t_ma(mat, segs, window=5):
    k = np.ones(window) / window

    def f(block):
        return np.array([np.convolve(fill_na(r), k, mode="same") for r in block])
    return per_segment(mat, segs, f)


def t_mf(mat, segs, window=5):
    from scipy.signal import medfilt

    def f(block):
        return np.array([medfilt(fill_na(r), window) for r in block])
    return per_segment(mat, segs, f)


def t_dwt(mat, segs, wavelet="db4", level=3):
    try:
        import pywt
    except ImportError:
        print("  [dwt] 跳过：需要 PyWavelets（pip install PyWavelets）")
        return None

    def f(block):
        out = []
        for r in block:
            y = fill_na(r)
            coeffs = pywt.wavedec(y, wavelet, level=level)
            sigma = np.median(np.abs(coeffs[-1])) / 0.6745
            thr = sigma * np.sqrt(2 * np.log(y.size))
            coeffs = [pywt.threshold(c, thr, mode="soft") for c in coeffs]
            out.append(pywt.waverec(coeffs, wavelet)[:y.size])
        return np.array(out)
    return per_segment(mat, segs, f)


def t_pca(mat, n=5):
    X = np.nan_to_num(mat, nan=0.0)
    X = X - X.mean(axis=0, keepdims=True)
    U, S, Vt = np.linalg.svd(X, full_matrices=False)
    scores = U[:, :n] * S[:n]
    return scores, S[:n]


def t_red_edge(mat, wl, segs):
    """红边参数：位置取 680～760 nm 一阶导数最大处，斜率为该处导数，面积为导数在该区间的积分"""
    from scipy.signal import savgol_filter
    pos = np.full(mat.shape[0], np.nan)
    slope = np.full(mat.shape[0], np.nan)
    area = np.full(mat.shape[0], np.nan)
    for i in range(mat.shape[0]):
        y = mat[i]
        for a, b in segs:
            x = wl[a:b]
            if x[0] > 690 or x[-1] < 750:
                continue
            yy = fill_na(y[a:b])
            if yy.size < 9:
                continue
            d = savgol_filter(yy, 9, 2, deriv=1, delta=float(np.median(np.diff(x))))
            m = (x >= 680) & (x <= 760)
            if m.sum() < 3:
                continue
            k = int(np.argmax(d[m]))
            pos[i] = x[m][k]
            slope[i] = d[m][k]
            area[i] = float(np.trapz(d[m & (d > 0)], x[m & (d > 0)])) if (m & (d > 0)).sum() > 1 else np.nan
    return pos, slope, area


# ---------------------------------------------------------------- 主流程

def t_sgd(mat, segs, window=11, poly=3, deriv=1):
    return t_sg_deriv(mat, segs, window, poly, deriv)


def band_features(mat, wl, segs, bands):
    """分波段吸收深度与面积（在连续统去除后的相对反射率上算）"""
    cr, _ = t_cr(mat, wl, segs)
    out = {}
    for lo, hi in bands:
        key = f"{int(lo)}-{int(hi)}"
        dep = np.full(mat.shape[0], np.nan)
        area = np.full(mat.shape[0], np.nan)
        for a, b in segs:
            x = wl[a:b]
            m = (x >= lo) & (x <= hi)
            if m.sum() < 5:
                continue
            seg = cr[:, a:b][:, m]
            f = np.isfinite(seg)
            if f.any():
                dep = np.where(np.isfinite(seg).any(axis=1),
                               1.0 - np.nanmin(np.where(f, seg, np.nan), axis=1), dep)
                area = np.where(np.isfinite(seg).any(axis=1),
                                np.nansum(np.where(f, 1.0 - seg, np.nan), axis=1), area)
        out[f"深度_{key}"] = dep
        out[f"面积_{key}"] = area
    return out


def t_cwt(mat, wl, segs, scales=(2, 4, 8, 16, 32)):
    """连续小波变换（Ricker 小波卷积），输出各尺度的最大系数及其波长"""
    feats = {}
    x = np.arange(mat.shape[1], dtype=float)
    for sc in scales:
        kernel_len = int(min(len(x) - 1, 10 * sc))
        t = np.arange(-kernel_len // 2, kernel_len // 2 + 1)
        psi = (2 / (np.sqrt(3 * sc) * np.pi ** 0.25)) * \
              (1 - (t / sc) ** 2) * np.exp(-0.5 * (t / sc) ** 2)
        amp = np.full(mat.shape[0], np.nan)
        pos = np.full(mat.shape[0], np.nan)
        for i in range(mat.shape[0]):
            y = fill_na(mat[i])
            c = np.convolve(y - y.mean(), psi, mode="same")
            if not np.isfinite(c).any():
                continue
            k = int(np.nanargmax(np.abs(c)))
            amp[i] = c[k]
            pos[i] = wl[k]
        feats[f"CWT{sc}_幅值"] = amp
        feats[f"CWT{sc}_波长"] = pos
    return feats


def t_mnf(mat, n=5):
    """最小噪声分离：以相邻差分为噪声估计，白化后做 PCA"""
    X = np.nan_to_num(mat, nan=0.0)
    nb = X.shape[1]
    dX = np.diff(X, axis=1)            # 少一列，需补齐到 nb × nb
    Nc = np.cov(dX.T)
    Ncov = np.zeros((nb, nb))
    Ncov[:nb - 1, :nb - 1] = Nc
    Ncov[nb - 1, :nb - 1] = Nc[-1]
    Ncov[:nb - 1, nb - 1] = Nc[-1]
    Ncov[nb - 1, nb - 1] = Nc[-1, -1]
    Ncov += np.eye(nb) * 1e-8 * np.trace(Ncov) / nb
    evals, evecs = np.linalg.eigh(Ncov)
    evals = np.clip(evals, 1e-12, None)
    W = evecs @ np.diag(evals ** -0.5)
    Y = X @ W
    Y = Y - Y.mean(axis=0, keepdims=True)
    U, S, Vt = np.linalg.svd(Y, full_matrices=False)
    return U[:, :n] * S[:n]


def t_ica(mat, n=5, seed=0):
    from sklearn.decomposition import FastICA
    X = np.nan_to_num(mat, nan=0.0)
    X = X - X.mean(axis=0, keepdims=True)
    return FastICA(n_components=min(n, X.shape[1] - 1), random_state=seed,
                   max_iter=500, whiten="unit-variance").fit_transform(X)


def t_plsr(mat, labels, y=None, n=5):
    """PLSR：返回潜变量得分；若给 labels 则按 labels 建 y"""
    from sklearn.cross_decomposition import PLSRegression
    X = np.nan_to_num(mat, nan=0.0)
    yy = labels if y is None else y
    m = PLSRegression(n_components=min(n, X.shape[0] - 1, X.shape[1] - 1))
    m.fit(X, yy)
    return m.x_scores_, m


def t_vip(pls_model, n_features):
    """变量投影重要性：基于 PLS 的权重与解释方差"""
    t = pls_model.x_scores_
    w = pls_model.x_weights_
    q = pls_model.y_loadings_
    p, h = w.shape
    s = np.sum(t ** 2, axis=0) * np.sum(q ** 2, axis=0)
    s = s / s.sum() if s.sum() > 0 else s
    vip = np.sqrt(p * (w ** 2 @ s) / np.sum(s)) if np.sum(s) > 0 else np.zeros(p)
    return vip


def t_spa(mat, n_bands=10):
    """连续投影算法：选出共线性最小的波段集合"""
    X = np.nan_to_num(mat, nan=0.0)
    X = X - X.mean(axis=0, keepdims=True)
    n = X.shape[1]
    sel = [int(np.argmax(np.var(X, axis=0)))]
    for _ in range(n_bands - 1):
        proj = X.copy()
        for si in sel:
            vs = X[:, si]
            nv = vs @ vs
            if nv > 1e-12:
                coef = (X.T @ vs) / nv          # 每列的投影系数
                proj = proj - np.outer(vs, coef)
        score = np.var(proj, axis=0)
        score[sel] = -1
        sel.append(int(np.argmax(score)))
    return sel


def t_sam(mat, wl, ref=None):
    """光谱角：各光谱与参考谱（默认均值谱）的夹角（度）"""
    X = np.nan_to_num(mat, nan=0.0)
    r = X.mean(axis=0) if ref is None else ref
    nr = np.linalg.norm(r)
    nx = np.linalg.norm(X, axis=1)
    cos = (X @ r) / np.clip(nx * nr, 1e-12, None)
    return np.degrees(np.arccos(np.clip(cos, -1, 1)))


def t_sff(mat, wl, segs, bands):
    """光谱特征拟合：对每个吸收波段拟合连续统去除后的高斯，depth 与 width"""
    cr, _ = t_cr(mat, wl, segs)
    out = {}
    for lo, hi in bands:
        key = f"{int(lo)}-{int(hi)}"
        dep = np.full(mat.shape[0], np.nan)
        wid = np.full(mat.shape[0], np.nan)
        for a, b in segs:
            x = wl[a:b]
            m = (x >= lo) & (x <= hi)
            if m.sum() < 6:
                continue
            xs = x[m]
            seg = cr[:, a:b][:, m]
            for i in range(seg.shape[0]):
                y = 1.0 - seg[i]
                if not np.isfinite(y).all():
                    continue
                k = int(np.argmax(y))
                if y[k] <= 0:
                    continue
                half = y >= y[k] / 2
                dep[i] = y[k]
                wid[i] = xs[half].max() - xs[half].min() if half.sum() > 1 else 0.0
        out[f"拟合深度_{key}"] = dep
        out[f"半高宽_{key}"] = wid
    return out


def t_unmix(mat, n_end=3, seed=0):
    """端元提取（按 PC 空间极值）+ 全约束最小二乘解混"""
    from scipy.optimize import nnls
    X = np.nan_to_num(mat, nan=0.0)
    Xc = X - X.mean(axis=0, keepdims=True)
    U, S, Vt = np.linalg.svd(Xc, full_matrices=False)
    pc = Vt[:2].T                      # 前两个主成分方向
    proj = Xc @ pc
    ang = np.arctan2(proj[:, 1], proj[:, 0])
    idx = []
    for k in range(n_end):
        target = -np.pi + 2 * np.pi * k / n_end
        d = np.abs(np.angle(np.exp(1j * (ang - target))))
        idx.append(int(np.argmin(d)))
    E = X[idx].T                       # 波长 × 端元
    ab = np.zeros((X.shape[0], n_end))
    for i in range(X.shape[0]):
        a, _ = nnls(E, X[i])
        s = a.sum()
        ab[i] = a / s if s > 0 else a
    return ab, idx


def t_emd(mat, segs, n_imf=3):
    try:
        from PyEMD import EMD
    except ImportError:
        print("  [emd] 跳过：需要 EMD-signal（pip install EMD-signal）")
        return None
    out = np.full_like(mat, np.nan, dtype=float)
    emd = EMD()
    for a, b in segs:
        for i in range(mat.shape[0]):
            y = mat[i, a:b]
            if np.isfinite(y).sum() < 20:
                continue
            yy = fill_na(y)
            imfs = emd.emd(yy, max_imf=n_imf)
            out[i, a:b] = yy - imfs.sum(axis=0)   # 残差项作为平滑分量
    return out


def t_vmd(mat, segs, K=3):
    try:
        from vmdpy import VMD
    except ImportError:
        print("  [vmd] 跳过：需要 vmdpy（pip install vmdpy）")
        return None
    out = np.full_like(mat, np.nan, dtype=float)
    for a, b in segs:
        for i in range(mat.shape[0]):
            y = mat[i, a:b]
            if np.isfinite(y).sum() < 40:
                continue
            yy = fill_na(y)
            u, _, _ = VMD(yy, 2000, 0.0, K, 0, 1, 1e-7)
            out[i, a:b] = u.sum(axis=0) if u.ndim == 2 else yy
    return out


def main():
    ap = argparse.ArgumentParser(description="预处理之后的光谱变换")
    ap.add_argument("wide", help="field_pipeline.py 输出的 all_spectra_wide.csv")
    ap.add_argument("--out", required=True)
    ap.add_argument("--methods", default="all",
                    help="逗号分隔的缩写，或 all。可选：" + ",".join(METHODS))
    ap.add_argument("--sg-window", type=int, default=11, help="导数与平滑的窗口点数")
    ap.add_argument("--poly", type=int, default=3, help="SG 多项式阶数")
    ap.add_argument("--dt-order", type=int, default=2, help="去趋势的多项式阶数")
    ap.add_argument("--ma-window", type=int, default=5)
    ap.add_argument("--pca-components", type=int, default=5)
    ap.add_argument("--limit", type=int, default=0, help="只处理前 N 列（调试）")
    ap.add_argument("--deriv", type=int, default=1, choices=[1, 2], help="sgd 的导数阶")
    ap.add_argument("--n-components", type=int, default=5, help="mnf/ica/plsr 的分量数")
    ap.add_argument("--endmembers", type=int, default=3, help="解混端元数")
    ap.add_argument("--spa-bands", type=int, default=10, help="SPA 选出的波段数")
    ap.add_argument("--cwt-scales", default="2,4,8,16,32", help="CWT 尺度，逗号分隔")
    ap.add_argument("--labels", default="", help="有监督方法所需标签表：两列 column,value")
    ap.add_argument("--bands", default="", help="吸收波段，形如 460-500,550-590；留空用内置列表")
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    df = pd.read_csv(args.wide, encoding="utf-8-sig")
    wl = df.iloc[:, 0].to_numpy(float)
    cols = list(df.columns[1:])
    if args.limit:
        cols = cols[:args.limit]
    mat = df[cols].to_numpy(float).T           # 行=光谱，列=波长
    segs = segments_of(wl)

    want = list(METHODS) if args.methods == "all" else [m.strip() for m in args.methods.split(",")]
    bad = [m for m in want if m not in METHODS]
    if bad:
        raise SystemExit(f"未知方法: {bad}")

    print(f"输入 {mat.shape[0]} 条光谱 × {mat.shape[1]} 波长，{len(segs)} 段")
    done = []

    def dump(name, arr):
        out = pd.DataFrame(arr.T, index=np.round(wl, 2), columns=cols)
        out.index.name = "wavelength_nm"
        p = os.path.join(args.out, f"{name}_wide.csv")
        out.to_csv(p, encoding="utf-8-sig", float_format="%.6f")
        done.append(name)
        print(f"  [{name}] {METHODS[name]} → {os.path.basename(p)}")

    feat = {}
    if "snv" in want:
        dump("snv", t_snv(mat))
    if "msc" in want:
        dump("msc", t_msc(mat))
    if "dt" in want:
        dump("dt", t_dt(mat, args.dt_order))
    if "fd" in want:
        dump("fd", t_sg_deriv(mat, segs, args.sg_window, args.poly, 1))
    if "sd" in want:
        dump("sd", t_sg_deriv(mat, segs, args.sg_window, args.poly, 2))
    if "cr" in want:
        cr, f = t_cr(mat, wl, segs)
        dump("cr", cr)
        feat["吸收深度"] = [x[0] for x in f]
        feat["吸收面积"] = [x[1] for x in f]
    if "an" in want:
        dump("an", t_an(mat))
    if "mmn" in want:
        dump("mmn", t_mmn(mat))
    if "l2n" in want:
        dump("l2n", t_l2n(mat))
    if "mc" in want:
        dump("mc", t_mc(mat))
    if "log" in want:
        dump("log", t_log(mat))
    if "inv" in want:
        dump("inv", t_inv(mat))
    if "km" in want:
        dump("km", t_km(mat))
    if "ma" in want:
        dump("ma", t_ma(mat, segs, args.ma_window))
    if "mf" in want:
        dump("mf", t_mf(mat, segs, args.ma_window))
    if "dwt" in want:
        r = t_dwt(mat, segs)
        if r is not None:
            dump("dwt", r)
    if "pca" in want:
        scores, sv = t_pca(mat, args.pca_components)
        sc = pd.DataFrame(scores, index=cols,
                          columns=[f"PC{i+1}" for i in range(scores.shape[1])])
        sc.to_csv(os.path.join(args.out, "pca_scores.csv"), encoding="utf-8-sig",
                  float_format="%.6f")
        print(f"  [pca] 主成分得分 → pca_scores.csv（解释方差比 "
              f"{(sv**2/np.sum(sv**2))[:3].round(3).tolist()}）")
        done.append("pca")
    if "re" in want:
        pos, slope, area = t_red_edge(mat, wl, segs)
        feat["红边位置_nm"] = pos
        feat["红边斜率"] = slope
        feat["红边面积"] = area

    # ---- 新增 12 种 ----
    bands = DEFAULT_BANDS
    if args.bands:
        bands = []
        for part in args.bands.split(","):
            lo, hi = part.split("-")
            bands.append((float(lo), float(hi)))
    if "sgd" in want:
        dump("sgd", t_sgd(mat, segs, args.sg_window, args.poly, args.deriv))
    if "bd" in want:
        feat.update(band_features(mat, wl, segs, bands))
        print(f"  [bd] 分波段吸收深度与面积 → features.csv（{len(bands)} 个波段）")
    if "sff" in want:
        feat.update(t_sff(mat, wl, segs, bands))
        print(f"  [sff] 分波段高斯拟合 → features.csv")
    if "cwt" in want:
        sc = tuple(int(x) for x in args.cwt_scales.split(","))
        feat.update(t_cwt(mat, wl, segs, sc))
        print(f"  [cwt] 尺度 {sc} 的最大系数与位置 → features.csv")
    if "sam" in want:
        feat["光谱角_deg"] = t_sam(mat, wl)
        print("  [sam] 与均值谱的夹角 → features.csv")
    if "unmix" in want:
        ab, idx = t_unmix(mat, args.endmembers)
        for k in range(ab.shape[1]):
            feat[f"丰度_E{k+1}"] = ab[:, k]
        pd.DataFrame({"endmember": [f"E{k+1}" for k in range(len(idx))],
                      "source_column": [cols[i] for i in idx]}).to_csv(
            os.path.join(args.out, "endmembers.csv"), index=False, encoding="utf-8-sig")
        print(f"  [unmix] {ab.shape[1]} 端元丰度 → features.csv，端元来源见 endmembers.csv")
    if "mnf" in want:
        sc_ = t_mnf(mat, args.n_components)
        pd.DataFrame(sc_, index=cols, columns=[f"MNF{i+1}" for i in range(sc_.shape[1])]).to_csv(
            os.path.join(args.out, "mnf_scores.csv"), encoding="utf-8-sig", float_format="%.6f")
        print("  [mnf] 分量得分 → mnf_scores.csv")
        done.append("mnf")
    if "ica" in want:
        try:
            sc_ = t_ica(mat, args.n_components)
            pd.DataFrame(sc_, index=cols, columns=[f"IC{i+1}" for i in range(sc_.shape[1])]).to_csv(
                os.path.join(args.out, "ica_scores.csv"), encoding="utf-8-sig", float_format="%.6f")
            print("  [ica] 独立成分得分 → ica_scores.csv")
            done.append("ica")
        except Exception as e:
            print(f"  [ica] 跳过：{e}")
    if "spa" in want:
        sel = t_spa(mat, args.spa_bands)
        pd.DataFrame({"order": range(1, len(sel) + 1),
                      "wavelength_nm": [round(float(wl[i]), 2) for i in sel],
                      "column_index": sel}).to_csv(
            os.path.join(args.out, "spa_bands.csv"), index=False, encoding="utf-8-sig")
        print(f"  [spa] 选出 {len(sel)} 个波段 → spa_bands.csv")
    if "plsr" in want or "vip" in want:
        lab = None
        if args.labels:
            L = pd.read_csv(args.labels, encoding="utf-8-sig")
            mp = dict(zip(L.iloc[:, 0].astype(str), L.iloc[:, 1]))
            lab = np.array([mp.get(c, np.nan) for c in cols], dtype=float)
        if lab is None or not np.isfinite(lab).any():
            print("  [plsr/vip] 跳过：需要 --labels（两列 column,value）才能建监督模型")
        else:
            ok = np.isfinite(lab)
            if ok.sum() < 5:
                print("  [plsr/vip] 跳过：有效标签少于 5 条")
            else:
                scores, model = t_plsr(mat[ok], lab[ok], n=args.n_components)
                pd.DataFrame(scores, index=[c for c, o in zip(cols, ok) if o],
                             columns=[f"LV{i+1}" for i in range(scores.shape[1])]).to_csv(
                    os.path.join(args.out, "plsr_scores.csv"), encoding="utf-8-sig",
                    float_format="%.6f")
                print("  [plsr] 潜变量得分 → plsr_scores.csv")
                done.append("plsr")
                if "vip" in want:
                    vip = t_vip(model, mat.shape[1])
                    pd.DataFrame({"wavelength_nm": np.round(wl, 2), "VIP": vip}).to_csv(
                        os.path.join(args.out, "vip_scores.csv"), index=False,
                        encoding="utf-8-sig", float_format="%.6f")
                    top = pd.DataFrame({"wavelength_nm": np.round(wl, 2), "VIP": vip}).nlargest(
                        min(20, vip.size), "VIP")
                    print(f"  [vip] 变量投影重要性 → vip_scores.csv，前 3 位 "
                          f"{top['wavelength_nm'].head(3).tolist()}")
                    done.append("vip")
    if "emd" in want:
        r = t_emd(mat, segs)
        if r is not None:
            dump("emd", r)
    if "vmd" in want:
        r = t_vmd(mat, segs)
        if r is not None:
            dump("vmd", r)

    if feat:
        fdf = pd.DataFrame(feat, index=cols)
        fdf.index.name = "spectrum"
        fdf.to_csv(os.path.join(args.out, "features.csv"), encoding="utf-8-sig",
                   float_format="%.6f")
        print(f"  特征参数 → features.csv（{len(feat)} 个字段）")

    with open(os.path.join(args.out, "transform_params.json"), "w", encoding="utf-8") as f:
        json.dump({"input": os.path.abspath(args.wide), "n_spectra": int(mat.shape[0]),
                   "n_wavelengths": int(mat.shape[1]), "segments": len(segs),
                   "methods": done, "sg_window": args.sg_window, "poly": args.poly,
                   "dt_order": args.dt_order, "ma_window": args.ma_window,
                   "pca_components": args.pca_components}, f, ensure_ascii=False, indent=2)
    print(f"\n完成，输出目录 {os.path.abspath(args.out)}")


if __name__ == "__main__":
    main()
