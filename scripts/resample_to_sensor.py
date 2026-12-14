#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
resample_to_sensor.py — 将预处理后的地面光谱重采样到卫星传感器波段

方法：以卫星波段中心波长 ±FWHM/2 为窗口，按高斯型光谱响应函数加权平均。
默认波段表（references/band_configs/）：
  gf5_ahsi.csv   GF-5A/B AHSI 330 波段（中心波长约 5/10nm 间隔，可整表替换为
                 影像 .hdr 中的精确波长）
  zy1_ahsi.csv   资源一号02D/E/F AHSI 166 波段
  ohs32.csv      珠海一号 OHS 32 波段（400–1000nm）
  yili_11band.csv 伊犁项目 11 特征波段（含 GF-5 波段号，供波段提取步骤核对）

用法：
  python3 resample_to_sensor.py all_spectra_wide.csv --sensor gf5_ahsi --out resampled_gf5.csv
  python3 resample_to_sensor.py all_spectra_wide.csv --sensor yili_11band --out resampled_11.csv
  python3 resample_to_sensor.py all_spectra_wide.csv --bands my_bands.csv --out out.csv

注意：
- 输入 all_spectra_wide.csv 中噪声窗口（1231–1479、1731–2050、2341–2500 nm）为空缺(NaN)，重采样时
  自动跳过这些点；若某卫星波段完全落在水汽带内（典型：珠海一号 OHS 第 29 波段
  941.94 nm），该波段输出为空，脚本会显式告警，建模时应剔除或改用邻近波段。
- 内置波段中心为标称近似值，正式工作请用影像 .hdr 的精确波长整表替换。
"""

import argparse
import os
import sys

import numpy as np
import pandas as pd

BAND_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                        "..", "references", "band_configs")


def load_band_table(path):
    """波段表：列 wavelength_nm, fwhm_nm（可选 band_no 列）。"""
    df = pd.read_csv(path, comment="#")
    df.columns = [c.strip().lower() for c in df.columns]
    if "wavelength_nm" not in df.columns:
        # 允许首列无表头
        df = pd.read_csv(path, comment="#", header=None,
                         names=["wavelength_nm", "fwhm_nm"])
    if "fwhm_nm" not in df.columns:
        # 无 FWHM 时按传感器标称值估算
        df["fwhm_nm"] = np.where(df["wavelength_nm"] < 1000, 5.0, 10.0)
    return df


def gaussian_resample(wl, y, centers, fwhms):
    """高斯响应函数加权重采样。y 中 NaN（水汽带）自动跳过。"""
    out = np.full(len(centers), np.nan)
    for i, (c, f) in enumerate(zip(centers, fwhms)):
        sigma = f / 2.3548
        w = np.exp(-0.5 * ((wl - c) / sigma) ** 2)
        w *= np.isfinite(y)
        if w.sum() < 3:
            continue
        out[i] = np.nansum(w * y) / w.sum()
    return out


def main():
    ap = argparse.ArgumentParser(description="地面光谱重采样到卫星波段")
    ap.add_argument("spectra", help="field_pipeline.py --wide-csv 输出的 all_spectra_wide.csv")
    ap.add_argument("--sensor", choices=["gf5_ahsi", "zy1_ahsi", "ohs32", "yili_11band"],
                    help="使用内置波段表")
    ap.add_argument("--bands", help="自定义波段表 CSV（wavelength_nm,fwhm_nm）")
    ap.add_argument("--out", required=True, help="输出 CSV")
    args = ap.parse_args()

    if args.bands:
        bands = load_band_table(args.bands)
    elif args.sensor:
        bands = load_band_table(os.path.join(BAND_DIR, args.sensor + ".csv"))
    else:
        sys.exit("必须指定 --sensor 或 --bands")

    df = pd.read_csv(args.spectra)
    wl = df.iloc[:, 0].values.astype(float)
    centers = bands["wavelength_nm"].values.astype(float)
    fwhms = bands["fwhm_nm"].values.astype(float)

    res = pd.DataFrame({"wavelength_nm": centers, "fwhm_nm": fwhms})
    if "band_no" in bands.columns:
        res.insert(0, "band_no", bands["band_no"].values)
    for c in df.columns[1:]:
        res[c] = gaussian_resample(wl, df[c].values.astype(float), centers, fwhms)
    res.to_csv(args.out, index=False, float_format="%.6f")

    # 检查因地面端水汽带剔除（NaN）而无有效值的波段，并显式告警
    # 判据：该波段在**所有**光谱上均为空（整行 NaN）→ 空波段；
    #       仅部分光谱为空 → 逐光谱计数提示。
    band_nos = (bands["band_no"].values if "band_no" in bands.columns
                else np.arange(1, len(centers) + 1))
    spec_cols = list(res.columns[3:]) if "band_no" in res.columns else list(res.columns[2:])
    mat = res[spec_cols].to_numpy(dtype=float) if spec_cols else np.empty((len(centers), 0))
    n_spec = mat.shape[1]
    empty, partial = [], []
    for i in range(len(centers)):
        row = mat[i, :]
        n_nan = int(np.isnan(row).sum())
        if n_spec and n_nan == n_spec:
            empty.append(f"第{int(band_nos[i])}波段({centers[i]:.2f}nm)")
        elif n_nan:
            partial.append(f"第{int(band_nos[i])}波段({centers[i]:.2f}nm): "
                           f"{n_nan}/{n_spec} 条光谱为空")

    if empty:
        print(f"[警告] 以下 {len(empty)} 个波段因地面端水汽带剔除"
              f"(1350-1450,1800-1950nm) 在**全部**光谱上均无有效值：")
        for e in empty:
            print(f"        - {e}")
        print("       建模/光谱匹配时请剔除这些波段，或改用邻近波段。")
    if partial:
        print(f"[提示] 以下 {len(partial)} 个波段仅有部分光谱无有效值：")
        for p in partial[:10]:
            print(f"        - {p}")
        if len(partial) > 10:
            print(f"        …… 其余 {len(partial) - 10} 个见输出 CSV")

    print(f"重采样完成: {args.out}")
    print(f"  波段数: {len(centers)}, 光谱数: {n_spec}"
          + (f", 空波段数: {len(empty)}" if empty else ", 无空波段"))
    print("  注意：波段中心为标称值；正式工作请用影像 .hdr 中的精确波长整表替换后再重采样。")


if __name__ == "__main__":
    main()
