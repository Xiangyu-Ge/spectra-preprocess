#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
optosky_read.py — 奥谱天成（Optosky）地物光谱仪结果解析

奥谱天成软件的导出目录结构（实测 20260804–0810 伊犁州数据集）：

    <日期目录>/
        <名称>-txt-out/
            信息_<编号>.txt                 元数据
            <名称>-txt-out.txt              两列：波长(nm)  反射率
        <名称>-sli-out/
            <名称>-sli-out.hdr              ENVI 光谱库头
            <名称>-sli-out.sli              ENVI 光谱库（float32, BSQ）

要点（与 ASD 的差异，处理前必须知道）：
  1. 导出的数值**已经是反射率**（软件内部按「参考光谱校正值」除过白板），
     量级 0–1，不需要再做白板比值；白板实测记录本身也会出现在文件里，
     表现为全波段平坦、数值接近 0.9。
  2. 波长网格**非等间距**：283.58–2511.89 nm，约 5329 点，
     步长中位 0.39 nm，实际在 0.07–1.00 nm 间变化。
     因此 SG 平滑窗口必须按 nm 给定再换算成点数，不能照搬 ASD 的 11 点。
  3. 元数据里的经纬度常为 0.0E / 0.9999N，说明未接 GPS，不可用于定位。

命令行自检：
    python optosky_read.py <目录或 txt> [--meta]
"""

import argparse
import glob
import os
import re

import numpy as np

INFO_FIELDS = {
    "经度": "longitude", "纬度": "latitude", "积分时间": "integration",
    "参考光谱校正值": "reference_corr", "湿度": "humidity",
    "气温": "temperature", "气压": "pressure", "海拔": "altitude",
}


def read_spectrum_txt(path):
    """读奥谱天成两列文本，返回 (wavelength, reflectance)。"""
    wl, val = [], []
    with open(path, "r", encoding="utf-8", errors="replace") as f:
        for line in f:
            s = line.strip()
            if not s or s[0] in "#;%":
                continue
            parts = re.split(r"[\s,;\t]+", s)
            if len(parts) < 2:
                continue
            try:
                a, b = float(parts[0]), float(parts[1])
            except ValueError:
                continue
            wl.append(a)
            val.append(b)
    if len(wl) < 50:
        raise ValueError(f"可解析的数据点不足（{len(wl)}）：{path}")
    wl = np.asarray(wl)
    val = np.asarray(val, dtype=np.float64)
    order = np.argsort(wl)
    wl, val = wl[order], val[order]
    # 去除重复波长
    keep = np.concatenate([[True], np.diff(wl) > 0])
    return wl[keep], val[keep]


def read_info(path):
    """读 信息_*.txt 元数据，返回 dict。"""
    meta = {}
    if path is None or not os.path.exists(path):
        return meta
    txt = open(path, "r", encoding="utf-8", errors="replace").read()
    for zh, en in INFO_FIELDS.items():
        m = re.search(re.escape(zh) + r"\s*[:：]\s*([^\s]+)", txt)
        if m:
            meta[en] = m.group(1)
    return meta


def find_info(txt_path):
    """在光谱文件同目录找对应的 信息_*.txt。"""
    d = os.path.dirname(txt_path)
    base = os.path.basename(txt_path)
    m = re.search(r"(\d{8,14}(?:-\d+)?)", base)
    cands = glob.glob(os.path.join(d, "信息_*.txt"))
    if m:
        for c in cands:
            if m.group(1) in os.path.basename(c):
                return c
    return cands[0] if cands else None


def read_hdr(hdr_path):
    """解析 ENVI 头，返回 dict；wavelength 与 spectra_names 转为列表。"""
    h = {}
    txt = open(hdr_path, "r", encoding="utf-8", errors="replace").read()
    for key in ("samples", "lines", "bands", "data type", "interleave"):
        m = re.search(key + r"\s*=\s*(\S+)", txt)
        if m:
            h[key] = m.group(1)
    for key, out in (("wavelength", "wavelength"), ("spectra names", "names")):
        m = re.search(key + r"\s*=\s*\{(.*?)\}", txt, re.S)
        if m:
            body = m.group(1).strip()
            if out == "wavelength":
                h[out] = [float(x) for x in re.split(r"[,\s]+", body) if x]
            else:
                h[out] = [x.strip().strip("{}").strip() for x in body.split(",") if x.strip()]
    return h


def read_sli(sli_path):
    """
    读 ENVI 光谱库，返回 list of dict(name, wavelength, reflectance)。
    逐条光谱一组 (bands 个 float32)。
    """
    hdr_path = sli_path + ".hdr"
    if not os.path.exists(hdr_path):
        alt = os.path.splitext(sli_path)[0] + ".hdr"
        hdr_path = alt if os.path.exists(alt) else None
    if not hdr_path:
        raise ValueError(f"找不到 .hdr：{sli_path}")
    h = read_hdr(hdr_path)
    if h.get("data type", "4") != "4":
        raise ValueError(f"仅支持 float32 光谱库（data type=4），实为 {h.get('data type')}")
    wl = np.asarray(h.get("wavelength", []), dtype=float)
    nspec = int(h.get("lines", 1)) * int(h.get("bands", 1)) // max(len(wl), 1)
    names = h.get("names") or [f"spec{i}" for i in range(max(nspec, 1))]
    raw = np.fromfile(sli_path, dtype="<f4")
    if wl.size == 0:
        raise ValueError(f"头文件无 wavelength：{hdr_path}")
    n = wl.size
    cnt = raw.size // n
    out = []
    for i in range(cnt):
        out.append({
            "name": names[i] if i < len(names) else f"spec{i}",
            "wavelength": wl,
            "reflectance": raw[i * n:(i + 1) * n].astype(np.float64),
        })
    return out


def looks_like_white_panel(wl, v, nir=(780.0, 900.0)):
    """
    判断是否为白板记录：近红外区平坦且反射率接近 1。
    返回 (is_white, 依据字符串)
    """
    m = (wl >= nir[0]) & (wl <= nir[1])
    if m.sum() < 5:
        return False, "近红外区点数不足"
    seg = v[m]
    seg = seg[np.isfinite(seg)]
    if seg.size < 5:
        return False, "近红外区无有效值"
    level = float(np.median(seg))
    flat = float(np.nanmax(seg) - np.nanmin(seg))
    is_white = level > 0.7 and flat < 0.15
    return is_white, f"近红外中位 {level:.3f}，起伏 {flat:.3f}"


def discover(root):
    """
    扫描奥谱天成导出结构，返回记录列表：
        [{"path","kind","name","date_dir"}]
    kind: txt / sli
    """
    recs = []
    root = os.path.abspath(root)
    for dp, _dn, fns in os.walk(root):
        for fn in sorted(fns):
            low = fn.lower()
            full = os.path.join(dp, fn)
            if low.endswith(".txt"):
                if fn.startswith("信息_"):
                    continue
                if os.path.dirname(dp).endswith("-txt-out") or "-txt-out" in dp:
                    recs.append({"path": full, "kind": "txt",
                                 "name": os.path.splitext(fn)[0],
                                 "date_dir": _date_of(root, dp)})
            elif low.endswith(".sli"):
                recs.append({"path": full, "kind": "sli",
                             "name": os.path.splitext(fn)[0],
                             "date_dir": _date_of(root, dp)})
    return recs


def _date_of(root, dp):
    rel = os.path.relpath(dp, root)
    return rel.split(os.sep)[0] if rel != "." else ""


def main():
    ap = argparse.ArgumentParser(description="奥谱天成光谱文件自检")
    ap.add_argument("input")
    ap.add_argument("--meta", action="store_true", help="同时打印元数据")
    args = ap.parse_args()

    if os.path.isdir(args.input):
        recs = discover(args.input)
        print(f"发现 {len(recs)} 个光谱文件")
        for r in recs[:5]:
            print("  ", r["kind"], r["name"], "日期目录:", r["date_dir"])
        return

    if args.input.lower().endswith(".sli"):
        for s in read_sli(args.input):
            print(f"{s['name']}: {s['wavelength'].size} 点, "
                  f"{s['wavelength'][0]:.1f}-{s['wavelength'][-1]:.1f} nm")
        return

    wl, v = read_spectrum_txt(args.input)
    print(f"点数 {wl.size}, {wl[0]:.2f}-{wl[-1]:.2f} nm, 反射率 {v.min():.4f}-{v.max():.4f}")
    isw, why = looks_like_white_panel(wl, v)
    print(f"白板判定: {'是' if isw else '否'}（{why}）")
    if args.meta:
        info = find_info(args.input)
        print("元数据:", read_info(info) if info else "无")


if __name__ == "__main__":
    main()
