#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
field_pipeline.py — 地物光谱仪批量预处理主流程（ASD FieldSpec + 奥谱天成）

一条命令完成：读取 → 相对反射率 → 拼接台阶校正 → 噪声窗口剔除 → 孤立跳点剔除
             → 分段 SG 平滑 → 质控 → 导出。

======================================================================
野外 / 室内分叉（--scene）
======================================================================
野外（默认）：剔除水汽带，只校正 1000 nm 拼接；
              1830 nm 落在剔除带内，删除后无需校正。
室内：保留水汽带，1000 nm 与 1830 nm 两处拼接都必须校正。

拼接校正必须在比值之后（比值已抵消大部分台阶）、剔窗之前（需要两侧邻域数据）。

======================================================================
固定噪声窗口（本项目已锁定，两份仪器数据通用）
======================================================================
    剔除 1231–1479 nm   249 通道
    剔除 1731–2050 nm   320 通道
    剔除 2341–2500 nm   160 通道
    合计剔除 729，保留 1422 通道：
        350–1230 (881) + 1480–1730 (251) + 2051–2340 (290)

依据见 references/noise_windows.md。窗口按**波长**定义，与仪器无关；
SG 窗口也按波长（nm）给定后按各仪器实际步长换算成点数。

======================================================================
用法
======================================================================
    # ASD 目录（自动按白板配对）
    python field_pipeline.py D:\\data\\202604光谱 --out D:\\out

    # 奥谱天成导出目录（数值已是反射率，无需白板）
    python field_pipeline.py D:\\20260804-0810伊犁州光谱信息 --out D:\\out

    # 不剔除噪声窗口 / 不平滑
    python field_pipeline.py <输入> --out <输出> --noise-window none --sg-nm 0

    # 室内光谱
    python field_pipeline.py <室内数据> --out <输出> --scene lab

    # 自定义窗口
    python field_pipeline.py <输入> --out <输出> --noise-window 1231-1479,1731-2050

输出：
    spectra_txt/<作物>/<光谱名>.txt   单条反射率
    all_spectra.csv                   长表汇总
    all_spectra_wide.csv              宽表（--wide-csv）
    processing_log.csv                逐条参数与质控
    run_params.json                   本次运行参数
"""

import argparse
import json
import os
import re
import sys

import numpy as np

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, SCRIPT_DIR)

DEFAULT_WINDOWS = [(1231.0, 1479.0), (1731.0, 2050.0), (2341.0, 2500.0)]
CAUTION_RED_EDGE = (680.0, 760.0)

# 作物关键词（文件名优先，其次点位表）
CROP_KEYWORDS = {
    "小麦": ["wheat"], "玉米": ["corn", "maize"], "水稻": ["rice"],
    "高粱": ["sorg", "sorghum"], "大豆": ["soybean", "soy", "soja"],
}

QC = dict(refl_max=1.0, refl_min=0.005, r860_max=0.85,
          ref_neg_frac=0.02, min_valid_frac=0.60, wrap_tol=0.02)


# ---------------------------------------------------------------------------
# 参数解析
# ---------------------------------------------------------------------------
def parse_windows(spec):
    if spec is None or spec.lower() == "default":
        return list(DEFAULT_WINDOWS)
    if spec.lower() == "none":
        return []
    out = []
    for part in spec.split(","):
        part = part.strip()
        if not part:
            continue
        a, b = re.split(r"[-~]", part)
        out.append((float(a), float(b)))
    return out


def runs_of(keep):
    """把布尔掩码切成连续 True 段（左闭右开）。用于按保留波段分段。"""
    segs, start = [], None
    for i, k in enumerate(keep):
        if k and start is None:
            start = i
        elif not k and start is not None:
            segs.append((start, i))
            start = None
    if start is not None:
        segs.append((start, keep.size))
    return segs


def build_mask(wl, windows):
    m = np.zeros(wl.size, dtype=bool)
    for lo, hi in windows:
        m |= (wl >= lo) & (wl <= hi)
    return m



# ---------------------------------------------------------------------------
# 探测器拼接台阶校正 / 孤立跳点剔除
# ---------------------------------------------------------------------------
def _edge_value(wl, y, a, b, at):
    """在 [a,b] 区间拟合局部直线并外推到 at，用于扣除局部斜率。"""
    m = (wl >= a) & (wl <= b) & np.isfinite(y)
    if m.sum() < 3:
        return None
    coef = np.polyfit(wl[m] - at, y[m], 1)
    return float(np.polyval(coef, 0.0))


def splice_correct(wl, y, splices=(1000.0,), delta=8.0, skip=2.0, max_step=0.05):
    """
    探测器拼接台阶校正（ASD 全谱段：1000 nm 与 1830 nm）。

    以中间探测器段（SWIR1，1000～1830 nm）为基准，把 1000 nm 之前的 VNIR 段
    平移到与 SWIR1 相接，把 1830 nm 之后的 SWIR2 段平移到与 SWIR1 相接。

    台阶量的估计必须先去趋势：拼接点两侧往往正处在吸收带的陡变处（尤其 1830 nm
    紧邻 1900 nm 水汽带），直接取两侧中位数之差会把真实谱形误判为台阶。因此两侧
    各拟合一条局部直线并外推到拼接点，以两条外推值之差作为台阶量。

    幅度护栏：|台阶| > max_step 时不校正并记入告警，避免把真实吸收特征当作台阶
    整体平移整段光谱。

    野外模式只校 1000 nm：1830 nm 落在 1731～2050 剔除带内，删除后台阶不存在。
    室内模式两处都校：水汽带保留，1830 nm 台阶需要显式消除。
    """
    out = np.array(y, dtype=float, copy=True)
    steps = {}
    for i, sp in enumerate(splices):
        if sp < wl[0] or sp > wl[-1]:
            continue
        L = _edge_value(wl, out, sp - delta, sp - skip, sp)
        R = _edge_value(wl, out, sp + skip, sp + delta, sp)
        if L is None or R is None:
            continue
        step = R - L
        if abs(step) > max_step:
            steps[int(sp)] = f"{step:+.4f}(超限未校正)"
            continue
        steps[int(sp)] = round(step, 6)
        if i == 0:
            out[wl < sp] += step
        else:
            out[wl >= sp] -= step
    return out, steps


def despike(y, segs, k=6.0, floor=0.002, width=5):
    """
    孤立跳点剔除，只在连续有效段内进行。

    判据 |y - medfilt(y, width)| > max(k*MAD, floor)。
    连续 >= 3 个通道命中不判坏点，视为真实窄吸收特征。
    命中点用邻域有效值线性插值替换。返回 (修复后数组, 命中点数)。
    """
    from scipy.signal import medfilt
    out = np.array(y, dtype=float, copy=True)
    n_hit = 0
    for a, b in segs:
        seg = out[a:b]
        valid = np.isfinite(seg)
        if valid.sum() < width + 2:
            continue
        idx = np.arange(seg.size)
        tmp = seg.copy()
        if not valid.all():
            tmp[~valid] = np.interp(idx[~valid], idx[valid], seg[valid])
        base = medfilt(tmp, width)
        r = tmp - base
        mad = 1.4826 * np.nanmedian(np.abs(r - np.nanmedian(r)))
        thr = max(k * mad, floor)
        hit = np.abs(r) > thr
        for s0, e0 in runs_of(hit):
            if e0 - s0 >= 3:
                hit[s0:e0] = False
        if not hit.any():
            continue
        good = (~hit) & valid
        if good.sum() < 3:
            continue
        seg[hit] = np.interp(idx[hit], idx[good], seg[good])
        out[a:b] = seg
        n_hit += int(hit.sum())
    return out, n_hit


def split_segments(wl, min_gap_nm=2.0, step_mult=5.0):
    """
    按波长缺口切连续段（左闭右开）。
    阈值取 max(min_gap_nm, step_mult × 中位步长)：
    真实的数据缺口是被剔除的噪声窗口（宽 160–320 nm），远大于该阈值；
    而奥谱天成的步长在 0.07–1.00 nm 间波动，不能用 1.5 倍中位步长判缺口。
    """
    if wl.size < 2:
        return [(0, wl.size)]
    step = float(np.median(np.diff(wl)))
    thr = max(min_gap_nm, step_mult * step)
    segs, start = [], 0
    for i in range(1, wl.size):
        if wl[i] - wl[i - 1] > thr:
            segs.append((start, i))
            start = i
    segs.append((start, wl.size))
    return segs


def sg_per_segment(y, segs, wl, sg_nm, poly):
    """按时长换算窗口点数，逐段独立平滑（绝不跨缺口卷积）"""
    from scipy.signal import savgol_filter
    out = y.copy()
    if sg_nm <= 0:
        return out, []
    step = float(np.median(np.diff(wl)))
    win = int(round(sg_nm / step))
    if win % 2 == 0:
        win += 1
    win = max(win, poly + 2 + (poly % 2 == 0))
    info = []
    for a, b in segs:
        seg = out[a:b]
        w = min(win, (b - a) - (1 - (b - a) % 2))
        if w < poly + 2 or w <= 1:
            info.append((a, b, 0))
            continue
        if w % 2 == 0:
            w -= 1
        valid = np.isfinite(seg)
        if valid.sum() < w:
            info.append((a, b, 0))
            continue
        # 段内若有 NaN，先线性内插再平滑，平滑后还原 NaN
        tmp = seg.copy()
        if not valid.all():
            idx = np.arange(seg.size)
            tmp[~valid] = np.interp(idx[~valid], idx[valid], seg[valid])
        sm = savgol_filter(tmp, w, poly, mode="interp")
        sm[~valid] = np.nan
        out[a:b] = sm
        info.append((a, b, w))
    return out, info


# ---------------------------------------------------------------------------
# 仪器读取
# ---------------------------------------------------------------------------
def load_records(source, instrument):
    """读取指定文件或目录，统一返回反射率。"""
    from asd_read import read_asd
    from optosky_read import discover, read_spectrum_txt, read_sli

    single = os.path.abspath(source) if os.path.isfile(source) else None
    root = os.path.dirname(single) if single else source
    asd_paths = []
    if instrument in ("auto", "asd"):
        for dp, _dirs, files in os.walk(root):
            asd_paths.extend(os.path.join(dp, name) for name in sorted(files)
                             if name.lower().endswith((".asd", ".asd.txt")))
        if single:
            asd_paths = [path for path in asd_paths if path == single]

    opt_sources = []
    if instrument in ("auto", "optosky"):
        opt_sources = [item for item in discover(root)
                       if not item["path"].lower().endswith(".asd.txt")
                       and (single is None or item["path"] == single)]
        if (instrument == "optosky" and single and not opt_sources
                and single.lower().endswith(".txt") and not single.lower().endswith(".asd.txt")):
            opt_sources = [{"path": single, "kind": "txt", "name": os.path.splitext(os.path.basename(single))[0],
                            "date_dir": ""}]
    if asd_paths and opt_sources:
        raise SystemExit("检测到两种仪器，请分别指定 --instrument asd 或 --instrument optosky，并使用不同输出目录。")

    records = []
    for path in asd_paths:
        name = os.path.basename(path)
        try:
            if name.lower().endswith(".asd.txt"):
                name = name[:-len(".asd.txt")]
                wl, values = read_spectrum_txt(path)
                kind = "asd_ascii_reflectance"
            else:
                name = os.path.splitext(name)[0]
                data = read_asd(path)
                wl, values = data["wavelength"], data["reflectance"]
                if values is None:
                    raise ValueError("缺少内嵌白板参比，请使用已校正的 .asd.txt")
                kind = "asd_binary_target/reference"
            records.append(dict(name=name, path=path, wl=wl, values=values,
                                instrument="asd", input_kind=kind))
        except (ValueError, OSError) as error:
            records.append(dict(name=name, path=path, error=str(error)))

    for item in opt_sources:
        path, kind = item["path"], item["kind"]
        try:
            if kind == "sli":
                spectra = read_sli(path)
            else:
                wl, values = read_spectrum_txt(path)
                spectra = [dict(name=item["name"], wavelength=wl, reflectance=values)]
            for spectrum in spectra:
                records.append(dict(name=spectrum["name"], path=path, wl=spectrum["wavelength"],
                                    values=spectrum["reflectance"], instrument="optosky",
                                    input_kind=f"{kind}_reflectance"))
        except (ValueError, OSError, KeyError) as error:
            records.append(dict(name=item["name"], path=path, error=str(error)))
    return records


# ---------------------------------------------------------------------------
# 分类与质控
# ---------------------------------------------------------------------------
def crop_of(name, crop_map=None):
    low = name.lower()
    for zh, kws in CROP_KEYWORDS.items():
        if any(k in low for k in kws):
            return zh, "文件名"
    if crop_map:
        key = re.sub(r"\d{5}$", "", name)
        if name in crop_map:
            return crop_map[name], "点位表"
        if key in crop_map:
            return crop_map[key], "点位表(点位兜底)"
    return "未分类", "无法判定"


def band(y, wl, w):
    i = int(np.argmin(np.abs(wl - w)))
    return float(y[i]) if y.size else float("nan")


def qc_flags(wl, y, segs_info, windows, wrap_res):
    f = []
    valid = np.isfinite(y)
    nv = int(valid.sum())
    keep = ~build_mask(wl, windows) if windows else np.ones(wl.size, bool)
    expect = int(keep.sum())
    if expect and nv < QC["min_valid_frac"] * expect:
        f.append(f"有效通道不足{nv}/{expect}")
    s = y[valid]
    if s.size == 0:
        return ["全为缺失"]
    med = float(np.median(s))
    if med > QC["refl_max"] or med < QC["refl_min"]:
        f.append(f"反射率量级异常({med:.3f})")
    r860 = band(y, wl, 860)
    if np.isfinite(r860) and r860 > QC["r860_max"]:
        f.append(f"近红外过亮(R860={r860:.3f})")
    for a, b, tag in wrap_res:
        if tag:
            f.append(tag)
    return f or ["OK"]


def check_wraparound(y, segs, tol=QC["wrap_tol"]):
    """检出 SG 回绕缺陷：段尾 20 点与段首 20 点完全相同"""
    out = []
    for a, b in segs:
        if b - a < 40:
            continue
        seg = y[a:b]
        seg = seg[np.isfinite(seg)]
        if seg.size < 40 or float(np.nanstd(seg)) < 0.05:
            continue          # 平坦光谱（如白板）头尾本就接近，不判
        head = y[a:a + 20]
        tail = y[b - 20:b]
        if np.all(np.isfinite(head)) and np.all(np.isfinite(tail)):
            if np.nanmax(np.abs(head - tail)) < tol:
                out.append((a, b, f"疑似平滑回绕({a}-{b})"))
    return out


# ---------------------------------------------------------------------------
# 主流程
# ---------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description="地物光谱批量预处理（ASD + 奥谱天成）")
    ap.add_argument("input", help="输入目录或单文件")
    ap.add_argument("--out", required=True, help="输出目录")
    ap.add_argument("--instrument", default="auto", choices=["auto", "asd", "optosky"])
    ap.add_argument("--noise-window", dest="windows", default="default",
                    help="default | none | 1231-1479,1731-2050,2341-2500")
    ap.add_argument("--sg-nm", type=float, default=10.0, help="SG 窗口物理宽度（nm），0=不平滑")
    ap.add_argument("--sg-poly", type=int, default=3)
    ap.add_argument("--scene", default="field", choices=["field", "lab"],
                    help="field=野外光谱（剔除水汽带，只校正 1000 nm 拼接）"
                         " / lab=室内光谱（默认保留水汽带，按仪器校正两个拼接点）")
    ap.add_argument("--splice-delta", type=float, default=8.0,
                    help="拼接台阶估计的单侧半窗宽（nm）")
    ap.add_argument("--splice-max", type=float, default=0.05,
                    help="台阶量护栏，超过此值判为真实谱形、不做校正")
    ap.add_argument("--splice-points", dest="splice_points", default="",
                    help="手动指定拼接点，逗号分隔（如 1000,1900）；留空则按仪器与场景自动判定")
    ap.add_argument("--spike-k", type=float, default=6.0, help="跳点判据的 MAD 倍数")
    ap.add_argument("--spike-floor", type=float, default=0.002,
                    help="跳点判据的绝对下限（反射率）")
    ap.add_argument("--noise-floor", type=float, default=1e-4,
                    help="抖动容差，用于标记数字化的极小变化")
    ap.add_argument("--emit", default="both", choices=["per", "table", "both"],
                    help="输出形态：per=每条光谱一个文件；table=全部合并为一个表；both=两者都出")
    ap.add_argument("--table-format", dest="table_format", default="csv",
                    choices=["csv", "xlsx"],
                    help="合并表的格式。宽表一行一个波长、一列一条光谱；"
                         "xlsx 受 Excel 16384 列上限约束，光谱数超限时自动改出 csv")
    ap.add_argument("--wide-csv", action="store_true", help="（旧参数）等价于 --emit both")
    ap.add_argument("--limit", type=int, default=0, help="只处理前 N 条（调试）")
    ap.add_argument("--white-action", default="keep",
                    choices=["separate", "skip", "keep"],
                    help="平坦高反射记录（白板）的处理：separate 单独归档 / skip 丢弃 / keep 当普通光谱")
    args = ap.parse_args()

    emit_per = args.emit in ("per", "both")
    emit_table = args.emit in ("table", "both") or args.wide_csv
    windows = parse_windows(args.windows)
    if args.scene == "lab" and args.windows == "default":
        windows = []          # 室内光程短，水汽带是有效信息，默认不剔除
    # 命名前缀：按实际执行的步骤缩写拼接，原光谱名保持在后
    _parts = ["R"]                      # R 相对反射率
    _parts.append("S")                  # S 拼接台阶校正
    if windows:
        _parts.append("M")              # M 噪声窗口剔除
    _parts.append("D")                  # D 孤立跳点剔除
    if args.sg_nm > 0:
        _parts.append("G")              # G 分段 SG 平滑
    name_prefix = "".join(_parts)

    os.makedirs(args.out, exist_ok=True)
    source = os.path.abspath(args.input)
    root = source if os.path.isdir(source) else os.path.dirname(source)

    print(f"[读取] {root}  仪器={args.instrument}")
    recs = load_records(source, args.instrument)
    ok = [r for r in recs if "error" not in r]
    bad = [r for r in recs if "error" in r]
    if args.limit:
        ok = ok[:args.limit]
    print(f"  可读 {len(ok)} 条，读取失败 {len(bad)} 条")
    if bad:
        import pandas as pd
        pd.DataFrame(bad).to_csv(os.path.join(args.out, "read_errors.csv"),
                                 index=False, encoding="utf-8-sig")
    if not ok:
        raise SystemExit("没有可处理的光谱")

    if emit_table:
        grid = ok[0]["wl"]
        for record in ok[1:]:
            other = record["wl"]
            if other.shape != grid.shape or not np.allclose(other, grid, rtol=0, atol=1e-6):
                raise SystemExit(f"波长轴不一致：{record['path']}。请分组输出，或使用 --emit per。")

    per_inst = {}
    for r in ok:
        per_inst[r["instrument"]] = per_inst.get(r["instrument"], 0) + 1
    print(f"  仪器分布: {per_inst}")
    print(f"  命名前缀: {name_prefix}_（R相对反射率 S拼接校正 M噪声窗口 D跳点剔除 G平滑）")

    log, rows, cols_w, cols_n, wide, colmeta = [], [], [], [], {}, {}
    tdir = os.path.join(args.out, "spectra_txt")
    if emit_per:
        os.makedirs(tdir, exist_ok=True)

    kept_wl = None
    for k, r in enumerate(ok, 1):
        wl = np.asarray(r["wl"], dtype=float)
        y = np.asarray(r["values"], dtype=float)

        # 0) 拼接台阶校正：必须在比值之后（比值已抵消大部分台阶，剩下的是残余
        #    台阶），也必须在剔窗之前（需要 1000 nm 两侧的邻域数据）。
        y = y.copy()
        # ASD 全谱段拼接点在 1000 与 1830 nm；奥谱天成 ATP 系列在 1000 与 1900 nm
        second = 1900.0 if r["instrument"] == "optosky" else 1830.0
        if args.splice_points:
            splices = [float(x) for x in args.splice_points.split(",")]
        elif args.scene == "lab":
            splices = [1000.0, second]
        else:
            splices = [1000.0]        # 野外：第二个拼接点落在剔除带内，随剔除消失
        y, splice_steps = splice_correct(wl, y, splices, args.splice_delta,
                                         max_step=args.splice_max)

        # 1) 噪声窗口
        mask = build_mask(wl, windows)
        y[mask] = np.nan

        # 2) 孤立跳点剔除：只在保留段内做，剔除区没有可修的对象
        segs = runs_of(~mask)
        y, n_spike = despike(y, segs, args.spike_k, args.spike_floor)

        # 3) 分段 SG
        # 分段必须由「保留掩码」决定，不能只按波长缺口：
        # 掩码区的 NaN 若留在同一段内，SG 会先插值再卷积，等于跨噪声带平滑。
        y, sinfo = sg_per_segment(y, segs, wl, args.sg_nm, args.sg_poly)

        # 3) 质控
        wrap = check_wraparound(y, segs)
        flags = qc_flags(wl, y, segs, windows, wrap)
        crop, src = crop_of(r["name"])
        if r["instrument"] == "optosky":
            from optosky_read import looks_like_white_panel
            is_white, reason = looks_like_white_panel(wl, y)
            if is_white:
                if args.white_action == "skip":
                    continue
                if args.white_action == "separate":
                    crop, src = "白板", f"平坦高反射 {reason}"
                flags = [flag for flag in flags if flag != "OK"] + [f"疑似白板：{reason}"]

        if emit_per:
            out_dir = os.path.join(tdir, crop)
            os.makedirs(out_dir, exist_ok=True)
            _fi = open(os.path.join(out_dir, name_prefix + "_" + r["name"] + ".txt"),
                       "w", encoding="utf-8", newline="\n")
        else:
            _fi = None
        if _fi is not None:
            f = _fi
            f.write(f"# 源文件: {os.path.basename(r['path'])}\n")
            f.write(f"# 处理链: {name_prefix}\n")
            f.write(f"# 仪器: {r['instrument']}\n# 作物: {crop}（依据 {src}）\n")
            f.write(f"# 噪声窗口: {windows if windows else '未剔除'}\n")
            f.write(f"# SG: {args.sg_nm} nm / poly={args.sg_poly}\n")
            f.write(f"# 场景: {args.scene}　拼接台阶: {splice_steps or '未检出'}\n")
            f.write(f"# 跳点剔除: {n_spike} 个\n")
            f.write(f"# 质控: {'; '.join(flags)}\n")
            f.write("wavelength_nm\treflectance\n")
            for w, v in zip(wl, y):
                f.write(f"{w:.2f}\t{'' if not np.isfinite(v) else format(v, '.6f')}\n")
            _fi.close()

        log.append({
            "file": os.path.relpath(r["path"], root), "name": r["name"],
            "instrument": r["instrument"], "input_kind": r["input_kind"],
            "crop": crop, "crop_src": src,
            "n_points": int(wl.size), "n_valid": int(np.isfinite(y).sum()),
            "n_segments": len(sinfo), "scene": args.scene,
            "splice_step_1000": splice_steps.get(1000, ""),
            "splice_step_second": next((v for k, v in splice_steps.items() if k != 1000), ""),
            "n_spike": n_spike,
            "sg_window_samples": (f"{min(w for *_x, w in sinfo if w)}-{max(w for *_x, w in sinfo if w)}"
                                  if any(w for *_x, w in sinfo) else "0"),
            "flag": "; ".join(flags),
        })
        if kept_wl is None:
            kept_wl = wl[~build_mask(wl, windows)] if windows else wl
        if emit_table:
            _col = name_prefix + "_" + r["name"]
            wide[_col] = y[~build_mask(wl, windows)] if windows else y
            colmeta[_col] = (r["name"], crop)

        if k % 200 == 0 or k == len(ok):
            print(f"  ... {k}/{len(ok)}", flush=True)

    # 4) 汇总
    import pandas as pd
    df = pd.DataFrame(log)
    df.to_csv(os.path.join(args.out, "processing_log.csv"), index=False, encoding="utf-8-sig")
    if emit_table and kept_wl is not None and wide:
        tbl = pd.DataFrame(wide, index=np.round(kept_wl, 2))
        tbl.index.name = "wavelength_nm"
        ncol = tbl.shape[1]
        fmt = args.table_format
        if fmt == "xlsx" and ncol > 16000:
            print(f"  [提示] 光谱数 {ncol} 超过 Excel 16384 列上限，改为输出 csv")
            fmt = "csv"
        if fmt == "xlsx":
            out_tbl = os.path.join(args.out, "all_spectra_wide.xlsx")
            try:
                tbl.to_excel(out_tbl, sheet_name="spectra")
            except Exception as e:
                print(f"  [提示] xlsx 写入失败（{e}），改为输出 csv")
                fmt = "csv"
        if fmt == "csv":
            out_tbl = os.path.join(args.out, "all_spectra_wide.csv")
            tbl.to_csv(out_tbl, encoding="utf-8-sig", float_format="%.6f")
        print(f"  合并表: {os.path.basename(out_tbl)}  {tbl.shape[0]} 行 × {ncol} 列（一列一条光谱）")
        # 列名与作物对照
        pd.DataFrame({"column": list(wide.keys()),
                      "original": [colmeta.get(c, (c, ""))[0] for c in wide],
                      "crop": [colmeta.get(c, ("", "未分类"))[1] for c in wide]}).to_csv(
            os.path.join(args.out, "column_map.csv"), index=False, encoding="utf-8-sig")
    with open(os.path.join(args.out, "run_params.json"), "w", encoding="utf-8") as f:
        json.dump({
            "input": source, "instrument": args.instrument,
            "scene": args.scene, "noise_windows_nm": windows,
            "sg_window_nm": args.sg_nm,
            "sg_polyorder": args.sg_poly, "n_ok": len(ok), "n_failed": len(bad),
            "crops": df["crop"].value_counts().to_dict() if len(df) else {},
            "flags": df["flag"].value_counts().head(10).to_dict() if len(df) else {},
        }, f, ensure_ascii=False, indent=2)

    print("\n===== 完成 =====")
    if len(df):
        print(df["crop"].value_counts().to_string())
        nok = int((df["flag"] == "OK").sum())
        print(f"质控 OK {nok}/{len(df)}")
    print("输出目录:", os.path.abspath(args.out))


if __name__ == "__main__":
    main()
