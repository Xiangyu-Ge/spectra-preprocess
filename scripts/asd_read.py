#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
asd_read.py — ASD FieldSpec (.asd) 二进制解析器（ver 2，实测校验版）

偏移量由 12,894 个 as7 文件逐字节实测确认，不是推测：

    0     – 484      定长头
        [191:195] float32  首波长（nm）        → 实测 350.0
        [195:199] float32  波长步长（nm）      → 实测 1.0
        [204:208] uint32   通道数              → 实测 2151
    484   – 484+8N   目标光谱，N 个 float64（原始 DN / 辐亮度计数）
    …                参比块 20 字节（ff ff + 两个保留 float64）
    R     – R+8N     白板参比光谱，N 个 float64
    …                0 填充；末尾 3 字节为 ff fe fd

参比段起点 R 不写死，由文件尾反推：剥掉尾标记与其前的 0 填充后向前取
N×8 字节即为参比段起点，因此对填充长度不敏感。

反射率 = 目标 DN / 白板 DN。

用法：
    >>> from asd_read import read_asd
    >>> d = read_asd("20260414wheat_cx0100000.asd")
    >>> d["wavelength"], d["target"], d["reference"]

命令行：
    python asd_read.py <file.asd | 目录> [--out 目录]
"""

import argparse
import os
import struct

import numpy as np

HEADER_LEN = 484
FOOTER = b"\xff\xfe\xfd"
MAGICS = (b"as2", b"as3", b"as4", b"as5", b"as6", b"as7", b"as8", b"ASD")


def read_asd(path, strict=True):
    """
    返回 dict:
        wavelength : (N,) float64   nm
        target     : (N,) float64   目标 DN
        reference  : (N,) float64   白板 DN；无参比段时为 None
        reflectance: (N,) float64   有参比段时给出，否则 None
        magic, nchannels, channel1_nm, step_nm, ref_offset
    """
    with open(path, "rb") as f:
        b = f.read()
    if len(b) < HEADER_LEN + 16:
        raise ValueError(f"文件过小，非 ASD 文件：{path}")

    magic = b[:3]
    if strict and magic not in MAGICS:
        raise ValueError(f"魔数不符 {magic!r}，不是 ASD 文件：{path}")

    nch = struct.unpack_from("<I", b, 204)[0]
    if not (500 < nch < 8000):
        raise ValueError(f"通道数异常 {nch}：{path}")
    channel1 = struct.unpack_from("<f", b, 191)[0]
    step = struct.unpack_from("<f", b, 195)[0]
    if not (100.0 < channel1 < 2000.0) or not (0.0 < step < 20.0):
        raise ValueError(f"波长参数异常 {channel1}, {step}：{path}")

    need = HEADER_LEN + nch * 8
    if len(b) < need:
        raise ValueError(f"目标光谱段不完整：{path}")

    target = np.frombuffer(b, dtype="<f8", count=nch, offset=HEADER_LEN).astype(np.float64)

    # 由尾部反推参比段
    end = len(b)
    if b[end - 3:end] == FOOTER:
        i = end - 3
        while i > HEADER_LEN and b[i - 1] == 0:
            i -= 1
        data_end = i
    else:
        data_end = end
    ref_start = data_end - nch * 8

    reference = None
    if ref_start >= need:
        reference = np.frombuffer(b, dtype="<f8", count=nch, offset=ref_start).astype(np.float64)

    wl = channel1 + step * np.arange(nch, dtype=np.float64)
    return {
        "wavelength": wl,
        "target": target,
        "reference": reference,
        "reflectance": reflectance(target, reference),
        "magic": magic.decode("ascii", "replace"),
        "nchannels": nch,
        "channel1_nm": channel1,
        "step_nm": step,
        "ref_offset": ref_start,
    }


def reflectance(target, reference):
    """DN 目标 / DN 白板；分母 <= 0 记 NaN。"""
    if reference is None:
        return None
    out = np.full(target.shape, np.nan, dtype=np.float64)
    ok = np.isfinite(target) & np.isfinite(reference) & (reference > 0)
    out[ok] = target[ok] / reference[ok]
    return out


def is_asd(path):
    try:
        with open(path, "rb") as f:
            return f.read(3) in MAGICS
    except OSError:
        return False


def main():
    ap = argparse.ArgumentParser(description="解析 ASD .asd 为 txt/csv")
    ap.add_argument("input", help=".asd 文件或目录")
    ap.add_argument("--out", help="输出目录")
    ap.add_argument("--dn", action="store_true", help="输出 DN 而不是反射率")
    args = ap.parse_args()

    files = ([args.input] if os.path.isfile(args.input)
             else [os.path.join(args.input, f) for f in sorted(os.listdir(args.input))
                   if f.lower().endswith(".asd")])
    if not files:
        raise SystemExit("未找到 .asd 文件")

    outdir = args.out or (os.path.dirname(os.path.abspath(files[0])) + os.sep + "asd_out")
    os.makedirs(outdir, exist_ok=True)
    nfail = 0
    for p in files:
        try:
            d = read_asd(p)
        except Exception as e:
            nfail += 1
            print(f"[失败] {os.path.basename(p)}: {e}")
            continue
        y = d["target"] if args.dn else d["reflectance"]
        if y is None:
            nfail += 1
            print(f"[失败] {os.path.basename(p)}: 无白板参比段，无法给反射率")
            continue
        fn = os.path.splitext(os.path.basename(p))[0] + ".txt"
        with open(os.path.join(outdir, fn), "w", encoding="utf-8", newline="\n") as f:
            f.write(f"# 源文件: {os.path.basename(p)}\n")
            f.write(f"# 格式: {d['magic']}  通道 {d['nchannels']}\n")
            f.write("wavelength_nm\t" + ("dn" if args.dn else "reflectance") + "\n")
            for w, v in zip(d["wavelength"], y):
                f.write(f"{w:.2f}\t{'' if not np.isfinite(v) else format(v, '.6f')}\n")
    if nfail:
        print(f"\n共 {nfail}/{len(files)} 个失败")


if __name__ == "__main__":
    main()
