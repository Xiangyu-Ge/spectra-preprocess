---
name: spectra-preprocess
description: 地物光谱数据预处理。用于 ASD FieldSpec 和奥普天成（奥谱天成、Optosky）地面光谱的批量读取、白板参比处理、探测器拼接校正、噪声波段屏蔽、跳点处理、分段 Savitzky–Golay 平滑、质控、光谱变换和卫星波段重采样。支持野外与室内光谱、ASD 二进制 .asd、已校正 .asd.txt、奥谱天成反射率 TXT 和 ENVI SLI。
---

# 地物光谱数据预处理

## 选择输入和场景

先查看采集记录、目录和文件头。按仪器及采集场景拆分批次，每批使用独立输出目录。场景不明时先抽样检查并保留全谱，待确认后再应用野外噪声窗口。

| 输入 | 处理方式 |
|---|---|
| ASD FieldSpec 二进制 `.asd` | 从文件读取目标信号及内嵌白板参比，计算相对反射率。缺少参比时记录读取错误，可改用已校正的文本 |
| ASD `.asd.txt` | 读取两列波长和已校正反射率，直接进入预处理 |
| 奥谱天成反射率 TXT | 批量扫描 `-txt-out` 目录；单个两列 TXT 可显式指定 `--instrument optosky`。允许缺少采集信息文件 |
| 奥谱天成 ENVI `.sli` | 配套同名 `.hdr`。同一批数据同时有 TXT 和 SLI 时，选择一种导出目录处理，避免重复 |

| 场景 | 噪声窗口默认值 | 探测器拼接检查 |
|---|---|---|
| 野外 `--scene field` | 屏蔽 1231–1479、1731–2050、2341–2500 nm | 两台仪器均检查 1000 nm；第二拼接点位于默认屏蔽区 |
| 室内 `--scene lab` | 保留全谱，包括样品的水分吸收波段 | ASD 检查 1000、1830 nm；奥谱天成检查 1000、1900 nm |

按采集条件调整噪声窗口，使用 `--noise-window none` 保留所有波段或用逗号分隔的范围指定窗口。使用 `--splice-points` 覆盖拼接点。拼接校正在反射率读入后、屏蔽噪声窗口前进行，随后处理孤立跳点并按有效波段分段做 SG 平滑。默认 SG 窗口 10 nm、三阶，`--sg-nm 0` 跳过平滑。窗口依据见 [noise_windows.md](references/noise_windows.md)，仪器细节见 [field_spectrometer.md](references/field_spectrometer.md)。

## 运行和核查

```bash
python scripts/field_pipeline.py "<ASD 野外目录>" --instrument asd --scene field --out "<ASD 野外输出>" --emit table
python scripts/field_pipeline.py "<奥谱天成室内目录>" --instrument optosky --scene lab --out "<奥谱天成室内输出>" --emit table
```

- 首次运行可用 `--limit 5` 检查代表性样本。用 `processing_log.csv` 核对输入类型、场景、有效波段数、拼接校正量和质控标记。有读取失败时查看 `read_errors.csv`。
- 奥谱天成的平坦高反射判据只提示疑似白板，默认保留。结合采集记录确认后，可用 `--white-action separate` 分类归档，或用 `--white-action skip` 排除该判据命中的光谱。
- `--emit per` 输出单条光谱并将屏蔽区留空。`--emit table` 输出按波长排列的宽表，省去被屏蔽的行。`--emit both` 同时输出两种。宽表要求批次内波长轴一致，输出列对应关系见 `column_map.csv`。
- 宽表默认 CSV；用户需要 Excel 时用 `--table-format xlsx`。如用户要求作图，采用中文宋体、英文和数字 Times New Roman，字号至少 10 pt，多面板标注 (a)、(b) 等。

## 光谱变换与重采样

```bash
python scripts/spectral_transforms.py "<输出>/all_spectra_wide.csv" --out "<变换输出>" --methods snv,cr,fd,sd,pca
python scripts/spectral_transforms.py "<输出>/all_spectra_wide.csv" --out "<变换输出>" --methods plsr,vip --labels labels.csv
python scripts/resample_to_sensor.py "<输出>/all_spectra_wide.csv" --sensor gf5_ahsi --out resampled.csv
```

- 根据目标选择变换，方法、依赖及输出见 [spectral_transforms.md](references/spectral_transforms.md)。PLSR 和 VIP 的标签表使用 `column,value` 两列，`column` 对应光谱宽表列名。
- 现有 FD、SD 和 SGD 按采样点计算。比较两台仪器的导数前，统一共同有效波段并对齐等间隔波长网格，在各连续波段内插值，保留噪声缺口。以 nm 表示导数时，需要按波长间隔缩放相应阶数。
- 匹配遥感影像波段时可用 `resample_to_sensor.py`，也可通过 `--bands` 提供含中心波长和半高宽的自定义波段表。
