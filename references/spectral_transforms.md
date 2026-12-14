# 光谱变换方法与后续研究方向

预处理（反射率 → 拼接校正 → 剔窗 → 跳点 → 平滑）只解决数据质量问题。此后要对光谱做变换，才能进入特征提取、建模与反演。本文件给出 30 种变换与 6 类研究出口，供按需选用。

依据：Rinnan 等对近红外光谱预处理的综述 [1]；2023 年高光谱成像预处理方法综述 [2]；Verrelst 等对成像光谱反演方法的综述 [3]；Clark 与 Roush 的连续统去除 [4]；Rivard 等的连续小波方法 [5]；MISPEL 与 CROPSPECPK 两个多作物光谱库 [6][7]。

## 一、变换方法总表

| 编号 | 方法 | 缩写 | 主要作用 | 参数 | 主要风险 |
|---|---|---|---|---|---|
| 1 | 标准正态变量变换（Standard Normal Variate，SNV） | SNV | 消除散射与粒度差异 | 无 | 会削弱绝对反射率信息 |
| 2 | 多元散射校正（Multiplicative Scatter Correction，MSC） | MSC | 同上，以均值谱为参考 | 参考谱 | 参考谱需具代表性 |
| 3 | 去趋势（De-trending） | DT | 去除基线漂移 | 多项式阶数 | 阶数过高会削峰 |
| 4 | 一阶导数（First Derivative） | FD | 突出斜率变化，压基线 | 差分间隔、平滑窗 | 放大噪声 |
| 5 | 二阶导数（Second Derivative） | SD | 突出吸收峰位置 | 同上 | 噪声放大更严重 |
| 6 | Savitzky-Golay 导数（SG-Derivative） | SGD | 平滑与求导同步 | 窗口、阶数、导数阶 | 窗口过大钝化峰 |
| 7 | 连续统去除（Continuum Removal，CR） | CR | 归一化吸收特征深度 | 包络节点 | 端点选择敏感 |
| 8 | 面积归一化 | AN | 消除量级差异 | 积分区间 | 区间外信息丢失 |
| 9 | 最大最小归一化 | MMN | 压到 0～1 | 无 | 受极值影响 |
| 10 | L2 范数归一化 | L2N | 消除整体亮度 | 无 | 同上 |
| 11 | 均值中心化（Mean Centering） | MC | 消除公共偏移 | 无 | 不改变形状 |
| 12 | 对数变换 log(1/R) | LOG | 转为伪吸收，近似线性 | 底数 | R 接近 0 时不稳定 |
| 13 | 倒数变换 1/R | INV | 强化弱吸收 | 无 | 数值不稳 |
| 14 | Kubelka-Munk 变换 | KM | 吸收与浓度近似线性 | 无 | 需绝对反射率 |
| 15 | 移动平均平滑 | MA | 快速降噪 | 窗口 | 钝化窄峰 |
| 16 | 中值滤波（Median Filter） | MF | 去孤立跳点 | 窗口 | 扭曲窄特征 |
| 17 | 小波去噪（Discrete Wavelet Transform，DWT） | DWT | 多尺度降噪 | 小波基、层数、阈值 | 阈值不当会过平滑 |
| 18 | 经验模态分解（Empirical Mode Decomposition，EMD） | EMD | 自适应分层 | 停止准则 | 模态混叠 |
| 19 | 变分模态分解（Variational Mode Decomposition，VMD） | VMD | 自适应分层，较 EMD 稳定 | 模态数 | 需试参 |
| 20 | 主成分分析（Principal Component Analysis，PCA） | PCA | 降维、去相关 | 主成分数 | 解释性下降 |
| 21 | 最小噪声分离（Minimum Noise Fraction，MNF） | MNF | 按信噪比排序降维 | 分量数 | 需噪声估计 |
| 22 | 独立成分分析（Independent Component Analysis，ICA） | ICA | 分离独立源 | 分量数 | 收敛不稳 |
| 23 | 偏最小二乘回归（Partial Least Squares Regression，PLSR） | PLSR | 建模与降维 | 潜变量数 | 过拟合 |
| 24 | 连续小波变换特征（Continuous Wavelet Transform，CWT） | CWT | 多尺度吸收特征 | 尺度范围 | 特征维度高 |
| 25 | 吸收深度与面积 | BD/BA | 定量描述单个吸收 | 起止波长 | 依赖连续统端点 |
| 26 | 红边参数 | REP/RES/REA | 叶绿素与氮素代理 | 拟合区间 | 受土壤背景影响 |
| 27 | 光谱角制图（Spectral Angle Mapper，SAM） | SAM | 形状相似性匹配 | 参考谱 | 对亮度不敏感 |
| 28 | 光谱特征拟合（Spectral Feature Fitting，SFF） | SFF | 吸收特征逐条匹配 | 特征库 | 需特征库 |
| 29 | 端元提取与混合像元分解 | Unmix | 组分丰度 | 端元数 | 端元需物理可解释 |
| 30 | 波段选择（如变量投影重要性 VIP、连续投影算法 SPA） | VIP/SPA | 压缩波段、去冗余 | 波段数 | 稳定性依赖样本 |

## 一点五、实现状态

上述 30 种全部已在 `scripts/spectral_transforms.py` 中实现，按输出形态分三类：

| 类型 | 方法编号 | 输出 |
|---|---|---|
| 变换类（输出与输入同布局的宽表） | 1～6、8～14、15～19、sgd | `<缩写>_wide.csv` |
| 特征类（输出每个光谱一行的参数表） | 12、25、26、27、28 | `features.csv` |
| 降维与匹配类 | 20 PCA、21 MNF、22 ICA、23 PLSR、30 SPA/VIP | 各自的 `*_scores.csv`、`spa_bands.csv` |
| 分解类 | 29 解混 | `features.csv` 中的丰度列 + `endmembers.csv` |

需要外部库的三项：小波去噪需 PyWavelets，经验模态分解需 EMD-signal，变分模态分解需 vmdpy。
缺库时该变换跳过并打印安装提示，其余变换照常执行。ICA、PLSR 与 VIP 依赖 scikit-learn。

## 二、分组说明与选用建议

### 2.1 散射与基线校正（1～3、8～11）

同一作物在不同光照、不同叶片倾角下测得的光谱，整体亮度和基线会漂移。SNV 逐条减去自身均值再除以标准差，MSC 以一组样本的均值谱为参考做线性回归后校正，两者对粉末、叶片等散射主导的测量最有效 [1]。去趋势用多项式拟合基线后相减，适合存在仪器漂移的长时序数据。

本项目的光谱已经过白板比值，散射差异已被部分消除，这类变换主要用在**跨日期、跨点位合并建模**之前。

### 2.2 导数（4～6）

导数把宽吸收峰的肩部变成可分辨的极值点。一阶导数定位斜率突变，二阶导数定位吸收峰中心。代价是噪声同步放大，因此导数之前必须先平滑，且两者参数要一起调。常用组合是 SG 平滑窗口 9～15 点、二阶导数、多项式阶数 2～3。

红边位置、木质素与纤维素吸收的精细结构，通常只能靠二阶导数分辨。

### 2.3 连续统去除（7、25）

连续统是吸收带两端点连成的直线，把反射率除以该直线得到相对吸收深度，从而把不同量级的吸收特征拉到同一尺度比较 [4]。它输出三组参数：吸收深度、吸收面积、吸收对称性，是矿物与土壤光谱最常用的特征化方式。

风险在端点：端点选错会让整段吸收被错误归一化。建议先按已知吸收带固定端点，再人工复核。

### 2.4 平滑与分层去噪（15～19）

移动平均与中值滤波是快速手段；小波去噪按尺度分离噪声与信号，适合信噪比波段差异大的数据 [2]；EMD 与 VMD 把信号分解为若干本征模态，可分别保留低频形态与高频细节。VMD 比 EMD 稳定，但需要指定模态数。

本项目的预处理已做分段 SG 平滑，若还要叠加小波，应先确认两者不重复削峰。

### 2.5 降维与建模（20～23、30）

PCA 与 MNF 用于压缩与可视化，MNF 按信噪比排序，比 PCA 更适合含噪光谱。PLSR 是光谱定量建模的主流方法，配合交叉验证选潜变量数。波段选择用于压缩冗余，VIP 基于 PLSR 系数，SPA 基于共线性最小化。

### 2.6 特征匹配与分解（24、26～29）

CWT 在不同尺度上扫描吸收特征，能把重叠的吸收带分开 [5]。红边参数包括红边位置、红边斜率与红边面积，是叶绿素与氮素最常用的代理量。SAM 按光谱形状夹角匹配，对亮度不敏感；SFF 逐条拟合吸收特征；混合像元分解给出各组分丰度，适合冠层与土壤混合的场景。

## 三、光谱数据还能做什么

按从数据到应用的顺序，可分六类。

**其一，建光谱库。** 把同一作物不同生育期、不同品种、不同地点的光谱整理成标准库，是后续一切匹配与建模的基础。已有 MISPEL（十种作物、六个性状）与 CROPSPECPK 等公开库可作参照 [6][7]。本项目的四类作物两年数据已具备建库条件。

**其二，作物识别与品种鉴别。** 用光谱形状或特征波段做分类，区分作物种类、品种甚至栽培方式。难点在于同物异谱与异物同谱，需要足够的光照与生育期覆盖。

**其三，长势与理化参数反演。** 叶面积指数、生物量、叶绿素、氮素、水分、产量等，可用植被指数回归、PLSR、机器学习或辐射传输模型（如 PROSAIL）反演 [3]。本项目此前的波段组合分析已做到类间可分性评估这一步，尚未进入定量反演。

**其四，胁迫与病虫害诊断。** 干旱、盐碱、缺素、病害早期在可见光与红边会出现细微变化，通常需要导数或小波特征才能放大。

**其五，物候与时序分析。** 把多次观测的光谱连成时间序列，提取返青、抽穗、成熟等关键期，或计算光谱物候参数。本项目 2025 与 2026 两年的数据可做年际对比，但单年内的观测月份不连续，时序分析受限。

**其六，与遥感影像对接。** 把地面光谱重采样到卫星波段，用于影像的定标验证、混合像元端元选取与反演模型外推。本 skill 的 `resample_to_sensor.py` 即为此用。

## 四、对本项目的建议

按投入产出排序，优先做三件事：

1. **连续统去除与吸收特征参数化**。现有数据已剔除水汽带，可见光与短波红外的吸收特征完整，连续统去除能直接产出可比较的特征量。
2. **一阶与二阶导数**。此前类间可分性偏低，单波段 η² 中位仅 2.46%，导数有望提升红边附近的判别力。
3. **PLSR 建模**。若能把光谱与实测的叶绿素、氮素或产量配对，即可从「光谱能不能分开作物」推进到「光谱能反演什么」。

## 参考文献

[1] Rinnan Å, van den Berg F, Engelsen S B. Review of the most common pre-processing techniques for near-infrared spectra. TrAC Trends in Analytical Chemistry, 2009, 28(10): 1201～1222.

[2] An overview of pre-processing methods available for hyperspectral imaging applications. Microchemical Journal, 2023: 109129.

[3] Verrelst J, Malenovský Z, Van der Tol C, et al. Quantifying vegetation biophysical variables from imaging spectroscopy data: a review on retrieval methods. Surveys in Geophysics, 2019, 40: 589～629.

[4] Clark R N, Roush T L. Reflectance spectroscopy: quantitative analysis techniques for remote sensing applications. Journal of Geophysical Research, 1984, 89(B7): 6329～6340.

[5] Rivard B, Feng J, Gallie A, et al. Continuous wavelets for the improved use of spectral libraries and hyperspectral data. Remote Sensing of Environment, 2008, 112(6): 2850～2862.

[6] MISPEL: a multi-crop spectral library for statistical crop trait retrieval and agricultural monitoring. Remote Sensing, 2023, 15(14): 3664.

[7] Development of a spectral library (CROPSPECPK) for major crops through spectroscopy modeling and in-situ spectrometer data.
