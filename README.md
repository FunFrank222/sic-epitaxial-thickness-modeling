# SiC Epitaxial Layer Thickness Modeling

2025 全国大学生数学建模竞赛 B 题获奖方案归档与可复现复盘。项目从红外反射光谱中提取干涉条纹频率，结合折射率、斯涅尔定律和 Fabry-Pérot 多光束模型，估计碳化硅与硅晶圆的外延层厚度。

团队获奖：2025 年全国大学生数学建模竞赛全国一等奖。

![四组光谱概览](assets/spectrum_overview.png)

## 项目亮点

- 处理 4 组、每组约 7469 个采样点的红外反射光谱。
- 串联 Savitzky-Golay 去噪、基线校正、峰值检测、FFT 主频估计、回归与非线性拟合。
- 用 10°、15° 双入射角对同一晶圆进行一致性验证。
- 以 Airy/Fabry-Pérot 模型讨论多光束干涉及其精度影响。
- 保留比赛原始方案，同时提供不依赖本机绝对路径的可复现基线。

## 可复现基线结果

默认以固定有效折射率做透明、可审计的频域基线：

| Material | 10° | 15° | Mean | Relative angle difference |
| --- | ---: | ---: | ---: | ---: |
| SiC | 约 7.54 μm | 约 7.50 μm | 约 7.52 μm | 约 0.53% |
| Si | 约 3.73 μm | 约 3.71 μm | 约 3.72 μm | 约 0.47% |

论文提交口径中，SiC 的动态折射率/多波段融合结果为 `7.804 ± 0.339 μm`。两者差异来自折射率、分析波段与主频选择口径；本仓库不把比赛期间所有中间脚本误称为完全一致的端到端复现。

## 快速运行

按 [数据准备说明](data/README.md) 下载 B 题附件并放入 `data/raw/`，然后在仓库根目录运行：

```bash
python -m pip install -r requirements.txt
python src/run_baseline.py
```

输出写入 `outputs/`：逐附件估计、材料汇总、JSON 结果和诊断图。

## 仓库结构

```text
.
├── assets/                 # README 展示图
├── data/                   # 官方附件下载与文件命名说明
├── docs/
│   └── PROJECT_REVIEW.md   # 完整复盘、方法与审计
├── legacy/                 # 比赛期间代表性脚本，保留原始状态
├── results/                # 已验证的基线输出快照
└── src/run_baseline.py     # 可移植的最小复现流程
```

## 方法概览

理想双光束干涉在波数域中的相位近似为

```text
phi(sigma) = 4*pi*n*d*cos(theta_t)*sigma + phi_0
```

因此条纹频率满足 `f = 2*n*d*cos(theta_t)`。基线流程在稳定波段内去除慢变基线，对残差施加汉宁窗，通过零填充 FFT 提取主频，并用层内折射角修正厚度。

![SiC 全谱拟合示例](assets/sic_full_spectrum_fit.png)

## 结果边界

这是竞赛环境下完成的研究原型，不是经过标准样片、仪器标定和跨批次验证的工业测量软件。原始工程中存在多种试验算法、固定参数和结果口径；详细问题与改进建议见 [项目复盘](docs/PROJECT_REVIEW.md)。

## License

当前未附开源许可证。
