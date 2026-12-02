# 数据准备

从[全国大学生数学建模竞赛官网的 2025 年赛题公告](https://www.mcm.edu.cn/html_cn/node/03c91a444e62eee81a3740fa97a461a6.html)下载 `CUMCM2025Problems.zip`。解压后，在仓库根目录创建 `data/raw/`，把压缩包中 `B题/附件/` 的四个工作簿复制到该目录，并按下表命名。

| 官方文件名 | 仓库中的路径 | 样品 | 入射角 |
| --- | --- | --- | ---: |
| `附件1.xlsx` | `data/raw/attachment_1.xlsx` | 碳化硅 | 10° |
| `附件2.xlsx` | `data/raw/attachment_2.xlsx` | 碳化硅 | 15° |
| `附件3.xlsx` | `data/raw/attachment_3.xlsx` | 硅 | 10° |
| `附件4.xlsx` | `data/raw/attachment_4.xlsx` | 硅 | 15° |

同一材料的两份附件来自同一块晶圆。每个工作簿的前两列分别是波数（cm⁻¹）和反射率（%）。

