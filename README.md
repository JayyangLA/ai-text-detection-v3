# AI Text Detection v3 · 文本检测变量控制实验

> **核心结论 · 哪类改动对检测器影响最大？**
>
> 在同一评测框架下，用 AUROC 的下降幅度比较区分能力的变化，并用 FNR 看不同阈值口径下的漏检变化。
>
> 1. **换生成器造成的 AUROC 下降最一致，降幅也大于单加组件。** 固定数据集和工作流，从 Qwen3.6 Plus 换到 DeepSeek V4 Flash，**47/48** 个对照的 AUROC 点估计下降。以 Qwen 直接写作（D）为基线，**12/12** 个「检测器 × 数据集」组合中，换生成器的 AUROC 降幅点估计都大于单加 R、M 或 S。
> 2. **跨数据集的影响因检测器而异，也受阈值口径影响。** 固定 Qwen 和 D，从 ASQA 换到 LFRQA，SuperAnnotate 和 RADAR 的 AUROC 下降均获区间支持。RADAR 跨域时的 AUROC 降幅大于它在 ASQA 上换生成器的降幅。SuperAnnotate 的漏检率按各域独立校准后的冻结阈值计算上升 **91.25 个百分点**，沿用 ASQA 阈值时上升 **37.50 个百分点**。
> 3. **单组件的 AUROC 降幅在同基线对照中较小，且响应有升有降。** 单加 R、M 或 S 会让部分检测器在特定组合下更容易漏检。Fast-GPT2 和 RoBERTa 则分别有 **6/12** 和 **4/12** 个对照的两项 95% 区间同时支持 AUROC 上升、FNR 下降，其中多数是 M 审阅。

<a name="实验设计"></a>

## 1. 实验设计

本仓库从统一评测 harness 出发，分步改变生成器、写作工作流和数据集，观察这些改动如何影响 AI 文本检测。

将 **2 个数据集 × 2 个生成器**交叉成四格。每格每种工作流用 **40 道题 × 2 个 seed（1729、2718）**，共 80 份 AI 答案。每个数据集另有 100 份测试人答和 100 份独立的校准人答。主视图取每份答案前至多 **128 个 GPT-2 token**，统一检测器看到的文本长度上限，减小答案总长度差异对比较的影响。

- **数据集** · ASQA、LFRQA 技术域。
- **生成器** · Qwen3.6 Plus（`qwen3.6-plus-2026-04-02`）、DeepSeek V4 Flash（`deepseek-v4-flash-0731`）。
- **工作流。** `D` 直接写作（基线），`R` 检索增强后写作（RAG），`M` 审阅同题同 seed 的 `D` 初稿后改写（Self-Refine 式审阅迭代），`S` 先生成提纲再写作（Plan-and-Write）。单组件效果均与同格 `D` 比较。
- **检测器** · Desklib、Fast-GPT2、RoBERTa、SuperAnnotate、RADAR、MAGE。
- **评价** · AUROC 衡量人答与 AI 答的区分能力，FNR 衡量冻结阈值下的漏检率。对每个检测器，同一数据集的两个模型和四种流程共用校准阈值。按题配对重抽 10,000 次，报告逐项 95% 置信区间，未作多重比较校正。

[40 题实验与冻结清单](formal/module_transfer_40/README.md) · [实现与归档说明](V3_IMPLEMENTATION_ARCHIVE_ZH.md)

<a name="结果"></a>

## 2. 核心发现

### 发现一 · 换生成器造成的 AUROC 下降最一致

固定数据集和工作流，从 Qwen 换到 DeepSeek 后，D、R、M、S 的 AUROC 下降点估计分别为 **12/12、12/12、12/12、11/12**。Desklib、SuperAnnotate 和 MAGE 各自在全部 8 个对照中的区间都支持下降。

以 **Qwen 直接写作 D** 为基线时，12 个「检测器 × 数据集」组合里，换生成器的 AUROC 降幅点估计都大于单独加任一组件。

![固定数据集和工作流，从 Qwen 换到 DeepSeek 的 AUROC 降幅与逐项 95% 置信区间](deliverables/figures/generator-switch-auroc.svg)

<details>
<summary>查看六个检测器的 AUROC 降幅数值表</summary>

每格按 **ASQA / LFRQA** 排列，单位是百分点。正值表示 AUROC 下降，粗体表示 95% 区间支持下降。

| 检测器 | D 直接写作 | R 检索 | M 审阅 | S 规划 |
|---|---:|---:|---:|---:|
| Desklib | **+21.31** / **+28.09** | **+20.24** / **+34.19** | **+29.65** / **+36.25** | **+16.64** / **+39.57** |
| Fast-GPT2 | **+12.55** / **+19.83** | **+15.77** / +7.38 | **+8.95** / **+11.88** | **+9.19** / **+7.99** |
| RoBERTa | +6.83 / **+5.21** | **+11.86** / +2.66 | +5.27 / +1.98 | −1.99 / +0.52 |
| SuperAnnotate | **+10.00** / **+20.84** | **+9.46** / **+21.45** | **+12.50** / **+23.20** | **+5.88** / **+25.89** |
| RADAR | **+9.93** / **+8.60** | +0.13 / **+4.91** | **+7.47** / **+6.34** | +1.80 / **+5.44** |
| MAGE | **+22.89** / **+23.07** | **+11.09** / **+32.01** | **+27.67** / **+33.51** | **+14.33** / **+38.73** |

</details>

### 发现二 · 跨域影响因检测器而异，漏检增幅随阈值口径变化

固定 Qwen 和 D，从 ASQA 换到 LFRQA。

- **Fast-GPT2 和 RoBERTa 更容易检出 AI 文本。** 两个检测器的 AUROC 都上升、FNR 都下降，两项 95% 区间均排除零。
- **其他检测器的表现不一。** SuperAnnotate 的 AUROC 下降、FNR 上升，两项区间均支持这个方向。RADAR 只有 AUROC 下降得到区间支持。MAGE 的 AUROC 点估计下降、FNR 点估计上升，两项区间都包含零。
- **阈值口径影响 SuperAnnotate 的漏检增幅。** 用各数据集的冻结阈值时，FNR 上升 **91.25 个百分点**。统一用 ASQA 阈值时，FNR 上升 **37.50 个百分点**，LFRQA 测试人答的误报率从 **2%** 升至 **14%**。在前一轮 20 题的 MAGE 等长复核中，换模型与换数据集的 AUROC 降幅排序随输入视图改变，两种视图下的幅度差区间均包含零。 [跨域与等长复核](analysis/d_cross_domain/REPORT_ZH.md)

### 发现三 · 单组件的 AUROC 降幅小于换生成器，响应方向取决于具体组合

固定数据集和生成器，比较 **R−D、M−D、S−D**。

- **M 审阅。** 六个检测器各自在四格的 AUROC 方向一致。Fast-GPT2 和 RoBERTa 的点估计都升，其余四个都降。
- **R 检索。** 在 ASQA × Qwen 上，Desklib、SuperAnnotate、MAGE 的区间同时支持 AUROC 下降和 FNR 上升。DeepSeek 在两个数据集上都没有检测器同时达到这两个判据。
- **S 规划。** 在 LFRQA 上，两模型分别从自己的 D 加 S。DeepSeek 的 AUROC 降幅比 Qwen 多 **11.49 个百分点**（Desklib）和 **15.66 个百分点**（MAGE），两项差值区间都排除零。

![单独加入 R、M、S 的 AUROC 四格对照与逐项 95% 置信区间，四格横轴同尺度](deliverables/figures/single-module-auroc.svg)

#### 单组件的反向响应（四格 × R/M/S，共 12 组对照）

- **Fast-GPT2 加审阅（M）最稳定。** 四格里，它的 AUROC 都上升 **8.73–17.90 个百分点**，FNR 都下降 **12.50–25.00 个百分点**，每格两项 95% 区间均排除零。**RoBERTa** 加 M 后有 3 格达到同样的双指标判据。
- Desklib、RADAR、MAGE 和 SuperAnnotate 同时达到双指标区间判据的频次均为 **0/12**。

<details open>
<summary>查看六个检测器的单组件反向响应频次（12 组对照）</summary>

> 每行分母 12 为四格（ASQA/LFRQA × Qwen/DeepSeek）下 `R−D`、`M−D`、`S−D` 的全部对照。「双指标反向」指 AUROC 上升且 FNR 下降。区间为逐项 95% 置信区间，未作多重比较校正。

| 检测器 | 双指标点估计反向 | 两项区间均支持反向 | 区间支持的单组件条件 |
| :--- | :---: | :---: | :--- |
| **Fast-GPT2** | **11/12** | **6/12** | **M 审阅**四格均获支持，另有 `ASQA × Qwen` 加 R、`LFRQA × DeepSeek` 加 S |
| **RoBERTa** | **5/12** | **4/12** | **M 审阅**在 ASQA 两格及 `LFRQA × DeepSeek` 获支持，另有 `LFRQA × DeepSeek` 加 S |
| Desklib | 1/12 | 0/12 | —（仅 `ASQA × DeepSeek` 加 S 点估计反向） |
| RADAR | 1/12 | 0/12 | —（仅 `ASQA × DeepSeek` 加 R 点估计反向） |
| MAGE | 1/12 | 0/12 | —（仅 `ASQA × DeepSeek` 加 S 点估计反向） |
| SuperAnnotate | 0/12 | 0/12 | — |

</details>

详细数据见 [四格单组件结果](formal/module_transfer_40/deliverables/SINGLE_MODULE_EFFECTS_ZH.md) · [完整差值与区间](formal/module_transfer_40/results/factor_effects.json)。

## 3. 复算与完整归档

在仓库根目录使用 Python 3.11，从冻结分数复算。

```sh
python -m pip install numpy==2.4.6
python -B formal/module_transfer_40/source/compare_factors.py
```

- [完整分析与原图表](https://github.com/JayyangLA/ai-text-detection-v3/blob/a8ece61fb5fff20e8bf6d234180bbb9029508a0c/README.md) · [四格单组件完整表](formal/module_transfer_40/deliverables/SINGLE_MODULE_EFFECTS_ZH.md) · [点估计与区间](formal/module_transfer_40/results/factor_effects.json)
- [换生成器的 FNR 图](deliverables/figures/generator-switch-fnr.svg) · [单组件的 FNR 四格图](deliverables/figures/single-module-fnr.svg)
- [项目导航](WORKSPACE_PATHS.md) · [检测器配置](config.json) · [模型与语料说明](provenance/EXTERNAL_RESOURCES.md)

## 4. 下一步探索（待讨论）

- **Style 风格变量。** 能否尽量保持事实内容和篇幅一致，只改变写作风格，再看 AUROC 和 FNR 怎么变？可以用 skill 控制写作风格。
- **LangChain RAG 链路。** 能否用 LangChain 重建 R 流程，先在同一批题、固定检索证据和生成设置下，对齐现有 R 的输入与输出，再比较检测结果？也可在相同设置下比较现有 BM25 与通过 LangChain 接入的其他检索器。
