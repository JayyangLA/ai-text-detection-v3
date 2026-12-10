# AI Text Detection v3 · 三类扰动变量对检测的影响对比

> **核心结论：换生成器的影响最一致、整体幅度也最突出；跨数据集迁移主要看具体检测器和阈值设置，在部分检测器或阈值口径下冲击也很明显，另一些检测器则会反向变强；R、M、S 单组件整体降检幅度相对有限，且在不同检测器和组合下有正反分化**
>
> 在统一评测 harness 下，用 **AUROC 降幅**衡量区分能力变化，用 **FNR** 观察冻结阈值下的漏检变化。
>
> 1. **换生成器（Qwen3.6 Plus → DeepSeek V4 Flash）。** 固定数据集和工作流时，**47/48** 个对照的 AUROC 点估计下降。以 Qwen 直接写作（D）为基线，全部 **12/12** 个「检测器 × 数据集」组合中，换生成器的 AUROC 降幅点估计均大于单加 R、M 或 S。
> 2. **跨数据集迁移（ASQA → LFRQA）。** 固定 Qwen 和 D 时，SuperAnnotate 和 RADAR 的 AUROC 下降均获区间支持。SuperAnnotate 使用各域分别校准的冻结阈值时，FNR 上升 **91.25** 个百分点，沿用 ASQA 阈值时上升 **37.50** 个百分点。
> 3. **单组件工作流（R / M / S）。** 单组件对 AUROC 和漏检率的影响随检测器和实验组合而变。**Fast-GPT2**（6/12）与 **RoBERTa**（4/12）的部分对照中，两项 95% 区间同时支持 **AUROC 上升、FNR 下降**，主要集中于 M 审阅。
>
> **变量影响对比小结。** 换生成器造成的 AUROC 下降最一致。在 ASQA × Qwen × D 的共同基线上，RADAR 的跨域 AUROC 降幅为 **31.78** 个百分点，高于换生成器的 **9.93** 个百分点。同一跨域对照下，Fast-GPT2 和 RoBERTa 的 AUROC 上升、FNR 下降。单组件的影响方向则随检测器和实验组合而变。

---

## 1. 实验设计

本仓库用统一评测 harness，分别比较**生成器切换、跨数据集迁移和写作工作流变化**对 AI 文本检测的影响。

将 **2 个数据集 × 2 个生成器** 交叉成四格。每格每种工作流用 **40 道题 × 2 个 seed（1729、2718）**，共 80 份 AI 答案；每个数据集另有 100 份测试人答和 100 份独立的校准人答。主视图取每份答案前至多 **128 个 GPT-2 token**，统一检测器输入的长度上限，减小答案总长度差异的影响。

* **数据集**：`ASQA`、`LFRQA` 
* **生成器**：`Qwen3.6 Plus`（`qwen3.6-plus-2026-04-02`）、`DeepSeek V4 Flash`（`deepseek-v4-flash-0731`）。
* **工作流**：`D` 直接写作（基线）、`R` 检索增强后写作（RAG）、`M` 审阅同题同 seed 的 `D` 初稿后改写（Self-Refine 式审阅迭代）、`S` 先生成提纲再写作（Plan-and-Write）。单组件效果均与同格 `D` 比较。
* **检测器**：`Desklib`、`Fast-GPT2`、`RoBERTa`、`SuperAnnotate`、`RADAR`、`MAGE`。
* **评价与检验**：AUROC 衡量人答与 AI 答的区分能力，FNR 衡量冻结阈值下的漏检率（同一数据集的两个模型和四种流程共用校准阈值）。使用 10,000 次 bootstrap 重抽。域内比较按题配对重抽，跨域比较在 ASQA 和 LFRQA 两个题池内分别独立按题重抽。报告逐项 95% 置信区间，未作多重比较校正。

参见：[40 题实验与冻结清单](formal/module_transfer_40/README.md) · [实现与归档说明](V3_IMPLEMENTATION_ARCHIVE_ZH.md)

---

## 2. 核心发现

### 发现一 · 换生成器后的 AUROC 下降最一致

固定数据集和工作流，从 `Qwen3.6 Plus` 换到 `DeepSeek V4 Flash` 后，在 `D / R / M / S` 四种流程下出现 AUROC 下降的对照比例分别为 **12/12、12/12、12/12、11/12**。其中 `Desklib`、`SuperAnnotate` 和 `MAGE` 在全部 8 个对照中的 95% 区间均支持显著下降（降幅普遍达 **10–40 个百分点**）。

以 **Qwen 直接写作 D** 为基线时，全部 12 个「检测器 × 数据集」组合中，换生成器的 AUROC 降幅点估计均大于单独加任一写作组件（R、M 或 S）。

![固定数据集和工作流，从 Qwen 换到 DeepSeek 的 AUROC 降幅与逐项 95% 置信区间，标注点估计值](https://raw.githubusercontent.com/JayyangLA/ai-text-detection-v3/00b4dcd0ed516f646a6338d33f903cdee4bafb14/deliverables/figures/generator-switch-auroc.svg)

<details>
<summary>查看六个检测器的 AUROC 降幅数值表</summary>

> 每格按 **ASQA / LFRQA** 排列，单位为百分点。正值表示换生成器后 AUROC 下降（负值表示 AUROC 反而上升），粗体表示 95% 区间支持下降。

| 检测器 | D 直接写作 | R 检索 | M 审阅 | S 规划 |
| :--- | :---: | :---: | :---: | :---: |
| **Desklib** | **+21.31** / **+28.09** | **+20.24** / **+34.19** | **+29.65** / **+36.25** | **+16.64** / **+39.57** |
| **Fast-GPT2** | **+12.55** / **+19.83** | **+15.77** / +7.38 | **+8.95** / **+11.88** | **+9.19** / **+7.99** |
| **RoBERTa** | +6.83 / **+5.21** | **+11.86** / +2.66 | +5.27 / +1.98 | −1.99 / +0.52 |
| **SuperAnnotate** | **+10.00** / **+20.84** | **+9.46** / **+21.45** | **+12.50** / **+23.20** | **+5.88** / **+25.89** |
| **RADAR** | **+9.93** / **+8.60** | +0.13 / **+4.91** | **+7.47** / **+6.34** | +1.80 / **+5.44** |
| **MAGE** | **+22.89** / **+23.07** | **+11.09** / **+32.01** | **+27.67** / **+33.51** | **+14.33** / **+38.73** |

</details>

---

### 发现二 · 跨数据集迁移引发部分检测器退化与阈值漂移

固定写作方式 `D`（直接写作），将数据集从 `ASQA` 迁移到 `LFRQA` 后，不同检测器在 `Qwen3.6 Plus` 与 `DeepSeek V4 Flash` 两个生成器基底下均呈现明显的响应分化，且阈值校准对漏检率影响显著：

* **部分检测器显著退化**：在 `Qwen3.6 Plus + D` 主基线上，`SuperAnnotate` 的 AUROC 下降、FNR 上升（两项 95% 区间均支持）；`RADAR` 的 AUROC 下降获区间支持，且其跨域 AUROC 降幅大于它在 ASQA 上换生成器的降幅；`MAGE` 点估计表现为 AUROC 下降、FNR 上升，但两项区间均包含零。
* **两个检测器反向变强**：在 `Qwen3.6 Plus + D` 主基线上，`Fast-GPT2` 和 `RoBERTa` 在跨域后反而更容易检出（AUROC 上升、FNR 下降，两项 95% 区间均排除零）。
* **DeepSeek 基底对照**：切换到 `DeepSeek V4 Flash + D` 基底时，六个检测器从 `ASQA` 换到 `LFRQA` 的 AUROC 点估计变化方向均与主基线一致。按 `Qwen3.6 Plus + D` / `DeepSeek V4 Flash + D` 顺序，`SuperAnnotate` 的 AUROC 下降 **13.54 / 24.38** 个百分点，`RADAR` 下降 **31.78 / 30.45** 个百分点，`Fast-GPT2` 上升 **16.43 / 9.15** 个百分点。Fast-GPT2 在 DeepSeek 基底下的逐项 95% 区间包含零。图中橙色空心菱形与蓝色实心圆分别对应 DeepSeek 和 Qwen，详细数值见 [完整对照结果](https://github.com/JayyangLA/ai-text-detection-v3/blob/main/formal/module_transfer_40/results/factor_effects.json)。
* **阈值口径放大漏检波动**：`SuperAnnotate` 若使用各数据集独立校准的冻结阈值，FNR 暴涨 **91.25 个百分点**；若统一沿用 ASQA 阈值，FNR 上升 **37.50 个百分点**，同时 LFRQA 测试人答的误报率从 **2%** 升至 **14%**。此外，前一轮 20 题的 MAGE 等长复核显示，换模型与换数据集的 AUROC 降幅排序随输入视图改变，两种视图下的幅度差区间均包含零。参见 [跨域与等长复核](analysis/d_cross_domain/REPORT_ZH.md)。

![固定直接写作 D，比较 Qwen3.6 Plus 与 DeepSeek V4 Flash 各自从 ASQA 换到 LFRQA 后的 AUROC 降幅与逐项 95% 置信区间，按 Qwen 降幅排序](deliverables/figures/cross-domain-auroc.svg)

---

### 发现三 · 单组件工作流的影响随检测器和实验组合而变

固定数据集和生成器，分别将 `R`、`M`、`S` 与同格的直接写作 `D` 比较。在 Qwen 直接写作基线上，单加组件的 AUROC 降幅点估计均小于同格换生成器。单组件的变化方向随检测器和实验组合而异：

* **仅特定组合能有效降低检出率**：
  * **R 检索**：在 `ASQA × Qwen` 上，`Desklib`、`SuperAnnotate`、`MAGE` 的区间同时支持 AUROC 下降和 FNR 上升；但在 DeepSeek 两个数据集上没有检测器同时达到双指标判据。
  * **S 规划**：在 `LFRQA` 上，DeepSeek 加 S 相比 Qwen 加 S 多带来 **11.49 个百分点**（Desklib）和 **15.66 个百分点**（MAGE）的 AUROC 降幅（两项差值区间均排除零）。
  * **M 审阅**：六个检测器各自在四格中的 AUROC 方向完全一致——`Desklib`、`SuperAnnotate`、`RADAR`、`MAGE` 点估计全降，而 `Fast-GPT2` 和 `RoBERTa` 点估计全升。

![单独加入 R、M、S 的 AUROC 四格对照与逐项 95% 置信区间，四格横轴同尺度，标注点估计值](https://raw.githubusercontent.com/JayyangLA/ai-text-detection-v3/00b4dcd0ed516f646a6338d33f903cdee4bafb14/deliverables/figures/single-module-auroc.svg)

* **图三读法**：横轴是 `AUROC(D) − AUROC(加组件)`。正值（`> 0`）表示加组件后 **AUROC 下降**，负值（`< 0`）表示 **AUROC 上升**，与前两张图同向。附表的 ΔAUROC 按 `AUROC(加组件) − AUROC(D)` 计算，同一个 AUROC 差值在图三与附表中的符号相反。灰色底纹标出 `Fast-GPT2` 和 `RoBERTa`，对应下文重点讨论的反向响应检测器。双指标反向响应要求 AUROC 上升且 FNR 下降。

#### 单组件的反向响应统计（四格 × R/M/S，共 12 组对照）

* **Fast-GPT2 加审阅（M）最稳定**：在全部 4 个组合中，加 M 后其 AUROC 反而上升 **8.73–17.90 个百分点**，FNR 下降 **12.50–25.00 个百分点**（每格两项 95% 区间均排除零）；`RoBERTa` 加 M 后也有 3 格达到同样的双指标判据。
* `Desklib`、`RADAR`、`MAGE` 和 `SuperAnnotate` 同时达到双指标反向区间判据的频次均为 **0/12**。

<details>
<summary>查看六个检测器的单组件反向响应频次（12 组对照）</summary>

> 每行分母 12 为四格（ASQA/LFRQA × Qwen/DeepSeek）中，`R`、`M`、`S` 分别与同格 `D` 比较的全部对照。「双指标反向」指 AUROC 上升且 FNR 下降。区间为逐项 95% 置信区间，未作多重比较校正。

| 检测器 | 双指标点估计反向 | 两项区间均支持反向 | 两项区间均支持的组合 |
| :--- | :---: | :---: | :--- |
| **Fast-GPT2** | **11/12** | **6/12** | **M 审阅**四格均获支持，另有 `ASQA × Qwen` 加 R、`LFRQA × DeepSeek` 加 S |
| **RoBERTa** | **5/12** | **4/12** | **M 审阅**在 ASQA 两格及 `LFRQA × DeepSeek` 获支持，另有 `LFRQA × DeepSeek` 加 S |
| Desklib | 1/12 | 0/12 | 无 |
| RADAR | 1/12 | 0/12 | 无 |
| MAGE | 1/12 | 0/12 | 无 |
| SuperAnnotate | 0/12 | 0/12 | 无 |

`ASQA × DeepSeek` 下，Desklib 和 MAGE 加 S、RADAR 加 R 的双指标点估计反向。这三个组合均计入点估计列。

</details>

详细数据见：[四格单组件结果](formal/module_transfer_40/deliverables/SINGLE_MODULE_EFFECTS_ZH.md) · [完整差值与区间](formal/module_transfer_40/results/factor_effects.json)

---

## 3. 复算与完整归档

在仓库根目录使用 Python 3.11，从冻结分数一键复算：

```bash
python -m pip install numpy==2.4.6
python -B formal/module_transfer_40/source/compare_factors.py
```

数据集下载见 [ASQA](https://github.com/google-research/language/blob/master/language/asqa/README.md#download) · [LFRQA（RAG-QA Arena）](https://github.com/awslabs/rag-qa-arena)。

## 4. 下一步

- **Style 风格变量** 保持事实内容和长度一致，只改变写作风格，再看 AUROC 和 FNR 怎么变，目前想法是用 skill 控制写作风格
- **LangChain RAG 链路** 用 LangChain 替换掉现有 BM25 的R流程，或者是将R的算法也当作一个变量，看看auroc和fnr的变化
