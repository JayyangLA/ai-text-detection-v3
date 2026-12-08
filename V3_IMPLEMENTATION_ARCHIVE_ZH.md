# AI Text Detection v3 · 显式规划、RAG 与审阅

本页保留原本地首页的实现、离线核验与归档记录。 [当前实验结果](README.md)

AI Text Detection v3 是后续 v31 对照的实验基线。 [GitHub 仓库](https://github.com/JayyangLA/ai-text-detection-v3)

当前版本：v3-v1，2026-11-15。新路线将显式Plan→Write加入八组生成工作流，并将 **Fast-GPT2, Desklib, RoBERTa, SuperAnnotate, RADAR** 作为五个原生检测器。B2.1的代码和结果保持原样。

2026-11-19 已完成正式测试 20 题 × 两个 seed，320 份答案、五检测器和冻结子集提纲核查。[正式实验结果](runs/test20_two_seeds/REPORT_ZH.md) · [抽样清单](formal/test20/README.md)。

2026-11-19 已完成五题单 seed 开发实验，真实生成 40 份答案并用五个检测器评分。[开发结果、提纲核查与用量](runs/dev5_seed1729/REPORT_ZH.md)。以下实施记录中的离线结果对应初版打包时点。

## 当前入口

| 内容 | 文件 |
|---|---|
| 项目导航 | [WORKSPACE_PATHS.md](WORKSPACE_PATHS.md) |
| 四格单组件结果 | [四格单组件消融表](formal/module_transfer_40/deliverables/SINGLE_MODULE_EFFECTS_ZH.md)，六个检测器的 AUROC、FNR 变化与区间 |
| 八组方案及完整提示词 | [方案](deliverables/PLAN_WRITE_PILOT_ZH.md)、[阅读页](deliverables/PROMPT_COMPARISON_ZH.html)、[阶段输入输出JSON](deliverables/EXAMPLE_STAGE_IO.json) |
| 唯一检测器注册表 | [config.json](config.json) |
| 原生评分入口 | [detectors.py](source/detectors.py)、[模型后端](source/native_backends.py) |
| 原生分析入口 | [analysis.py](source/analysis.py) |
| 八组生成执行器 | [workflow.py](source/workflow.py)、[后续执行入口](source/run_experiment.py)、[固定提示](source/protocol.json) |
| 实现与打包说明 | [v3_IMPLEMENTATION_ZH.md](deliverables/v3_IMPLEMENTATION_ZH.md) |
| 离线核验 | [生成流程](verification/generation/report.json)、[五检测器集成](verification/native_detectors_report.json) |
| 代码与输入压缩包 | [GitHub 压缩包](https://github.com/JayyangLA/ai-text-detection-v3/blob/c653928cdddca2404dc0a95cb815aa08dd6b71fb/deliverables/AI_Text_Detection_v3_Code_and_Inputs.zip) · [GitHub 文件清单](https://github.com/JayyangLA/ai-text-detection-v3/blob/c653928cdddca2404dc0a95cb815aa08dd6b71fb/deliverables/PACKAGE_CONTENTS.json)。本地旧包为 `deliverables/AI_Text_Detection_v3_Code_and_Inputs.zip`，对应本地 `deliverables/PACKAGE_CONTENTS.json`。 |
| 原文件复制与来源 | [导入清单](provenance/import_manifest.json)、[引用聊天来源](provenance/REFERENCED_CHAT.md) |

## 八组及主要比较

D、R、M、RM、S、SR、SM、SRM；主要比较S−D、SR−R、SM−M、SRM−RM。S为Planner→Writer，R为固定检索，M为Reviewer→一次Revision。

四对共享初稿，两个规划分支各共享提纲。按20题×2seed，名义320条件输出、560模型调用；当前没有运行这些生成或检测实验。

## 四格 AUROC 和 FNR

![AUROC 四格对照。每格显示六个检测器在 R−D、M−D、S−D 下的 AUROC 变化和 95% 置信区间。](deliverables/figures/single-module-auroc.svg)

**M 的 AUROC 变化方向最一致。** 六个检测器各自在四格都同向，Fast-GPT2 和 RoBERTa 上升，其余四个下降。Fast-GPT2 上升、SuperAnnotate 下降的四格区间均排除 0。S 只有 Fast-GPT2 的点估计在四格都表现为 AUROC 上升、FNR 下降，两项各有两格的区间排除 0。

![FNR 四格对照。每格显示六个检测器在 R−D、M−D、S−D 下的漏检率变化和 95% 置信区间。](deliverables/figures/single-module-fnr.svg)

**Desklib 和 MAGE 加 R 后，四格的 AUROC 点估计均下降，FNR 点估计均上升。** 部分区间包含 0。M 对 Fast-GPT2 的 FNR 在四格都下降，区间均排除 0。RADAR 在 LFRQA 两格、SuperAnnotate 在 LFRQA × DeepSeek，D、R、M、S 都漏检 80/80，所以对应的 ΔFNR 为 0。

两图都用「组件组减同格 D」，单位为百分点。左侧表示下降，右侧表示上升。每张图的四格共用一条横轴尺度，横线为按题配对 bootstrap 的逐项 95% 置信区间。 [点估计与区间](formal/module_transfer_40/results/factor_effects.json)

## 五个检测器是默认原生能力

`config.json`的`detectors`是唯一的启用名单，`detectors.py`和`analysis.py`共同读取。后端在v3本地实现，不调用B2.1扩展脚本，不动态替换旧模块全局变量。未启用likelihood第六检测器，Fast-GPT2的likelihood仅是审计辅助值。

所有评分先保存原始AI-positive方向。分析同时输出`official_ai_positive`与`b21_frozen_compatible`，后者沿用旧Fast-GPT2/RoBERTa冻结反向以保持原八组方案可比，其他保持正向。SuperAnnotate/RADAR始终固定官方正向；不根据v3开发/测试结果反转。两套规则不算两个检测器家族。

默认支持native_full、primary和matched。校准只使用独立100份人类校准文本；主前缀复用并核对既有冻结阈值。SuperAnnotate原生0.7报警是研究对官方五档的二元映射，RADAR为AI概率>0.5，原生阈值结果另列。

## 数据、模型与打包范围

`data/`包含B2.1任务与预存检索片段的固定快照，生成器不依赖原扩展运行目录；人类参考仅在评价端使用。本轮未选择正式5/20题清单。

GB级模型权重继续共享现有位置，不重复拷贝。配置保存模型路径、版本和逐文件SHA-256；包内含全部v3代码、输入快照、官方预处理源码快照、配置、来源和核验报告，不含权重、凭据、旧答案作为新结果或大缓存。解压在原nlp_pre下即可复用共享模型；换机器应在config.json调整模型/依赖资源路径并准备requirements中的环境。

生成、检测和分析入口均需显式执行参数；未启用清单的任务为空、资源额度0，默认不会请求服务或加载模型。

## 安全的本地检查命令

```powershell
& 'F:/Anaconda/envs/harness/python.exe' -B source/verify_offline.py --output verification/generation
& 'F:/Anaconda/envs/harness/python.exe' -B source/verify_v3.py
& 'F:/Anaconda/envs/harness/python.exe' -B source/detectors.py --list
```

以上仅用模拟响应、合成分数或配置检查；验证程序拦截网络，五检测器集成还拦截torch/transformers/safetensors导入。真实模型前向、服务可用性和数值一致性尚未验证。


运行摘要按清单列出每题及每个 seed 的完成状态。评分前核对最终正文、SHA-256 与对应 Writer/Revision 的终态记录。分析保留各视图排除的全部计划题，并按八组报告最终生成截断数和截断率。

离线核验结果：生成流程39项、原生评分/分析26项，共65项通过；实际API调用0、模型加载0、真实检测推理0。五个本地模型目录及小型元数据文件存在，权重未加载做前向验证。
