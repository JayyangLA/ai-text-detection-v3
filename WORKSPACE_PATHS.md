# AI Text Detection v3 工作区导航

- [六检测器变量对照](README.md#2-核心发现)：本文讨论的五项改动、双生成器基线及固定工作流的生成器差值。
- [变量对照全量结果](formal/module_transfer_40/results/factor_effects.json) · [复算代码](formal/module_transfer_40/source/compare_factors.py) · [外部资源说明](provenance/EXTERNAL_RESOURCES.md)

- [路线说明](README.md)：v3 的实验设计、分析方法和六检测器结果。
- [统一注册表](config.json)：检测和分析的唯一名单。
- [source](source/)：生成、评分、分析、离线核验、打包源码。
- [data](data/)：固定问题和预存检索输入快照。
- [deliverables](deliverables/)：方案、提示词和单题示例。实现记录和压缩包见[实现与归档说明](V3_IMPLEMENTATION_ARCHIVE_ZH.md)。
- [verification](verification/)：离线模拟核验，不是实际生成/检测结果。
- [provenance](provenance/)：复制映射、模型版本和旧冻结规则来源。

2026-11-19 已完成 5 题开发运行，生成 seed 1729。参见[开发结果报告](runs/dev5_seed1729/REPORT_ZH.md)、[冻结运行清单](development/dev5/manifest.json)和[逐命题核查](runs/dev5_seed1729/plan_audit.json)。20 题正式实验已完成，参见[正式结果](runs/test20_two_seeds/REPORT_ZH.md)和[冻结抽样清单](formal/test20/README.md)。

- [v3 五检测器与数据审计](analysis/detector_audit_20261119/REPORT_ZH.md)，含 XSum 对照、同题等长和第二份人工参照实测。
- [MAGE 六检测器比较](analysis/mage_test20/REPORT_ZH.md)：正式 320 份答案的八组主视图、同题等长和固定人答对照。
- [D 组跨域与跨生成器小实验设计及预算（未执行）](formal/d_only_domain_generator/DESIGN_ZH.md)
- [D 组四格跨域、跨生成器结果](analysis/d_cross_domain/REPORT_ZH.md)：六检测器，含 MAGE 按题区间和等长复核。
- [双 seed 单模块迁移实验](formal/module_transfer/README.md)，复用已有四格 D 及 ASQA/Qwen 的 S、R、M，补齐三格后比较 Desklib 及其余检测器的按题配对差。
- [四格单组件消融表](formal/module_transfer_40/deliverables/SINGLE_MODULE_EFFECTS_ZH.md)。按数据集、生成器列出六个检测器 R、M、S 相对 D 的变化与区间。
- [单模块迁移扩至 40 题](formal/module_transfer_40/README.md)，仅生成新题的 D、S、R、M，分别报告 40 题合并结果和 20 道新题的复现结果。
- [ASQA × DeepSeek 双模块配对](formal/module_context_asqa_deepseek/README.md)，沿用 40 题，仅补 RM、SM、SR，直接估计第三个模块开启前后的 R 相对优势变化。

- [ASQA 共有 20 题的双模块配对比较](analysis/asqa_shared20_context/deliverables/REPORT_ZH.md) 同题比较 Qwen 与 DeepSeek 在六个检测器上的条件优势和优势变化。

- [冻结旧值清单](provenance/LEGACY_VALUES.md) 逐项说明仍需保留的复算和归档字段。
