# 冻结旧值清单

这里逐项记录仍含旧标识的文件。抽样前缀是哈希输入，冻结配置、分数和日志用于校验或追溯已发布结果。项目入口和显示名称使用 v3。

| 文件 | 保留原因 |
|---|---|
| [analysis/d_cross_domain/design.json](../analysis/d_cross_domain/design.json) | 冻结设计含原 LoTTE 划分和抽题的哈希前缀。更换前缀会改变样本。 |
| [analysis/detector_audit_20261119/xsum_control.py](../analysis/detector_audit_20261119/xsum_control.py) | XSum 对照按固定前缀与记录编号的哈希排序，用同一前缀才能复选样本。 |
| [config.json](../config.json) | 评分配置的原始文件哈希由模块评分归档核对，解析后的配置摘要也由旧评分包核对。 |
| [deliverables/EXAMPLE_STAGE_IO.json](../deliverables/EXAMPLE_STAGE_IO.json) | 静态接口示例的协议版本指向实际归档协议。展示用的版本名称已更新。 |
| [deliverables/PACKAGE_CONTENTS.json](../deliverables/PACKAGE_CONTENTS.json) | GitHub 上的初始代码包清单，记录原包内路径及内容字节哈希。本地清单随 v3 包重新生成。 |
| [development/dev5/manifest.json](../development/dev5/manifest.json) | 开发样本的抽样前缀记录。 |
| [formal/module_transfer_40/data/design.json](../formal/module_transfer_40/data/design.json) | 40 题扩展的冻结设计及哈希前缀，设计摘要由现有结果核对。 |
| [formal/module_transfer_40/source/prepare.py](../formal/module_transfer_40/source/prepare.py) | 按原前缀重排两域样本，逐项校验冻结题单。前缀是 SHA-256 的输入。 |
| [formal/test20/manifest.json](../formal/test20/manifest.json) | 正式 20 题及语义核查子集各自的原始抽样前缀。 |
| [runs/dev5_seed1729/manifest.json](../runs/dev5_seed1729/manifest.json) | 真实开发运行记录，含当时的协议版本、路径及源码哈希。 |
| [runs/dev5_seed1729/metrics.json](../runs/dev5_seed1729/metrics.json) | 开发运行当时生成的指标和阈值来源记录。 |
| [runs/dev5_seed1729/scores.json](../runs/dev5_seed1729/scores.json) | 开发运行的评分归档，含原始实验标识和源码哈希。 |
| [runs/test20_two_seeds/manifest.json](../runs/test20_two_seeds/manifest.json) | 正式运行记录，含当时的协议版本、路径及源码哈希。 |
| [runs/test20_two_seeds/metrics.json](../runs/test20_two_seeds/metrics.json) | 正式运行的指标和冻结阈值来源记录。 |
| [runs/test20_two_seeds/scores.json](../runs/test20_two_seeds/scores.json) | 正式评分归档，复算以原评分包及其校验字段为依据。 |
| [source/native_backends.py](../source/native_backends.py) | 旧字符串是动态导入的模块名。评分归档校验整个检测后端文件的字节哈希。 |
| [source/protocol.json](../source/protocol.json) | 冻结协议按原始字节校验，v3 和 v31 的归档请求均记录该协议的校验值。 |
| [verification/generation/smoke_runs/17b59e110d8aedce1c3a651ff678290ff8deec3b489fe6bde4d32a9b361b2bce/manifest.json](../verification/generation/smoke_runs/17b59e110d8aedce1c3a651ff678290ff8deec3b489fe6bde4d32a9b361b2bce/manifest.json) | 模拟运行的协议副本、当时的路径和源码校验记录。 |
| [verification/generation/smoke_runs/6aacb2dfb9068bfa490aa5b581a1f5962216f9ca0d6191024af7e3a89032f6f7/manifest.json](../verification/generation/smoke_runs/6aacb2dfb9068bfa490aa5b581a1f5962216f9ca0d6191024af7e3a89032f6f7/manifest.json) | 模拟运行的协议副本、当时的路径和源码校验记录。 |
| [verification/generation/smoke_runs/c8dd00ef91d711f951f1046221c06c3bd6ff7eeef73b6bd2bef8eaee16b90136/manifest.json](../verification/generation/smoke_runs/c8dd00ef91d711f951f1046221c06c3bd6ff7eeef73b6bd2bef8eaee16b90136/manifest.json) | 模拟运行的协议副本、当时的路径和源码校验记录。 |
| [verification/native_console.log](../verification/native_console.log) | 原离线核验的标准输出记录。 |
| [verification/native_detectors_report.json](../verification/native_detectors_report.json) | 原离线核验当时生成的报告，保留运行记录。 |
| [verification/package_verification.json](../verification/package_verification.json) | GitHub 上的初始代码包核验，记录当时的文件名与 SHA-256。本地已为 v3 代码包生成对应核验。 |

v31 直接从同级 v3 目录读取。v31 的 results/audit/question_audit.json 记录了当时的答案路径。配对校验比对路径在 v3 项目内的相对部分，并校验证据、请求和得分的哈希。

离线复算核对了 96 个已发布条件结果，以及基于归档评分重新计算的效应和置信区间。
