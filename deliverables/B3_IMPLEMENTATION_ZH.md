# Route B3 原生五检测器整合说明

2026-11-15；状态为代码整合和离线核验，未运行生成或检测实验。

## 从讨论方案到独立路线

八组Planner/Writer提示、共享提纲与初稿、审阅校验、阶段日志及失败传播迁入本路线。workflow只读取本地review_tools和data；不再把harness_test的规划试验目录当运行依赖。B2.1仅保留为源文件和共享权重来源。

`source/protocol.json`保存八组生成协议，根`config.json`统一注册五个检测器和分析规则。`source/detectors.py`与`source/analysis.py`均从同一个registry读取启用项。新增RADAR/SuperAnnotate为本地后端，与其他三者走同一评分、缓存、结果与配对分析管线。

## 原生后端

| 检测器 | 实现与分数 |
|---|---|
| Fast-GPT2 | 同一GPT-2评分/参考模型的解析采样差异统计量，延续原FP32 logits与float64归约；likelihood仅为辅助审计 |
| Desklib | masked mean pooling与单线性头，保存AI logit |
| RoBERTa | 官方Fake与Real logit差，按配置标签映射 |
| SuperAnnotate | v1.1.0预处理、RoBERTa CLS/Dropout/Linear、单logit sigmoid、官方分句分块概率均值；严格加载全部微调参数 |
| RADAR | 官方第0类AI概率exp(log_softmax(logits)[0])，严格加载本地checkpoint |

没有以插件脚本补写旧分数，也没有在两个模块各复制一份检测器名单。离线测试还临时添加第六个注册项，确认评分/分析会自动纳入；实际默认配置仍恰为用户指定的五个。

## 输入、方向和评价

native_full保留完整答案后应用各检测器输入处理；primary为最多128个GPT-2 token的共同文本视图；matched取同题八组×两seed及人类参考的共同长度。每种检测器记录实际文本、预处理变化、模型token、分块与截断审计。

评分只保存原始方向；分析分别报告官方方向与旧冻结方向兼容规则。旧Fast-GPT2/RoBERTa的反向只属于明确标记的兼容规则，不能解释为原始检测能力提高。新两者不反转。主前缀既有校准阈值与同一100份人类校准文本重算核对，不一致时拒绝静默覆盖；其他视图用人类校准固定阈值。模型原生报警操作点作为官方方向下的辅助结果。

analysis覆盖全部八组、各seed及平均，输出AUROC、TPR、FNR、FPR、平均分数和四个规划主比较/交互的按题配对bootstrap区间。FNR=1−TPR，不作为独立证据；区间为探索性且阈值固定。缺少任何启用检测器分数则拒绝部分分析。

## 模型、依赖与包

全部权重不重复复制；路径、版本、SHA-256在config及provenance内。已核对本机五模型目录和小型配置/分词文件；离线核验不加载权重，实际加载前会检查完整权重哈希。依赖资源优先复用现有detector_expansion缓存；换机器可准备requirements-detection.txt中的参考环境，不能把本包说成含权重的独立模型镜像。

ZIP包含代码、约1.2MB原始任务/检索快照、官方源码快照、配置、来源、方案和离线报告；排除权重、密钥、实际API日志与大缓存。PACKAGE_CONTENTS.json逐文件给出大小和哈希，package_verification.json记录ZIP检验及原文件保护。

## 核验入口与限制

- verification/generation/report.json：迁移后的八组生成流程检查。
- verification/native_detectors_report.json：五个原生评分/分析的合成输入检查，禁止ML库导入与网络。
- verification/package_verification.json：ZIP逐文件哈希与原始文件未改核对。

当前未验证真实模型前向的数值一致性或模型服务连通性，未实际选题或启动生成/检测。模拟数据明确标记offline_simulation，不能作为B3实验结果。


运行摘要按清单列出每题及每个 seed 的完成状态。评分前核对最终正文、SHA-256 与对应 Writer/Revision 的终态记录。分析保留各视图排除的全部计划题，并按八组报告最终生成截断数和截断率。

离线核验结果：生成流程39项、原生评分/分析26项，共65项通过；实际API调用0、模型加载0、真实检测推理0。五个本地模型目录及小型元数据文件存在，权重未加载做前向验证。
