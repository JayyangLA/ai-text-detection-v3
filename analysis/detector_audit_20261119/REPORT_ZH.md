# B3 的五个检测器为何表现分化

2026-11-19。研究对象为 20 道 ASQA 题、Qwen3.6-Plus、两个 seed、八种写作工作流。本文使用正式批次原始分数，并另做公开语料和人工参照对照。可复算材料与本文同目录。

## 摘要

在 B3 预设规则下，五个检测器的总体检出率为 1.6%–83.1%。Fast-GPT2 和旧 RoBERTa 的官方分数在 ASQA 上反向排序，RADAR 对两类答案普遍打高分。保持五套后端不变，换成公开 XSum/ChatGPT 续写后，三者的官方方向 AUROC 分别达到 0.964、0.871、0.976。B3 中人类与 AI 答案长度分布不同，统一同题前缀后 RADAR 排序改善，另四个下降。换一份独立人工参考也无法消除三者的差距。证据支持检测器对输入分布和阈值敏感，现有结果不能把责任单独归给 ASQA、Qwen 或某种写作流程。

## 1. 审计问题和数据来源

1. 代码、类别映射、方向、校准和统计分母能否解释弱结果？
2. 在同题不同人类参照、同题等长输入、外部公开数据下，五个后端如何变化？
3. 哪些顶会检测器能在现有机器上接入，哪些公开数据能保留 B3 的检索、规划和审阅对照？

读取指定原聊天并检查正式 [冻结题单](../../formal/test20/manifest.json)、[原始分数](../../runs/test20_two_seeds/scores.json)、[正式报告](../../runs/test20_two_seeds/REPORT_ZH.md)、[检测后端](../../source/native_backends.py)及 [分析入口](../../source/analysis.py)。独立核对生成正文、数据与协议哈希、分数包完整性、标注来源、校准次序统计量。文献部分以主会论文、NeurIPS Datasets and Benchmarks、作者仓库和模型卡为依据。

## 2. 哪些检测器失去了哪种能力

下表把八组等权合并。机器分母为 320；测试人类为 100；另有 100 份独立人类答案只用于校准。AUROC 衡量随机一篇 AI 答案排在人类答案之前的概率，平分计半。检出率 TPR 与误报率 FPR 取决于阈值。原主分析中 Fast-GPT2 和 RoBERTa 的符号由此前 B2.1 的开发集选定，正式测试前已经冻结。两种方向各有基于独立校准人类的对应阈值。

| 检测器 | 主规则 AI 检出 | 主规则测试人类误报 | 主规则 AUROC | 官方方向 AUROC | 官方方向、同目标校准下 AI 检出 / 人类误报 |
|---|---:|---:|---:|---:|---:|
| Fast-GPT2 | 95/320 | 6/100 | 0.717 | 0.283 | 2/320、6/100 |
| OpenAI RoBERTa-base | 118/320 | 8/100 | 0.750 | 0.250 | 4/320、3/100 |
| RADAR-Vicuna | 5/320 | 4/100 | 0.441 | 0.441 | 5/320、4/100 |
| Desklib | 259/320 | 8/100 | 0.940 | 0.940 | 259/320、8/100 |
| SuperAnnotate | 266/320 | 7/100 | 0.953 | 0.953 | 266/320、7/100 |

**Fast-GPT2** 用同一个基础 GPT-2 提供参考分布和评分分布。与论文黑盒 GPT-J-6B 参考、GPT-Neo-2.7B 评分等设置存在明显差异。**RoBERTa-base** 是为 GPT-2 生成文本训练的具体分类器。它和以现代多种生成模型微调的 RoBERTa 有相同的架构名称，学到的决策规则可以完全不同。此次用本地权重配置确认 0=Fake、1=Real；按两个原始 logits 的差独立复算，1,520 条有效视图的最大绝对误差小于 0.000001。[Fast-DetectGPT 原文](https://proceedings.iclr.cc/paper_files/paper/2024/file/6b8c6f846c3575e1d1ad496abea28826-Paper-Conference.pdf) · [作者实现](https://github.com/baoguangsheng/fast-detect-gpt) · [RoBERTa 模型卡](https://huggingface.co/openai-community/roberta-base-openai-detector)

**RADAR** 取第 0 类 AI 概率，1,520 条有效视图与保存 logits 重算的最大误差为 1.24×10⁻⁷。校准人类、测试人类、测试 AI 的原始分数中位数分别为 0.9793、0.9676、0.9611。目标 FPR 5% 的冻结阈值为 0.999200642；用 0.5 时会标记 266/320 份 AI 和 86/100 份人答。直接写作 D 已是 0/40，八组官方方向 AUROC 约 0.42–0.47，规划和检索都不足以单独解释失败。[RADAR 作者发布件](https://huggingface.co/TrustSafeAI/RADAR-Vicuna-7B) · [正式分组结果](../../runs/test20_two_seeds/REPORT_ZH.md)

**Desklib 和 SuperAnnotate** 在主视图都能把多数 AI 答案排到人答前。Desklib 是 DeBERTa-v3-large 微调、均值池化的分类器。SuperAnnotate 基于 RoBERTa-large，作者披露训练包含 Wikipedia、Reddit ELI5 问答、科研文体、14 种生成模型以及 RAID 训练子集。这提供了它能覆盖多种文体的合理解释，无法用当前数据量化某一训练域的贡献。两者的 80% 是八组合并值，例如 RPM 分别为 27/40 和 24/40。按 20 道题重抽 5,000 次、保留每题全部输出、固定原阈值，合并 TPR 的探索性 95% 区间分别为 71.6%–89.4% 和 74.1%–90.3%。两个区间都包含 80%。[Desklib 模型卡](https://huggingface.co/desklib/ai-text-detector-v1.01) · [SuperAnnotate 训练来源](https://huggingface.co/SuperAnnotate/ai-detector) · [按题复算区间](question_intervals.json)

## 3. 数据抽查和同题敏感性实验

**标签及来源。** 本地 ASQA 官方公开 dev 快照有 948 题。B3 的 20 道开发题、100 道人类校准题、100 道测试池题，全部 220 份人答逐字对应原记录的第一份人工 long_answer（去首尾空白）。规范化后的问题或完整人类答案在三份划分之间均无精确重复。正式 20 题按冻结题单抽取，320 个条件输出无缺失、无生成截断，逐条与评分正文相符，和 220 份人答之间无整篇精确重复。320 个输出对应 307 个不同正文，13 对重复都发生在同一题，其中 12 对为同 seed 初稿和修订稿完全相同。重复输出是工作流的实际结果，按题分析时保留。上述检查只能核对数据映射和精确重复。[ASQA 原论文](https://aclanthology.org/2022.emnlp-main.566.pdf) · [原始标注结构](https://github.com/google-research/language/blob/master/language/asqa/README.md) · [逐项核查](audit_b3.json)

**长度分布。** 人答按 40–120 个空白分词筛选，Writer 被要求尽量写 70–90 词。实测 AI 的中位数为 90 词（范围 80–105），100 份测试人答为 66 词（40–113），所抽 20 题对应人答为 69 词。只按“越长越像 AI”对完整正文排序，320 对 100 的 AUROC 已达 0.831。这个数值说明数据存在可利用的长度差异，不能推出某个检测器只靠长度分类。主视图只截到了 5/320 篇 AI 和 9/100 篇人答；换完整正文后五个检测器的 AI 检出数均未变。单纯提高 128-token 上限帮助有限。[生成协议](../../source/protocol.json) · [长度及分数复算](audit_b3.json)

**固定人类对照，再缩短前缀。** 两列都用所抽 20 题对应的人答，AI 仍为全部 320 条。左列是每篇最多 128 个 GPT-2 token，右列逐题取该题 16 篇 AI 和一篇人答的共同长度（49–109 tokens，中位数 84.5）。这是尽量剥离“换了哪些人答”后得到的比较。共同前缀会同时改变长度和后半段内容的可见性。

| 检测器（冻结方向） | 同 20 题主视图 AUROC | 同 20 题等长前缀 AUROC | 等长 AI 检出 / 320 | 等长人类误报 / 20 |
|---|---:|---:|---:|---:|
| Fast-GPT2 | 0.707 | 0.651 | 81 | 1 |
| RoBERTa | 0.734 | 0.622 | 49 | 1 |
| RADAR | 0.416 | 0.710 | 28 | 0 |
| Desklib | 0.943 | 0.873 | 200 | 2 |
| SuperAnnotate | 0.925 | 0.879 | 223 | 3 |

RADAR 的 AUROC 差约 +0.295，按题配对 95% bootstrap 区间为 +0.180 至 +0.422。Desklib 和 SuperAnnotate 的等长前缀检出率降至 62.5% 和 69.7%，排序仍较强。原代码在 matched 视图保留校准人答的主视图前缀，因此等长检出数是在原校准尺度下的敏感性结果，不能称为等长数据上重新实现的固定 5% FPR。[输入视图实现](../../source/detectors.py) · [数值复算](audit_b3.json)

**更换同题人工参考。** 固定题号和全部 AI 正文，另取原始 dev 的第二份人工 long_answer。两组各有 100 条，均满足原评分所需的 16-token 下限；沿用第一份参照的选题，第二份没有再按词数重筛。分别用第二份参照做人类校准和人类测试。下表是事后敏感性分析。

| 检测器（冻结方向） | 第一份 → 第二份测试人答 AUROC | 用第二份人答重新校准后 AI 检出 / 320 | 同规则下第二份测试人答误报 / 100 |
|---|---:|---:|---:|
| Fast-GPT2 | 0.717 → 0.750 | 122 | 12 |
| RoBERTa | 0.750 → 0.750 | 74 | 6 |
| RADAR | 0.441 → 0.480 | 6 | 10 |
| Desklib | 0.940 → 0.938 | 229 | 2 |
| SuperAnnotate | 0.953 → 0.956 | 277 | 5 |

换人工参考后排序格局基本保留，具体检出数随人类高分尾部变动。主规则对 100 人答取第 96 小的分数，严格大于阈值才报警，无并列时校准集为 4/100，每份新增极端人答都有可能改变低误报阈值。100 人答足以检查粗略的 5% 工作点，无法精确评价 1% 或万分之一的误报率。[第二参照逐题分数](alternate_reference.json) · [校准实现](../../source/analysis.py)

**检索还改变答案的措辞。** 对每篇答案计算其中连续五词片段在同题三段检索正文里出现的比例，再按条件平均。无检索 D/P/M/PM 为 1.0%–2.0%，有检索 R/RP/RM/RPM 为 3.9%–5.2%，同 20 题人答平均为 9.4%。这与参考写作共享事实和措辞相符，不能据此认定答案被泄漏，或把检测分数变化都归给复制。缺少同生成器跨域或同域跨生成器的匹配测量。[检索来源与复算](audit_b3.json)

## 4. 同一后端能否在公开数据上正常工作

使用 Fast-DetectGPT 作者发布的 150 对 XSum 人类新闻和历史 ChatGPT 续写。按来源对编号做固定哈希排序，前 75 对只用人类文本校准，后 75 对测试机器和人类。保留发布文本中的人类开头，沿用每篇最多 128 个 GPT-2 token、五套正式后端、官方分数方向。所有权重通过现有完整哈希校验；各选一份 B3 校准人答、测试人答和 AI 答案复跑，五个后端共 15 个分数均与正式档案完全一致。[作者数据](https://github.com/baoguangsheng/fast-detect-gpt/blob/971b05202bac2bb504d60c0ac0812fea7a8f7c82/exp_gpt3to4/data/xsum_gpt-3.5-turbo.raw_data.json) · [公开对照逐篇分数与拆分](xsum_control.json)

| 官方方向 | B3 AUROC | XSum/ChatGPT AUROC | XSum 独立校准后 AI 检出 / 75 | 人类误报 / 75 |
|---|---:|---:|---:|---:|
| Fast-GPT2 | 0.283 | 0.964 | 38 | 1 |
| RoBERTa | 0.250 | 0.871 | 38 | 5 |
| RADAR | 0.441 | 0.976 | 58 | 3 |
| Desklib | 0.940 | 0.986 | 69 | 3 |
| SuperAnnotate | 0.953 | 0.993 | 75 | 8 |

三套弱后端都能在公开数据上按官方方向区分两类；即使 XSum 的 AUROC 为 0.964，Fast-GPT2 在独立校准的阈值下仍只检出 38/75。XSum 的任务是续写，生成器、文体、文本长度和人类来源都与 B3 不同。这次外部对照定位到**分布迁移**这一层，还不足以在 ASQA、Qwen 和写作提示之间分摊原因。

**增大 GPT-2 代理的实测。** 保留同一 ASQA 主视图、相同的解析统计量与官方方向，把参考和评分模型一起换成本机已缓存的 GPT-2 XL。100 份校准人答冻结阈值后，得到 AUROC 0.354、AI 检出 9/320、人类误报 5/100。相较原 GPT-2 的 0.283、2/320、6/100 有变化，排序仍然反向。原模型前向用 FP32，XL 因 4 GB 显存用 FP16，之后均以 FP32 计算 log-softmax；因此这里检验的是可实际运行的升级配置。更新模型家族或问答训练的价值仍待单独实验。[GPT-2 XL 逐条分数](proxy_xl.json)

## 5. 顶会研究如何选择检测器和数据

| 已核对的论文 | 论文如何做比较 | 对 B3 的用途 |
|---|---|---|
| DetectRL，NeurIPS 2024 D&B | arXiv、XSum、WritingPrompts、Yelp；比较似然、排名、DetectGPT、Fast-DetectGPT、DNA-GPT、Binoculars 及训练的 RoBERTa 系列，用 AUROC/F1 检查跨域、生成器、提示、长度。表 4 中 Binoculars 对 Claude 的 AUROC 为 0.552，对 Llama-2 为 0.966 | 给每种检测器列清具体 checkpoint、训练条件；用跨域、跨生成器和长度对照解释弱结果。论文表中的 RoB-Base 不等于 B3 的 OpenAI GPT-2 detector。[论文表 4–5](https://papers.neurips.cc/paper_files/paper/2024/file/b61bdf7e9f64c04ec75a26e781e2ad51-Paper-Datasets_and_Benchmarks_Track.pdf) |
| RAID，ACL 2024 | 比较开源和商用检测器，固定人类端误报目标，观察不同生成模型、域和解码方式下的检出 | 用独立人答定阈值，同时报测试 FPR 与 TPR；对曾用 RAID 训练的模型，注意训练划分重叠。[论文](https://aclanthology.org/2024.acl-long.674.pdf) · [官方适配器](https://github.com/liamdugan/raid/blob/main/detectors/detector.py) |
| MAGE，ACL 2024；M4，EACL 2024 | MAGE 评测跨域、跨生成器并发布 Longformer；M4 的英文域包括 Reddit-ELI5 等，并比较未见生成器、未见域 | 同时有公开监督基线、可重复的英文问答域。若模型训练含 ELI5，检查题目与人答重叠，单列已见域。[MAGE](https://aclanthology.org/2024.acl-long.3/) · [M4](https://aclanthology.org/2024.eacl-long.83/) |
| Fast-DetectGPT，ICLR 2024；Binoculars，ICML 2024 | 使用开放代理模型构建零样本统计量；前者图 4 在故事文本上比较 30–180 词的前缀，后者以两模型的困惑度和交叉困惑度构造比值 | 选择现代零样本对照，保存连续分数。故事中的长度趋势和论文低误报数字不能直接移用到事实问答。[Fast-DetectGPT](https://proceedings.iclr.cc/paper_files/paper/2024/file/6b8c6f846c3575e1d1ad496abea28826-Paper-Conference.pdf) · [Binoculars](https://proceedings.mlr.press/v235/hans24a.html) |

### 本项目可用的检测器

- **首选新增 MAGE Longformer。** 有公开单模型权重与标签定义，机器类为 0。可用现有 320 份 AI 正文和独立人答离线打分，保留机器类连续分数。它能回答现代跨域监督训练能否改善旧 OpenAI RoBERTa 的迁移。该权重本轮没有下载或实测，4 GB 本机优先尝试 batch size 1，必要时用 CPU。[公开权重](https://huggingface.co/yaful/MAGE) · [作者实现](https://github.com/yafuly/MAGE)
- **若优先诊断问答域，增加 HC3 答案版 RoBERTa。** 输入单独正文。作者使用 HC3 英文人答和 ChatGPT 回答训练，包含整段与拆句；在 ASQA/Qwen 上可测迁移，在 HC3 自身不能默认有独立留出。和旧 RoBERTa 的差异包含训练集、训练过程及权重，不足以单独证明问答训练起效。[作者模型卡](https://huggingface.co/Hello-SimpleAI/chatgpt-detector-roberta)
- **有大显存机器时，增加 Binoculars。** 默认 observer 为 Falcon-7B，performer 为 Falcon-7B-Instruct，分数越低越偏 AI。两套 7B 权重仅 BF16 就约 28 GB（十进制，尚有运行开销），本机 RTX 3050 Laptop 只有 4 GB 显存。可预先约定使用官方方向并在独立 ASQA 人答定阈值。Fast-DetectGPT 的更大代理对可另列；若两个方法共享 Falcon 权重，写明二者统计量不同、底座相同。[方法原文](https://proceedings.mlr.press/v235/hans24a.html) · [Binoculars 实现](https://github.com/ahans30/Binoculars/blob/main/binoculars/detector.py) · [Fast-DetectGPT 代理设置](https://github.com/baoguangsheng/fast-detect-gpt/blob/main/scripts/local_infer.py)
- **保留原五个结果和原方向登记。** 高检出器用来观察主要工作流差异，弱检测器可以揭示跨域失效。把新选模型标为探索性，冻结配置后再用未参与此次选择的问题验证。原研究关注同题规划前后连续分数差，本次绝对检出表现的复查不会把五个跨零区间改成显著结果。[原实验的配对估计](../../runs/test20_two_seeds/REPORT_ZH.md)

## 6. 是否更换数据集，下一轮如何区分原因

| 目标 | 推荐数据 | 实施 |
|---|---|---|
| 保留事实消歧和短答案任务 | ASQA，EMNLP 2022。官方 dev 人答平均约 65 词。人答由标注员结合消歧与资料撰写 | 作为主线保留，将“事实型短问答、单一 Qwen 生成器、20 道独立题”写入结论。按题组织校准、测试及两份参考。[ASQA](https://aclanthology.org/2022.emnlp-main.566.pdf) |
| 检验较长的解释型问答 | ALCE-ELI5，EMNLP 2023。由 ELI5 随机抽 1,000 道 dev 题，人答平均约 131 词，作者提供 Sphere/BM25 检索结果 | 可取同一批问题和固定普通检索结果重建流程。若仍限定 70–90 词，只能检验相同短答案要求下换域的影响；要检验长度须在同题另设较长写作条件。Reddit 作者当时所见资料未知，近义问题和模型训练重叠需要检查。[ELI5](https://aclanthology.org/P19-1346.pdf) · [ALCE](https://aclanthology.org/2023.emnlp-main.398.pdf) · [数据](https://huggingface.co/datasets/princeton-nlp/ALCE-data) · [ELI5 重叠研究](https://aclanthology.org/2021.naacl-main.393.pdf) |
| 检验人类和 AI 都依据可追溯资料写作 | LFRQA / RAG-QA Arena，EMNLP 2024。六个新标注领域有专业人员综合检索文档并标注来源；技术、生活、科学域测试人答均长约 100、100、92 词 | 优先选技术或生活单域，对人答/AI 对称处理引文标记。把参考文档作为覆盖核查，主检索用冻结的一般检索器；若另测 oracle，独立列为有金标准证据的实验。[原文表 2](https://aclanthology.org/2024.emnlp-main.249.pdf) · [作者数据与文档映射](https://github.com/awslabs/rag-qa-arena) |

**最小判别实验。** 先在已有文本上比较 MAGE，或加 HC3 作为问答专项对照，无需生成新答案。要区分生成器和数据域，用两个域（ASQA、独立抽样的 LFRQA 或 ALCE-ELI5）× 两个生成器（当前 Qwen、另一独立模型），先只运行直接写作 D。保持语言、写作要求、解码条件和每域抽样规则尽量一致。每个域使用独立人类校准并同步报 AUROC、固定阈值下检出及测试误报；另列从 ASQA 原封迁移阈值的结果，区分排序失效、阈值漂移与域内可用性。若同一生成器跨域变化大，支持域敏感；若同一域换生成器变化大，支持生成器敏感；若只在某个组合失效，保留交互解释。要验证八组工作流结论，再将预定比较扩至八组并按题计算配对区间。低误报性能的精度主要靠增加独立人答和题目，增加同题 seed 主要估计采样波动。规划效果继续依据预定的同题差值。两项任务的评价口径分别报告。

## 7. 结论

目前能定位到三点。第一，五套既有后端能复现正式分数，并在公开对照中按官方方向工作。第二，B3 的长度结构、人工参考选择和目标低误报阈值对部署检出率有可测影响，两个原生方向倒转和 RADAR 的排序失效是不同现象。第三，ASQA 人答标签的本地来源核对通过；作为单域短问答，它适合研究当前工作流，跨体裁、跨生成模型的主张需要新的交叉对照。当前建议是补一个多域监督基线、一个保留检索结构的独立问答域，保留低分方法作为迁移证据。

