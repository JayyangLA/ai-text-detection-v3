# B3 五题开发实验结果



5 道 ASQA 开发题，生成 seed 1729。八组各有 5 份答案，全部正常结束；最终答案长度为 80–98 个空白分词。

## 五个检测器

主视图取前至多 128 个 GPT-2 token，使用 B3 冻结的评分方向。Fast-GPT2 和 RoBERTa 按反向评分。阈值由独立的 100 份校准人答确定。八组与同一组 20 份开发人类答案比较。每组只有 5 题，1 次检出对应 20 个百分点。

每格为检出数（分母 5）。末列为开发人类误报数（分母 20）。

| 检测器 | D | R | M | RM | P | RP | PM | RPM | 人类误报 |
|---|---|---|---|---|---|---|---|---|---|
| Fast-GPT2 | 1 | 4 | 4 | 2 | 2 | 1 | 0 | 1 | 2/20 |
| Desklib | 5 | 3 | 5 | 5 | 5 | 5 | 5 | 5 | 0/20 |
| RoBERTa | 3 | 2 | 3 | 3 | 3 | 4 | 4 | 4 | 2/20 |
| SuperAnnotate | 5 | 2 | 5 | 3 | 5 | 2 | 5 | 4 | 0/20 |
| RADAR | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 1/20 |

各组 AUROC，按原始逐条分数独立重算并核对。

| 检测器 | D | R | M | RM | P | RP | PM | RPM |
|---|---|---|---|---|---|---|---|---|
| Fast-GPT2 | 0.820 | 0.900 | 0.920 | 0.770 | 0.770 | 0.880 | 0.810 | 0.840 |
| Desklib | 1.000 | 0.990 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| RoBERTa | 0.960 | 0.930 | 0.920 | 0.910 | 0.860 | 0.970 | 0.910 | 0.980 |
| SuperAnnotate | 1.000 | 0.870 | 1.000 | 0.880 | 1.000 | 0.900 | 1.000 | 0.930 |
| RADAR | 0.450 | 0.530 | 0.450 | 0.640 | 0.470 | 0.650 | 0.440 | 0.740 |

预设主指标为定向平均分差，负值表示加入规划后向人类方向移动。下表在检测器自身单位内比较；汇总列等权平均四个背景并附按题配对 bootstrap 的探索性 95% 区间。

| 检测器 | P-D | RP-R | PM-M | RPM-RM | 平均差 [95% 区间] |
|---|---|---|---|---|---|
| Fast-GPT2 | -0.070 | -0.390 | -1.157 | +0.197 | -0.355 [-0.521, -0.145] |
| Desklib | +1.180 | +2.363 | +0.309 | +0.653 | +1.126 [+0.708, +1.562] |
| RoBERTa | -1.827 | +1.232 | -0.265 | +0.696 | -0.041 [-0.583, +0.357] |
| SuperAnnotate | +0.001 | -0.001 | +0.002 | +0.006 | +0.002 [-0.014, +0.016] |
| RADAR | -0.114 | +0.103 | -0.052 | +0.014 | -0.012 [-0.059, +0.014] |

完整的三种视图、两种方向、各条件和比较的指标见 [metrics.json](metrics.json)。[逐样本检测分数](scores.json)。

## 提纲要点的采用与保留

Codex 逐条对照了 10 条链的原文。以 answer_points 中可独立判断的命题为单位；同义改写计为完整，关键对象更换时按命题分别判为部分或矛盾。每条链的原始提纲、阶段键、命题、两版原句和判断见 [plan_audit.json](plan_audit.json)。

| 题目 | 规划分支 | 原始条目 | 拆分命题 | 初稿完整 | 修订仍完整 |
|---|---|---|---|---|---|
| Who does sam marry in foyle's war? | P | 1 | 3 | 3 | 0 |
| Who does sam marry in foyle's war? | RP | 1 | 2 | 2 | 2 |
| Most clean sheets in la liga all time? | P | 2 | 4 | 4 | 4 |
| Most clean sheets in la liga all time? | RP | 1 | 1 | 1 | 1 |
| Who is the captain of colombia football team? | P | 1 | 2 | 2 | 2 |
| Who is the captain of colombia football team? | RP | 0 | 0 | 0 | 0 |
| When does the next episode of the next step come out? | P | 2 | 3 | 3 | 3 |
| When does the next episode of the next step come out? | RP | 2 | 5 | 4 | 4 |
| Who developed a useful staining method to identify bacteria? | P | 2 | 8 | 6 | 6 |
| Who developed a useful staining method to identify bacteria? | RP | 2 | 6 | 6 | 6 |

无检索初稿完整表达 18/20，修订后保留 15/18。有检索初稿完整表达 13/14，修订后保留 13/13。总体采用 31/34，保留 28/31。哥伦比亚队长的检索提纲将资料缺口写入 unresolved，answer_points 为空，该链没有可计数命题。10 个提纲均通过结构验证，4 个达到建议的 60–90 词，6 个低于 60 词。

Sam 婚配题的无检索初稿保留了提纲中的 Milly Stewart，修订改成 Pauline Milner；ASQA 人类参考给出 Adam Wainwright。修订后配偶与原命题相矛盾，另外两项保留了恋情发展和婚礼时间框架，但换了人物。西甲题的无检索提纲将个人累计零封纪录归给 Casillas，两版答案沿用，数据集参考给出 Zubizarreta。要点保留率衡量内容延续；这两例显示，错误也可以沿工作流传递。

## 真实用量与估算费用

| 阶段 | 请求 | 输入 token | 输出 token | 总 token |
|---|---|---|---|---|
| planner | 10 | 5679 | 1540 | 7219 |
| writer | 20 | 11208 | 2170 | 13378 |
| reviewer | 20 | 12908 | 894 | 13802 |
| revision | 20 | 13246 | 2125 | 15371 |
| 合计 | 70 | 43041 | 6729 | 49770 |

逐笔按不同请求 ID 核对，70 次成功，无重试。单次输入最多 964 tokens，40 份答案的截断数均为 0。北京在线非思考模式按每百万输入 2 元、输出 12 元，输入 0.086082 元、输出 0.080748 元，共 0.166830 元。实际 token 来自 API usage；现金实扣需百炼账单确认。本地检测没有百炼调用。[实际用量](usage_cost.json) · [百炼官方价格](https://help.aliyun.com/zh/model-studio/qwen3-6-plus)
