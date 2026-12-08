# v3 五题开发运行清单与预算

2026-11-19 准备。配套 [manifest.json](manifest.json) 可供现有生成入口读取。本次仅用离线响应核对流程，账单支出为 0 元。

## 样本

ASQA 固定任务快照含 20 道 dev 题。仅按 split 与 task_id 抽取，抽样种子 20261119，生成 seed 1729。每题匹配三个预存片段。以下保留快照原题措辞。

| task_id | question |
|---|---|
| 7499275953505748460 | Who does sam marry in foyle's war? |
| -454218321592664455 | Most clean sheets in la liga all time? |
| -6706107896898609173 | Who is the captain of colombia football team? |
| 7063062895769032537 | When does the next episode of the next step come out? |
| 5428573134960989135 | Who developed a useful staining method to identify bacteria? |

在 v3 根目录使用以下 Python 代码可重现顺序。清单同时保存任务、检索和协议文件的 SHA-256。

```python
import hashlib
import json
from pathlib import Path

tasks = [json.loads(line) for line in Path("data/tasks.jsonl").read_text("utf-8").splitlines()]
ids = [row["task_id"] for row in tasks if row["split"] == "dev"]
def rank(task_id):
    text = f"v3-dev5|20261119|{task_id}"
    return hashlib.sha256(text.encode("utf-8")).digest(), task_id

print(sorted(ids, key=rank)[:5])
```

## 预算

八组为 D、R、M、RM、P、RP、PM、RPM。D/M、R/RM、P/PM、RP/RPM 各共享一份初稿，P/PM 与 RP/RPM 各共享一份提纲。每题有 14 次独立调用和 8 条条件输出。

| 角色 | 5 题调用 | 单次输出上限 | 输出 token 预留 |
|---|---:|---:|---:|
| Planner | 10 | 384 | 3,840 |
| Writer | 20 | 256 | 5,120 |
| Reviewer | 20 | 512 | 10,240 |
| Revision | 20 | 256 | 5,120 |
| 合计 | 70 | | 24,320 |

清单设置全批最多 77 次请求、预留输出 27,904 tokens，给技术重试留出 7 次和 3,584 tokens。程序在每次尝试前按该角色输出上限预留，账单按服务实际计量。单阶段沿用最多 3 次尝试。按唯一阶段或请求计费，直接累加八条路径会重复计算共享阶段。

固定模型 qwen3.6-plus-2026-04-02，使用协议中的北京兼容端点与非思考模式。单次输入不超过 256K 的在线调用，按输入每百万 tokens 2 元、输出每百万 tokens 12 元估算。计算使用公开原价，未计免费额度或缓存折扣。[阿里云百炼官方价格](https://help.aliyun.com/zh/model-studio/model-pricing)

| 情景 | 输入 tokens | 输出 tokens | 估算费用 |
|---|---:|---:|---:|
| 70 次顺利完成，输出按角色上限 | 41,110 | 24,320 | 0.3741 元 |
| 77 次尝试，每次输入预算放宽到 4,000 | 308,000 | 27,904 | 0.9508 元 |

第一行输入来自这五题及实际检索片段、v3 提示模板和离线 SimulatedTransport 的模拟提纲、初稿与反馈。用 route_b/models/qwen/tokenizer.json 对带 ChatML 角色标记的消息估算，最长单次 913 tokens。真实生成内容、服务端分词和消息封装会改变输入数。第二行是压力情景，4,000 为估算假设，执行器只限制尝试数和输出预留。7 元余额覆盖本次开发批次有充足余量。

## 提纲进入初稿与修订后保留的核查

五道题各检查两条链，合计 10 条。无检索链取 P 的提纲和初稿、PM 的修订稿；有检索链取 RP 的提纲和初稿、RPM 的修订稿。开始时从 outputs.json 按 task_id、seed、condition 配对，确认每对 plan_stage_key、draft_stage_key 一致。通过 stages/<plan_stage_key>.json 的 final_text 获取原始提纲，初稿取 Writer 的终态正文，修订稿取配对 Revision 的终态正文。Reviewer 和 Revision 都没有直接收到提纲。

1. 对每份合法提纲逐项读取 answer_points，保留数组下标、point 原文和 source。若同一项包含可分别成立的事实，先统一拆成最小可判断命题，再核对两版文本。例如同一项包含人物和年份，两者分别编号。缺失、格式错误、截断及空要点单独登记，列出受影响的链和阶段；阶段缺失不能记为要点丢失。
2. 对每个命题分别阅读初稿和修订稿。标记“完整表达、部分表达、缺失、相矛盾”，两个版本各摘录最短支持句。对象、关系、时间和关键限定一致即可认定同义改写；仅出现同一实体不能判完整。部分表达要写出遗漏的限定。有时间歧义的题保留原文时间口径。
3. **初稿采用率**＝初稿完整表达的命题数／提纲及初稿均可核查的命题总数。**修订保留率**＝初稿和修订稿均完整表达的命题数／初稿已完整表达且有可核查修订稿的命题数。另列弱化、删除、反转和修订时才补入的条数。分母为零时记“无可计数项”。按有无检索分别给出分子、分母及涉及题数。
4. 单独核查事实支持。对引用片段的要点回查相应 passage_id，标注“支持、矛盾、资料不足”。对 model_knowledge 标明来源；修订删除错误要点可同时记“未保留”和“纠错”。仅凭前后语义一致能说明内容重合，无法证明 Writer 因读到提纲才写出该点。
5. 开发核查覆盖预选全部链，使用人工判读，无额外百炼调用。下表每个命题一行；不可核查的链单列并说明原因。

| 题号 / seed / 分支 | 提纲项与子项编号 | 原文、命题和来源 | 初稿标签与引句 | 修订标签与引句 | 转变、事实支持与备注 |
|---|---|---|---|---|---|
