# B3 ASQA × DeepSeek 双模块配对实验

- [Desklib 结果与前后优势变化](deliverables/REPORT_ZH.md)
- [另外五个检测器的结果及与 Desklib 的对照](deliverables/ADDITIONAL_DETECTORS_ZH.md)
- [完整统计和生成质检](results/comparison.json)与[配对差值 TSV](results/paired_differences.tsv)
- [冻结题单、检索证据、初稿来源和比较定义](data/design.json)
- [新增终稿和调用档案](results/generation/)及[主视图分数](results/scores/desklib.json)
- [复用的 40 题单开参照](../module_transfer_40/deliverables/REPORT_ZH.md)

只补 RM、SM、SR。R 对 S 的优势在 M 关闭和开启时分别来自 R 对 S、RM 对 SM。R 对 M 的优势在 S 关闭和开启时分别来自 R 对 M、SR 对 SM。

从本目录核验归档并复算时，使用原 B3 Python 环境。

```powershell
& F:/Anaconda/envs/harness/python.exe -B source/run_context.py --verify
& F:/Anaconda/envs/harness/python.exe -B source/run_scoring.py desklib
& F:/Anaconda/envs/harness/python.exe -B source/analyze_context.py
```
