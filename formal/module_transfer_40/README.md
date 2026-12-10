# v3 四格单模块扩至 40 题

- [四格单组件消融表](deliverables/SINGLE_MODULE_EFFECTS_ZH.md)，六个检测器相对 D 的 AUROC、FNR 变化与区间
- [Desklib 主报告](deliverables/REPORT_ZH.md)
- [其余五检测器的四格区间及新题复现](deliverables/ADDITIONAL_DETECTORS_ZH.md)
- [全量配对差值](results/paired_differences.tsv)与[原始指标、区间和生成检查](results/comparison.json)
- [冻结的新题清单](data/design.json)与 [LFRQA 新题检索证据](data/lfrqa_retrieval.json)
- [640 份新终稿与阶段档案](results/generation/)及[新终稿本地检测分数](results/scores/)
- [复用的原 20 题实验](../module_transfer/README.md)
- [双生成器与六检测器变量对照](../../README.md#2-核心发现)及[全量区间](results/factor_effects.json)

## 核验和复算

从本目录执行。生成核验只读取缓存阶段。评分使用原 v3 本地权重。

```powershell
& F:/Anaconda/envs/harness/python.exe -B source/prepare.py
& F:/Anaconda/envs/harness/python.exe -B source/run_generation.py --verify
& F:/Anaconda/envs/harness/python.exe -B source/run_scoring.py
& F:/Anaconda/envs/harness/python.exe -B source/analyze.py
& F:/Anaconda/envs/harness/python.exe -B source/render_report.py
```

可用 `F:/Anaconda/envs/nlp/python.exe -B source/retrieval.py` 从原实验的两个 LoTTE 分片复算 LFRQA 证据。
