# v3 双 seed 单模块迁移实验

- [原实验设计及判据](../d_only_domain_generator/MODULE_TRANSFER_DESIGN_ZH.md)
- [Desklib 四格结果](deliverables/REPORT_ZH.md)
- [六检测器配对差](results/paired_differences.tsv)和[统计与生成核验](results/comparison.json)
- [冻结的 LFRQA 逐题检索](data/lfrqa_retrieval.json)，含语料分片 SHA-256、BM25 参数和证据文本哈希
- [生成档案](results/generation/)，按域、模型、条件、题目与 seed 保存阶段和终稿
- [新答案主视图分数](results/scores/)，检测输入与原始分数按检测器保存

生成复用 [v3 的实验代码与固定检索](../../README.md)和 [D 组原始答案、题单及人答分数](../../analysis/d_cross_domain/REPORT_ZH.md)。S 对应 v3 的 P。三格新生成仅运行 S、R、M。M 的初稿来自相应 D 组原档案。

## 复算

从本目录运行以下命令。冻结检索需要 `pyarrow` 和 `data/` 中两个经过哈希核对的 LoTTE technology/test parquet 分片。其余步骤沿用 v3 的 `harness` 环境与本地权重。

```powershell
& F:/Anaconda/envs/nlp/python.exe -B source/freeze_retrieval.py
& F:/Anaconda/envs/harness/python.exe -B source/generate.py --verify
& F:/Anaconda/envs/harness/python.exe -B source/score.py
& F:/Anaconda/envs/harness/python.exe -B source/compare.py
& F:/Anaconda/envs/harness/python.exe -B source/report.py
```

带 `--verify` 的生成入口逐阶段核对归档和请求哈希。去掉该参数会调用生成 API 补缺失阶段，需使用原实验配置的凭据。已核验的阶段支持续跑。
