# 外部资源与归档范围

仓库包括 v3 工作流源码、冻结题目和检索片段、已生成的答案及运行记录、逐条评分和分析。项目根目录的归档复算命令直接使用这些评分。检测缓存、历史初版 ZIP、模型权重及访问凭据保存在仓库之外。

## 重新运行模型

根据 [config.json](../config.json) 的模型清单、版本及校验信息准备模型，按本地目录调整路径。[requirements-detection.txt](../requirements-detection.txt)列出检测环境依赖。MAGE 的历史评分脚本会从仓库同级的 shared_models/mage_0d82ca0 载入权重。模型生成请求通过环境变量读取 API 密钥，具体变量见 [live_transport.py](../source/live_transport.py) 和各实验入口。

## 重新冻结 LFRQA 检索片段

归档包含[原 20 题检索片段](../formal/module_transfer/data/lfrqa_retrieval.json)和[新增 20 题检索片段](../formal/module_transfer_40/data/lfrqa_retrieval.json)。如需从完整 LoTTE technology/test 文档重算，下载以下两份 Parquet 分片到 formal/module_transfer/data/，使用表中的本地文件名。运行代码会核对 [freeze_retrieval.py](../formal/module_transfer/source/freeze_retrieval.py) 中保存的 SHA-256。

| 原始分片 | 本地文件名 |
| --- | --- |
| [test-00000-of-00002.parquet](https://huggingface.co/datasets/mteb/LoTTE/resolve/f57e842/technology_forum-corpus/test-00000-of-00002.parquet) | technology_test_0.parquet |
| [test-00001-of-00002.parquet](https://huggingface.co/datasets/mteb/LoTTE/resolve/f57e842/technology_forum-corpus/test-00001-of-00002.parquet) | technology_test_1.parquet |

LFRQA 的问题与人答取自 [RAG-QA Arena](https://github.com/awslabs/rag-qa-arena)。检索文档来自 [LoTTE](https://huggingface.co/datasets/mteb/LoTTE/tree/main/technology_forum-corpus)。
