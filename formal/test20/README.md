# B3 正式测试清单

以测试池 100 题为起点，排除展示题 -1016371113458139968。抽题种子 20261119，生成 seed 1729、2718。对 UTF-8 字符串 `B3-test20|20261119|<task_id>` 取 SHA-256，按哈希、题号升序取前 20；在这 20 题内以 `B3-test20-audit|20261119|<task_id>` 同法取前 5 题。语义核查覆盖这 5 题的两个 seed、P→PM 和 RP→RPM；程序结构检查覆盖全部 80 条链。

[机器清单](manifest.json) · [正式运行目录](../../runs/test20_two_seeds/)

| 抽样顺序 | 测试题号 | 原题 | 语义核查 |
|---:|---|---|---|
| 1 | 1134137436027221870 | Who forged the ring in lord of the rings? |  |
| 2 | -4488762816493062068 | Who wrote a romance called le morte d'arthur about the death of king arthur? |  |
| 3 | -5369316937466876758 | Where was the biggest gold nugget ever found? | 是 |
| 4 | -4465070934230250382 | What did modern conservatives in the 1980s want to reduce? |  |
| 5 | 8374920161078411955 | Who sings you've got a friend in me in toy story 2? |  |
| 6 | -456507843510379778 | Record for three pointers in a game ncaa? | 是 |
| 7 | -3176814404414677007 | When did the us enter the second world war in europe? |  |
| 8 | 5650367261587015274 | When did pakistan won olympic gold medal in hockey for the first time? |  |
| 9 | 7401391772300015182 | When did george mason go to the final four? |  |
| 10 | 8450376111876739069 | When did harry potter and the sorcerer's stone movie come out? | 是 |
| 11 | 2162316589148294435 | How many jimmy john's are there in the world? |  |
| 12 | -2959456816814051630 | In day of the locust where is tod hackett originally from? |  |
| 13 | 2260680157828850192 | Who wins at the end of friday night lights? |  |
| 14 | 2274254713043412591 | Which is the latest version of ubuntu operating system? |  |
| 15 | -5915617794689671991 | How many goals scored ronaldo in his career? |  |
| 16 | 3121525591331971729 | Who played mary in the passion of christ? | 是 |
| 17 | -1474157532052413569 | Who did meg's voice first on family guy? |  |
| 18 | -2235113531332863644 | Who does seth curry's brother play for? | 是 |
| 19 | -4456614433280196572 | What season does meredith and derek get married in grey's anatomy? |  |
| 20 | -1063384813869018084 | Names of the rivers in the garden of eden? |  |
