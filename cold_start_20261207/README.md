# 2026-12-07 | Reviews / PubMed 冷启动长批次

这是历史实验代码，**不是** 12 月 14 日的查询级路由或低置信度复查版。

## 对照怎么跑

- Reviews：3,037 个有效行、27 条查询；PubMed：2,960 个有效行、30 条查询。两表独立执行，从空视图库开始，保留所有查询标签均可作二元判定的行。
- 随机种子：0、5、6。每次查询已有 200 条均匀预热标签。Oracle 通过公开参考标签离线模拟，每读一个未读行计一次；没有在线模型请求。
- **方案 C**：原输出中的 `C_marginal`。视图用于间接复用，不执行蕴含硬剪枝。
- **SemMV 对照**：`semmv_style`。用公开模板关系、SemMV 的双向扫描代码和本地逻辑回归排序；不是含在线关系验证和视图维护的 SemMV 原版。
- **不额外补查 B**：`dynamic`。动态选择查询顺序；合并所有可用的已确认视图能直接确定的行，冲突行留给余量执行；大复用区仍有原来的每区 200 条随机抽查，不再做额外全局补查。
- 每条查询精确率、召回率都 ≥0.9 才记为双达标。表的平均值按查询和种子取平均。
- 这三组不强制同顺序；若专门比较执行器，另用原驱动的 `fixed` 分支。

## 运行

需要已有 SemViews 项目源码和 Python 依赖，以及已有 SemMV 仓库（含 benchmark）。本包只包含此轮实验代码及辅助模块，不复制外部仓库源码、数据、模型权重、逐行标签或实验产物。可用外部配置而非原机器硬编码路径。

```bash
python run_round.py --semviews-root /path/to/lotus-semviews-main --semmv-root /path/to/SemMV --output /path/to/output --seeds 0 5 6
```

可用 `--tables reviews` 和 `--seeds 0` 做快速检查。生成目录中 `direct/per_table.csv` 的 `dynamic`、`semmv_style` 分别是不额外补查 B、SemMV 对照；`scheme_c/per_table.csv` 的 `C_marginal` 是方案 C。默认会检查数据和双向扫描代码的摘要；若有可确认的等效文件（例如换行格式不同），可用 `--allow-input-drift` 继续，但应注明输入与归档不完全相同。

原始入口保留在 `experiments/results/semmv_cold_start_long_batch_20261207/replay.py` 和 `experiments/results/semmv_cold_start_scheme_c_20261207/replay_c.py`。唯一对历史源码的可移植性修改是将 SemMV 位置改为环境变量；数值方法和默认随机种子不改。


可选改进版（不改变此页记录的原始实验）：[无路由多视图 + 每查询至多 200 行定向复查](TARGETED_AUDIT.md)。
