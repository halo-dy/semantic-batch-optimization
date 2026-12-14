# 多视图直接复用：每查询最多 200 行定向复查

此入口沿用 2026-12-07 无路由的多视图执行器及动态调度。只把直接接受区和排除区原先各自的随机抽查，换成共用一个 **每查询最多 200 行** 的定向预算。没有添加查询级路由，也没有改变原始 `run_round.py` 的默认行为。

- 只使用已有 Oracle 标签训练轻量逻辑回归。优先重判与直接复用结果相反的高风险行，以 Oracle 判定覆盖。没有额外全局补查。
- 定向结果不作为随机样本外推。直接复用仍用原来的多视图合并与冲突剔除。
- 参考实验用 Reviews/PubMed、seed 0/5/6，从空视图库开始离线计数。

```bash
python cold_start_20261207/run_targeted_cap200.py \
  --semviews-root /path/to/lotus-semviews-main \
  --semmv-root /path/to/SemMV --output /path/to/output --seeds 0 5 6
python cold_start_20261207/test_targeted_audit_policy.py
```

结果写入指定输出目录的 `per_query.csv`，其中 `relation_audit_calls` 是复用区定向复查调用，不含原有预热。代码包不含模型、数据、凭据或实验输出。
