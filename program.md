# autoresearch_xgb_multitask

目标：在固定时间预算内，通过自动化迭代 `train.py`（只改这一个文件），在包含大量无标签样本的多任务二分类数据上，最小化验证集平均 logloss（越低越好）。

## 文件约束

- `prepare.py`：只读。数据生成/读取、训练/验证划分、指标计算。
- `train.py`：可修改。模型、伪标签策略、超参、训练循环。
- 不能新增依赖，只能使用本目录 `pyproject.toml` 里的依赖。

## 快速开始

在本目录执行：

```bash
uv sync
uv run prepare.py
uv run train.py
```

默认会在 `~/.cache/autoresearch_xgb_multitask/` 生成一份合成数据：训练集包含大量缺失标签（无标签），验证集全量有标签。

## 指标与输出

`train.py` 最后会输出类似：

```
---
best_iter:              3
best_mean_val_logloss:  0.512345
best_task_a_logloss:    0.498765
best_task_b_logloss:    0.520123
best_task_c_logloss:    0.517147
training_seconds:       300.0
total_seconds:          305.2
tasks:                  task_a,task_b,task_c
```

主指标是 `best_mean_val_logloss`。

## 结果记录（可选）

你可以手动维护一个不提交到 git 的 `results.tsv`（仓库已默认忽略），格式：

```
commit	mean_val_logloss	status	description
```

其中 `status` 为 `keep` / `discard` / `crash`。

## 实验循环（建议）

LOOP：
1. 只修改 `train.py`：尝试不同伪标签阈值、伪标签权重、每轮加入伪标签数量、XGBoost 超参等。
2. 提交一个 commit。
3. 运行 `uv run train.py > run.log 2>&1`。
4. 从 `run.log` 提取 `best_mean_val_logloss`。
5. 若变好则保留，否则 reset 回滚。

