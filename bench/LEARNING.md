# 1.1 学习任务地图

这里是教学脚手架，尚不能跑出完整性能报告。任务 A 的引擎计时核心仍由你实现；现有引擎源码没有代写。完整要求见 `doc/1.1-观测与正确性.md`。

| 任务 | 你实现的位置与目标 | 已准备的脚手架 |
| --- | --- | --- |
| A：每步计时 | `stats.StepRecord.gpu_busy`；`model_runner.py` 的 event / CPU 打点；`llm_engine.py` 收集 `step_records` 和 trace 回调。数据从 runner 流到 engine，统一秒；event 读数利用已有同步点。 | `StepRecord` 字段，单步比例测试和 GPU 验收测试 |
| B：请求观测与驱动 | `sequence.py` 记录到达、token 时间；`scheduler.py` 记录结束、抢占；`llm_engine.py` 收集 `RequestRecord`；`bench.run.drive` 按虚拟步注入请求；`bench.metrics.weighted_gpu_busy` 汇总。空闲虚拟步不计入 `num_steps`；汇总注意各步时长不同。 | 请求数据类与 TTFT/TBT 属性、四个负载、分组与分位数、报告、JSONL、CLI、warmup；假引擎 CPU 驱动测试 |
| C：正确性 | `bench.correctness.greedy_match`、`teacher_forced_nll`、`compare`。输出交给 HF 判分，再与 golden 比较。注意 next-token 对齐、只评分输出部分、使用均值容差。 | 固定 prompt、模型加载、生成、CLI、golden 文件读写、断言测试 |

所有上述已存在的关键算法入口都显式抛出 `NotImplementedError`。未给引擎新增核心实现。完成 A/B 后，CLI 才能访问引擎的观测记录。

本节仅保留 `steady_decode`、`mixed_long_short`、`kv_pressure`、`many_small`；移除了后续章节的并行采样、分叉输出、调度开关、重算/KV 水位报告和结束原因字段。

## 本机验收

```bash
uv run --isolated --no-project --python 3.12 --with pytest python -m pytest tests/test_1_1.py -q -rs --tb=short
```

不安装项目及 GPU 依赖。测试直接通过 importlib 加载纯 `stats.py`，不触发包的引擎导入。驱动测试的依赖适配仅在该测试内生效，结束后恢复，不设置全局假 torch。

当前无 torch 环境的结果：**5 failed、8 passed、3 skipped**（16 项正常收集）。5 个失败均来自明确 TODO：`test_gpu_busy`、`test_summarize`、`test_greedy_match`、`test_compare`、`test_drive_cpu`。保留普通失败，不用 xfail 掩盖尚未完成的任务。

跳过的是 `test_teacher_forced_nll`（需要真实 CPU torch）、`test_step_records` 和 `test_drive`（还需要 CUDA 和模型）。因此 NLL 的 TODO 尚未动态验收，GPU 引擎计时与请求记录也尚未验收；不能把本机结果解释为整节通过。
