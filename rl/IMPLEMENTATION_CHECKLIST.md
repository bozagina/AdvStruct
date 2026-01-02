# 诊断指标实现检查清单

## 📋 实现概览

```
┌─────────────────────────────────────────────────────────────┐
│                      训练循环流程                              │
└─────────────────────────────────────────────────────────────┘
                            │
        ┌───────────────────┼───────────────────┐
        │                   │                   │
    ┌───▼────┐        ┌─────▼─────┐      ┌─────▼─────┐
    │ Rollout│        │ Inference │      │  Trainer  │
    │ Worker │        │   Actor   │      │   Actor   │
    └───┬────┘        └─────┬─────┘      └─────┬─────┘
        │                   │                   │
        │  Experience       │  Policy           │  Broadcast
        │  + Metadata       │  Version          │  Weights
        │                   │                   │
        ▼                   ▼                   ▼
    ┌───────────────────────────────────────────────┐
    │          ReplayBuffer (扩展后)                 │
    │  • policy_version (每条样本)                  │
    │  • insert_step (全局递增ID)                   │
    │  • insert_timestamp (Unix时间)                │
    │  • behaviour_logp (已存在)                    │
    ├───────────────────────────────────────────────┤
    │  新增方法:                                     │
    │  • update_policy_version()                   │
    │  • get_buffer_diagnostics()                  │
    │  • sample_sequences_with_window()            │
    └───────────────────────────────────────────────┘
                            │
                            ▼
                    ┌───────────────┐
                    │   诊断模块     │
                    │ • Staleness   │
                    │ • IS Ratio    │
                    │ • Window Stats│
                    └───────────────┘
```

---

## ✅ 实施检查清单

### 阶段 1: 数据结构扩展

- [ ] **1.1 修改 Experience 类** (第358-368行)
  ```python
  # 添加三个新字段
  policy_version: int = 0
  insert_step: int = 0
  insert_timestamp: float = 0.0
  ```
  - 文件: `ds_metaworld_ppo_mlp_with_param copy.py`
  - 位置: 第358行开始
  - 预计耗时: 5分钟
  - 风险: 低

---

### 阶段 2: ReplayBuffer 扩展

- [ ] **2.1 添加版本追踪字段** (第486-492行)
  ```python
  def __init__(self, capacity, seed):
      # 原有代码...
      self.global_insert_counter = 0
      self.current_policy_version = 0
  ```
  - 文件: `ds_metaworld_ppo_mlp_with_param copy.py`
  - 位置: ReplayBufferActor.__init__
  - 预计耗时: 2分钟
  - 风险: 低

- [ ] **2.2 修改 add_trajectory 方法** (第494-495行)
  ```python
  def add_trajectory(self, traj, done, last_obs):
      import time
      current_time = time.time()
      
      # 为每个 Experience 填充诊断字段
      for exp in traj:
          exp.policy_version = self.current_policy_version
          exp.insert_step = self.global_insert_counter
          exp.insert_timestamp = current_time
      
      self.buffer.append((traj, done, last_obs))
      self.global_insert_counter += 1
  ```
  - 文件: `ds_metaworld_ppo_mlp_with_param copy.py`
  - 位置: ReplayBufferActor.add_trajectory
  - 预计耗时: 10分钟
  - 风险: 中（需要测试性能影响）

- [ ] **2.3 新增 update_policy_version 方法**
  ```python
  def update_policy_version(self, new_version: int):
      """由 Trainer 在每次 broadcast 后调用"""
      self.current_policy_version = new_version
  ```
  - 文件: `ds_metaworld_ppo_mlp_with_param copy.py`
  - 位置: ReplayBufferActor（新增方法）
  - 预计耗时: 5分钟
  - 风险: 低

- [ ] **2.4 新增 get_buffer_diagnostics 方法**
  - 参考: `DIAGNOSTIC_EXTENSION_PLAN.md` 第 2.4 节
  - 文件: `ds_metaworld_ppo_mlp_with_param copy.py`
  - 位置: ReplayBufferActor（新增方法）
  - 预计耗时: 30分钟
  - 风险: 低
  - 代码行数: ~80行

- [ ] **2.5 (可选) 新增 sample_sequences_with_window 方法**
  - 参考: `DIAGNOSTIC_EXTENSION_PLAN.md` 第 2.5 节
  - 文件: `ds_metaworld_ppo_mlp_with_param copy.py`
  - 位置: ReplayBufferActor（新增方法）
  - 预计耗时: 40分钟
  - 风险: 中
  - 优先级: 低（可后续添加）

---

### 阶段 3: Worker 修改

- [ ] **3.1 修改 RolloutWorkerActor._process_traj** (第718-745行)
  ```python
  # 在创建 Experience 时添加诊断字段（预填充为 0）
  Experience(
      # ... 原有字段 ...
      policy_version=0,      # 由 ReplayBuffer 填充
      insert_step=0,         # 由 ReplayBuffer 填充
      insert_timestamp=0.0,  # 由 ReplayBuffer 填充
  )
  ```
  - 文件: `ds_metaworld_ppo_mlp_with_param copy.py`
  - 位置: RolloutWorkerActor._process_traj
  - 预计耗时: 5分钟
  - 风险: 低

---

### 阶段 4: 主训练循环修改

- [ ] **4.1 添加策略版本计数器** (第1571行之前)
  ```python
  # 在主循环开始前初始化
  policy_version_counter = 0
  ```
  - 文件: `ds_metaworld_ppo_mlp_with_param copy.py`
  - 位置: main() 函数，while 循环之前
  - 预计耗时: 2分钟
  - 风险: 低

- [ ] **4.2 每次 broadcast 后更新版本号** (第1584-1587行)
  ```python
  # 同步权重后
  ray.get([broadcast_task] + receive_tasks)
  
  # 更新策略版本
  policy_version_counter += 1
  for rb in replay_buffers:
      rb.update_policy_version.remote(policy_version_counter)
  ```
  - 文件: `ds_metaworld_ppo_mlp_with_param copy.py`
  - 位置: 主训练循环，broadcast 之后
  - 预计耗时: 5分钟
  - 风险: 低

- [ ] **4.3 定期获取 buffer 诊断信息** (第1592-1623行)
  ```python
  if current_time - last_log_time > LOG_INTERVAL_SECONDS:
      # ... 原有代码 ...
      
      # 获取 buffer 诊断
      from rl.buffer_diagnostics import (
          aggregate_buffer_diagnostics,
          log_buffer_diagnostics_to_tensorboard_and_swanlab,
          get_buffer_health_score,
      )
      
      buffer_diag_list = ray.get([
          rb.get_buffer_diagnostics.remote() 
          for rb in replay_buffers
      ])
      buffer_diag = aggregate_buffer_diagnostics(buffer_diag_list)
      
      # 记录诊断信息
      log_buffer_diagnostics_to_tensorboard_and_swanlab(
          buffer_diag=buffer_diag,
          global_step=global_step,
          writer=writer,
      )
      
      # 计算健康度评分
      health_score = get_buffer_health_score(buffer_diag)
      if health_score < 50:
          print(f"[Warning] Buffer 健康度过低: {health_score:.1f}/100")
  ```
  - 文件: `ds_metaworld_ppo_mlp_with_param copy.py`
  - 位置: 主循环日志记录部分
  - 预计耗时: 15分钟
  - 风险: 低

---

### 阶段 5: 训练器中的 IS Ratio 诊断

- [ ] **5.1 在 TrainerActor.run_training_epoch 中添加 IS ratio 诊断**
  ```python
  # 在训练循环的适当位置（如第一个 mini-batch 后）
  if i == 0 and self.rank == 0:  # 只在 rank-0 计算，避免重复
      from rl.buffer_diagnostics import (
          compute_importance_sampling_ratio_diagnostics,
      )
      
      is_diag = compute_importance_sampling_ratio_diagnostics(
          obs_t=mini_obs,
          act_token_t=mini_act_token,
          logp_old_t=logp_old_batch[:len(mini_obs)],
          model=self.model,
          max_ratio=10.0,
      )
      
      # 存储到 perf_metrics 中返回
      perf_metrics["is_ratio_diag"] = is_diag
  ```
  - 文件: `ds_metaworld_ppo_mlp_with_param copy.py`
  - 位置: TrainerActor.run_training_epoch，训练循环内
  - 预计耗时: 20分钟
  - 风险: 中（需要处理分布式情况）

- [ ] **5.2 在主循环中记录 IS ratio 诊断**
  ```python
  # 在日志记录部分
  if current_time - last_log_time > LOG_INTERVAL_SECONDS:
      # ... 原有代码 ...
      
      # 记录 IS ratio 诊断
      from rl.buffer_diagnostics import (
          log_is_ratio_diagnostics_to_tensorboard_and_swanlab,
      )
      
      is_diag = perf_metrics_list[0].get("is_ratio_diag", None)
      if is_diag is not None:
          log_is_ratio_diagnostics_to_tensorboard_and_swanlab(
              is_diag=is_diag,
              global_step=global_step,
              writer=writer,
          )
  ```
  - 文件: `ds_metaworld_ppo_mlp_with_param copy.py`
  - 位置: 主循环日志记录部分
  - 预计耗时: 10分钟
  - 风险: 低

---

### 阶段 6: 可视化工具（可选）

- [ ] **6.1 添加 ratio vs staleness 散点图**
  - 文件: `rl/plot_utils.py`
  - 新增函数: `make_is_ratio_scatter_plot()`
  - 预计耗时: 40分钟
  - 风险: 低
  - 优先级: 低

- [ ] **6.2 添加策略版本分布直方图**
  - 文件: `rl/plot_utils.py`
  - 新增函数: `make_policy_version_histogram()`
  - 预计耗时: 30分钟
  - 风险: 低
  - 优先级: 低

---

## 🧪 测试计划

### 单元测试

- [ ] **测试 1: Experience 字段序列化**
  ```python
  # 验证新增字段不影响序列化
  exp = Experience(...)
  # 确保可以通过 ray.put/get 传输
  ```

- [ ] **测试 2: ReplayBuffer 版本更新**
  ```python
  # 验证版本号正确传播到每个 Experience
  buffer.update_policy_version(5)
  buffer.add_trajectory(traj, done, last_obs)
  # 检查 traj 中所有 exp.policy_version == 5
  ```

- [ ] **测试 3: 诊断统计准确性**
  ```python
  # 构造已知分布的样本，验证统计量计算正确
  ```

### 集成测试

- [ ] **测试 4: 完整训练循环**
  ```bash
  # 运行小规模训练（100步），验证：
  # 1. 版本号正常递增
  # 2. 诊断信息正常记录
  # 3. 无性能显著下降
  ```

- [ ] **测试 5: 多 buffer 聚合**
  ```python
  # 如果有多个 ReplayBuffer，验证聚合逻辑正确
  ```

---

## 📊 预期输出指标

实施后，TensorBoard/SwanLab 将新增以下指标组：

### Buffer 健康度
- `Buffer/Total_Trajectories`
- `Buffer/Total_Steps`
- `Buffer/Current_Policy_Version`
- `Buffer/Policy_Version_Span` - 版本跨度
- `Buffer/Old_Sample_Ratio` - 旧样本占比

### Staleness 统计
- `Buffer/Staleness_Time/mean_seconds` - 平均陈旧时间
- `Buffer/Staleness_Time/p90_seconds` - 90分位陈旧时间
- `Buffer/Staleness_Step/mean_steps` - 平均陈旧步数
- `Buffer/Staleness_Step/p99_steps` - 99分位陈旧步数

### IS Ratio 诊断
- `IS_Ratio/ratio_mean` - 平均 ratio
- `IS_Ratio/ratio_std` - ratio 标准差
- `IS_Ratio/ratio_p90` - 90分位 ratio
- `IS_Ratio/ratio_gt_2_percent` - 超过2的样本占比
- `IS_Ratio/ess_norm` - 归一化有效样本量

---

## ⚠️ 注意事项

### 性能影响
- **预期开销**: < 1% 训练时间
- **内存开销**: 每个 Experience 增加 16 bytes（3个标量字段）
- **建议**: 诊断统计设为低频（每50-100步），避免影响吞吐量

### 向后兼容性
- 新增字段有默认值，不影响现有代码
- 可以逐步启用诊断功能

### 分布式注意事项
- `policy_version` 需要在所有 ReplayBuffer 间同步
- IS ratio 诊断只在 rank-0 计算，避免重复开销

---

## 📈 实施进度跟踪

| 阶段 | 任务数 | 已完成 | 进度 | 预计时间 |
|------|--------|--------|------|----------|
| 1. 数据结构 | 1 | 0 | ░░░░░░░░░░ 0% | 5分钟 |
| 2. ReplayBuffer | 4 | 0 | ░░░░░░░░░░ 0% | 1.5小时 |
| 3. Worker | 1 | 0 | ░░░░░░░░░░ 0% | 5分钟 |
| 4. 主循环 | 3 | 0 | ░░░░░░░░░░ 0% | 20分钟 |
| 5. 训练器 | 2 | 0 | ░░░░░░░░░░ 0% | 30分钟 |
| 6. 可视化 | 2 | 0 | ░░░░░░░░░░ 0% | 1小时 |
| **总计** | **13** | **0** | ░░░░░░░░░░ **0%** | **~4小时** |

*(可选任务不计入必需时间)*

---

## 🎯 里程碑

- [ ] **Milestone 1**: 基础数据结构扩展完成（阶段 1-3）
- [ ] **Milestone 2**: Buffer 诊断功能可用（阶段 2.1-2.4, 4.1-4.3）
- [ ] **Milestone 3**: IS Ratio 诊断集成（阶段 5）
- [ ] **Milestone 4**: 完整测试通过
- [ ] **Milestone 5**: 可视化工具完善（可选）

---

## 📚 相关文档

- 详细实施方案: `DIAGNOSTIC_EXTENSION_PLAN.md`
- 诊断工具API: `buffer_diagnostics.py`
- 指标工具API: `metrics_utils.py`
- 重构总结: `REFACTORING_SUMMARY.md`

