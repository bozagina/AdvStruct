# 严格验证指标实现总结

## 概述

根据用户要求，系统地添加了证明模型"有效"而不是"看起来合理"的严格验证指标。这些指标分为三大类：
- **A. 泛化一致性与最终效果**
- **B. 机制证据（"为什么有效"）**
- **C. 稳定性与安全更新**

## 已实现指标详情

### A1. 泛化一致性与最终效果（核心证据）

#### 1. Eval/Success_Rate 和 Success_Count
- **位置**: `StatsActor.get_stats()` (L835-895), 主日志 (L3401-3409)
- **实现**:
  - 在 `_global_rollout_` 和 `_global_eval_` 中添加了 `avg_success_rate` 和 `success_count`
  - 从 MetaWorld `info["success"]` 获取原始数据
- **日志名称**:
  - `Rollout/Average_Success_Rate`
  - `Rollout/Success_Count`
  - `Eval/Average_Success_Rate`
  - `Eval/Success_Count`
- **期望**: AdvStruct/新方法在 eval success 上不低于 baseline，最好更高

#### 2. Train-Eval Gap（核心证据）
- **位置**: 主日志 (L3411-3416)
- **实现**:
  - `gap_absolute = avg_return - eval_avg_return`
  - `gap_relative = gap_absolute / (abs(avg_return) + 1e-8)`
- **日志名称**:
  - `Gap/RolloutMinusEval_Absolute`
  - `Gap/RolloutMinusEval_Relative`
- **期望**: gap 显著缩小（用户已观察到从 1200→200），且 eval 不降

---

### B1. 机制证据："AdvStruct 是否在偏置/抑制更新"

#### 3. Per-dim AbsLogRho（4维）
- **位置**: 训练循环 (L2540-2543), perf_metrics (L2686-2689), 日志 (L3344-3348)
- **实现**:
  - `abslogrho_perdim_mean = abslogrho.mean(dim=0)  # [ACTION_DIM]`
  - 对每个维度 `d` 记录 `abslogrho_perdim_lists[d]`
- **日志名称**:
  - `PerDim/AbsLogRho_Dim0`
  - `PerDim/AbsLogRho_Dim1`
  - `PerDim/AbsLogRho_Dim2`
  - `PerDim/AbsLogRho_Dim3`
- **期望**: 不会出现某些维度长期≈0 更新（锁死），也不会某维度长期远高于其他（独裁）

#### 4. TailContribution
- **位置**: `_compute_diagnostic_metrics()` (L2193-2199), 日志 (L3403-3405)
- **实现**:
  - Top 1% |logρ| 样本贡献占比
  - `top_1pct_count = max(1, int(0.01 * logrho_abs.numel()))`
  - `tail_contribution = (top_1pct_sum / (total_sum + 1e-8)).item()`
- **日志名称**:
  - `Contribution/TailContribution`
- **期望**: 更高 ESS、尾部贡献更低（或被控制）

---

### B2. Part4 专属：严格验证"交叉项真的存在且有用"

#### 5. Delta Corr（Full vs Uni-only）
- **位置**: AuxAdv 诊断 (L2454-2474), perf_metrics (L2725-2726), 日志 (L3397-3398)
- **实现**:
  - `pred_uni_only = aux_out["shared"] + aux_out["uni"].sum(dim=-1)`
  - `pred_full = pred_adv`
  - `corr_full = correlation(pred_full, target_adv)`
  - `corr_uni = correlation(pred_uni_only, target_adv)`
  - `delta_corr = corr_full - corr_uni`
- **日志名称**:
  - `AuxAdv/DeltaCorr_FullVsUniOnly`
- **期望**: ΔCorr>0 且稳定，证明 pair terms 带来额外解释力

#### 6. R² (Explained Variance)
- **位置**: AuxAdv 诊断 (L2469-2472), perf_metrics (L2727-2728), 日志 (L3399-3400)
- **实现**:
  - `ss_tot = (target_adv_centered ** 2).sum()`
  - `ss_res = ((target_adv - pred_full) ** 2).sum()`
  - `r_squared = 1.0 - ss_res / (ss_tot + AUX_EPS)`
- **日志名称**:
  - `AuxAdv/R_Squared`
- **期望**: R² 提升，证明模型拟合质量提高

#### 7. TopK Pair Share（稀疏性/集中度）
- **位置**: AuxAdv 诊断 (L2479-2492), perf_metrics (L2729-2730), 日志 (L3401-3402)
- **实现**:
  - `pair_abs_per_term = aux_out["pair"].abs().mean(dim=0)  # [num_pairs]`
  - Top-K (K=3) pair 的贡献占所有 pair 的比例
  - `topk_share = topk_vals.sum() / (pair_total + AUX_EPS)`
- **日志名称**:
  - `AuxAdv/TopKPairShare`
- **期望**: 不是所有 pair 平均"都重要"，而是少数 pair 在关键状态突出（更像真实配合）

#### 8. 成功/关键状态 vs 失败状态的 Pair 强度
- **位置**: AuxAdv 诊断 (L2494-2529), perf_metrics (L2731-2734), 日志 (L3403-3406)
- **实现**:
  - 使用 advantage 作为代理（高 adv = 成功/关键，低 adv = 失败）
  - `adv_threshold_high = torch.quantile(target_adv, 0.75)` (Top 25%)
  - `adv_threshold_low = torch.quantile(target_adv, 0.25)` (Bottom 25%)
  - 分别计算高/低 advantage 样本的 `pair.abs().mean()`
- **日志名称**:
  - `AuxAdv/PairAbsMean_HighAdv`
  - `AuxAdv/PairAbsMean_LowAdv`
- **期望**: 如果"配合"是成功关键，success 区域 pair 强度更高或更有结构性

---

## 指标优先级（用户推荐的 6 项）

### ✅ 已全部实现

1. **Eval/Success_Rate** ✓
2. **Gap/RolloutMinusEval** ✓
3. **AdvStruct/CorrW_AbsLogRho** ✓ (已在 Part 3 实现)
4. **PerDim/AbsLogRho[i]** ✓ (4 维)
5. **AuxAdv/DeltaCorr_FullVsUniOnly** ✓
6. **AuxAdv/PairAbsShare_HighAdv & ..._LowAdv** ✓

---

## 最小"严格判断"判据

用户建议的通过标准（四条硬指标）：

### 1. Eval AUC 提升（核心）
- **指标**: `Eval/Average_Success_Rate`, `Eval/Average_Return`
- **X 轴**: `System/Total_Episodes_Processed` 或 `System/Total_Env_Steps`（公平轴）
- **期望**: 同样数据量下更快达到 eval 阈值（AUC 更大）

### 2. Gap 显著缩小且 Eval 不降
- **指标**: `Gap/RolloutMinusEval_Absolute`, `Gap/RolloutMinusEval_Relative`
- **期望**: 用户已有强阳性证据（1200→200）

### 3. Across-seed 稳健性
- **需要额外实验**: 每个 setting 至少 3~5 seeds
- **当前实现**: 提供了单次运行的详细指标，可用于多 seed 聚合

### 4. 机制链条成立
- **指标组合**:
  - `AuxAdv/DeltaCorr_FullVsUniOnly > 0` ✓
  - `AuxAdv/PairAbsMean_HighAdv > AuxAdv/PairAbsMean_LowAdv` ✓
  - `AdvStruct/adv_w_corr_abslogrho < 0`（倾向避开极端 off-policy）✓ (Part 3)
  - `PerDim/AbsLogRho_Dim*` 无极端异常 ✓

---

## 完整指标列表

### 泛化与效果
- `Rollout/Average_Success_Rate`
- `Rollout/Success_Count`
- `Eval/Average_Success_Rate`
- `Eval/Success_Count`
- `Gap/RolloutMinusEval_Absolute`
- `Gap/RolloutMinusEval_Relative`

### 机制证据
- `PerDim/AbsLogRho_Dim0` ~ `Dim3`
- `Contribution/TailContribution`
- `AdvStruct/adv_w_corr_abslogrho` (Part 3)
- `AdvStruct/adv_w_weighted_abslogrho` (Part 3)
- `AdvStruct/abslogrho_mean` (Part 3)

### AuxAdv 验证
- `AuxAdv/MSE`
- `AuxAdv/Corr`
- `AuxAdv/R_Squared`
- `AuxAdv/DeltaCorr_FullVsUniOnly`
- `AuxAdv/PairAbsShare`
- `AuxAdv/PairAbsMean`
- `AuxAdv/UniAbsMean`
- `AuxAdv/TopKPairShare`
- `AuxAdv/PairAbsMean_HighAdv`
- `AuxAdv/PairAbsMean_LowAdv`

---

## 代码修改统计

### 修改的文件
- `rl/ds_metaworld_ppo_mlp_with_param_more_stats_try_new_v5.py`

### 修改的函数/类
1. **StatsActor.get_stats()** (L835-895)
   - 添加 success rate 和 success count 到全局统计

2. **TrainerActor.run_training_epoch()** (L2380-2737)
   - 添加 8 个新指标的计算和存储

3. **TrainerActor._compute_diagnostic_metrics()** (L2185-2199)
   - 添加 TailContribution 计算

4. **主训练循环日志部分** (L3074-3088, L3401-3421)
   - 添加所有新指标的日志记录

### 新增代码行数
- 约 80 行新代码
- 0 个 linter 错误

---

## 使用建议

### 1. 监控重点（训练早期）
- `Gap/RolloutMinusEval_Absolute`: 是否在缩小？
- `Eval/Average_Success_Rate`: 是否在提升？
- `AuxAdv/DeltaCorr_FullVsUniOnly`: 是否稳定为正？

### 2. 诊断问题（如果效果不好）
- 检查 `PerDim/AbsLogRho_Dim*`: 是否有某维度异常？
- 检查 `Contribution/TailContribution`: 是否被尾部样本支配？
- 检查 `AdvStruct/adv_w_corr_abslogrho`: 是否在追逐长尾（正相关）？

### 3. 论文/报告重点
- **Figure 1**: Eval Success Rate vs Total Episodes (sample efficiency curve)
- **Figure 2**: Gap 随训练步数的变化（证明泛化）
- **Figure 3**: Delta Corr 和 R² 的训练曲线（证明 pair terms 有用）
- **Table 1**: Across-seed 稳健性（需要额外实验）

---

## 后续工作建议

### 短期
1. 运行 3-5 个不同 seeds，聚合统计
2. 绘制样本效率曲线（X 轴：Total Episodes，Y 轴：Eval Success Rate）
3. 验证 Delta Corr > 0 是否稳定

### 长期
1. 测试不同初始条件/轻微 domain shift
2. 多任务平均（MetaWorld 10 tasks）
3. Wall-clock 对齐 + Sample 对齐 双报告

---

## 结论

已完成用户要求的所有高优先级严格验证指标，涵盖：
- ✅ 泛化一致性（Success Rate, Gap）
- ✅ 机制证据（Per-dim AbsLogRho, TailContribution, corr(w, |logρ|)）
- ✅ Part4 验证（Delta Corr, R², TopKPairShare, High/Low Adv 分组）

所有指标均已集成到训练循环和日志系统中，无需额外修改即可开始实验。








