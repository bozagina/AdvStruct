# 🔍 指标实现检查报告

## 检查时间
2025-12-28

## 问题发现与修复

### ❌ 问题 1: Per-dim AbsLogRho 依赖 AdvStruct（已修复）

**问题描述**：
- `abslogrho_mean` 和 `abslogrho_perdim_*` 指标仅在 `adv_struct_mode != "none"` 时计算
- 这些指标应该是**通用诊断指标**，用于检测"某些维度长期不更新"或"某维度支配"
- 不应该只在 AdvStruct 模式下才有

**修复位置**：
1. **计算逻辑** (L2558-2568)：
   - 将 `abslogrho` 计算移到 AdvStruct 分支外
   - 在计算 `ratio` 后立即计算通用指标

```python
# ========== B1) Per-dim AbsLogRho（通用诊断，不依赖 AdvStruct）==========
with torch.no_grad():
    abslogrho = torch.abs(torch.log(ratio.clamp(min=1e-8)))  # [B, ACTION_DIM]
    abslogrho_perdim_mean = abslogrho.mean(dim=0)  # [ACTION_DIM]
    for d in range(ACTION_DIM):
        abslogrho_perdim_lists[d].append(abslogrho_perdim_mean[d].item())
    abslogrho_mean_list.append(abslogrho.mean().item())
```

2. **perf_metrics** (L2735-2741)：
   - 将指标添加移到 `if adv_struct_losses:` 分支外

```python
# B1) Per-dim abslogrho（通用诊断，不依赖 AdvStruct）
if abslogrho_mean_list:
    perf_metrics["abslogrho_mean"] = np.mean(abslogrho_mean_list)
for d in range(ACTION_DIM):
    if abslogrho_perdim_lists[d]:
        perf_metrics[f"abslogrho_perdim_{d}"] = np.mean(abslogrho_perdim_lists[d])
```

3. **日志记录** (L3399-3406)：
   - 将日志记录移到 `if 'adv_struct_loss'` 分支外
   - 修改日志路径：`abslogrho_mean` 从 `AdvStruct/abslogrho_mean` 改为 `Ratio/AbsLogRho_Mean`

```python
# B1) Per-dim abslogrho（通用诊断，不依赖 AdvStruct）
if 'abslogrho_mean' in perf_metrics_list[0]:
    log_metrics['Ratio/AbsLogRho_Mean'] = perf_metrics_list[0]['abslogrho_mean']
for d in range(ACTION_DIM):
    key = f'abslogrho_perdim_{d}'
    if key in perf_metrics_list[0]:
        log_metrics[f'PerDim/AbsLogRho_Dim{d}'] = perf_metrics_list[0][key]
```

**修复后效果**：
✅ 无论是否启用 AdvStruct，都会计算和记录 Per-dim AbsLogRho 指标
✅ 可以在 baseline（ADV_STRUCT_MODE=none）下也监控这些指标

---

## ✅ 确认正确的实现

### 1. Eval/Success_Rate 和 Success_Count
**状态**: ✅ 正确实现

**实现位置**：
- `StatsActor.get_stats()` (L835-895)
- 主日志 (L3484-3492)

**验证**：
- ✅ 在 `_global_rollout_` 和 `_global_eval_` 中都有 `avg_success_rate` 和 `success_count`
- ✅ 从 MetaWorld `info["success"]` 正确获取数据
- ✅ 日志路径正确：`Rollout/Average_Success_Rate`, `Eval/Average_Success_Rate`

---

### 2. Train-Eval Gap
**状态**: ✅ 正确实现

**实现位置**：
- 主日志 (L3494-3499)

**验证**：
- ✅ 计算公式正确：
  ```python
  gap_absolute = avg_return - eval_avg_return
  gap_relative = gap_absolute / (abs(avg_return) + 1e-8)
  ```
- ✅ 日志路径正确：`Gap/RolloutMinusEval_Absolute`, `Gap/RolloutMinusEval_Relative`

---

### 3. Per-dim AbsLogRho（4维）
**状态**: ✅ 修复后正确

**实现位置**：
- 计算：L2558-2568（通用，不依赖 AdvStruct）
- perf_metrics：L2735-2741
- 日志：L3399-3406

**验证**：
- ✅ 计算逻辑正确：`abslogrho = torch.abs(torch.log(ratio.clamp(min=1e-8)))`
- ✅ Per-dim 平均正确：`abslogrho.mean(dim=0)`（按维度平均）
- ✅ 不依赖 AdvStruct，所有模式下都会计算
- ✅ 日志路径合理：`PerDim/AbsLogRho_Dim0` ~ `Dim3`

---

### 4. TailContribution
**状态**: ✅ 正确实现

**实现位置**：
- `_compute_diagnostic_metrics()` (L2193-2199)
- 日志 (L3486-3488)

**验证**：
- ✅ 计算逻辑正确：Top 1% |logρ| 样本的贡献占比
  ```python
  top_1pct_count = max(1, int(0.01 * logrho_abs.numel()))
  logrho_abs_sorted, _ = torch.sort(logrho_abs.view(-1), descending=True)
  top_1pct_sum = logrho_abs_sorted[:top_1pct_count].sum()
  tail_contribution = (top_1pct_sum / (total_sum + 1e-8)).item()
  ```
- ✅ 日志路径正确：`Contribution/TailContribution`

---

### 5. AuxAdv Delta Corr（Full vs Uni-only）
**状态**: ✅ 正确实现

**实现位置**：
- AuxAdv 诊断 (L2454-2474)
- perf_metrics (L2757-2758)
- 日志 (L3418-3419)

**验证**：
- ✅ Uni-only 预测正确：`pred_uni_only = aux_out["shared"] + aux_out["uni"].sum(dim=-1)`
- ✅ Full 预测正确：`pred_full = pred_adv`
- ✅ Delta Corr 计算正确：`delta_corr = corr_full - corr_uni`
- ✅ 日志路径正确：`AuxAdv/DeltaCorr_FullVsUniOnly`

---

### 6. AuxAdv R²
**状态**: ✅ 正确实现

**实现位置**：
- AuxAdv 诊断 (L2469-2472)
- perf_metrics (L2759-2760)
- 日志 (L3420-3421)

**验证**：
- ✅ R² 计算公式正确：
  ```python
  ss_tot = (target_adv_centered ** 2).sum()
  ss_res = ((target_adv - pred_full) ** 2).sum()
  r_squared = 1.0 - ss_res / (ss_tot + AUX_EPS)
  ```
- ✅ 日志路径正确：`AuxAdv/R_Squared`

---

### 7. AuxAdv TopK Pair Share
**状态**: ✅ 正确实现

**实现位置**：
- AuxAdv 诊断 (L2479-2492)
- perf_metrics (L2761-2762)
- 日志 (L3422-3423)

**验证**：
- ✅ 计算逻辑正确：Top-3 pair 的贡献占所有 pair 的比例
  ```python
  pair_abs_per_term = aux_out["pair"].abs().mean(dim=0)  # [num_pairs]
  topk = min(3, pair_abs_per_term.numel())
  topk_vals, _ = torch.topk(pair_abs_per_term, k=topk)
  topk_share = topk_vals.sum() / (pair_total + AUX_EPS)
  ```
- ✅ 边界条件处理正确（pair 为空时返回 0.0）
- ✅ 日志路径正确：`AuxAdv/TopKPairShare`

---

### 8. AuxAdv 成功/失败分组指标
**状态**: ✅ 正确实现（使用 advantage 作为代理）

**实现位置**：
- AuxAdv 诊断 (L2494-2535)
- perf_metrics (L2763-2766)
- 日志 (L3424-3427)

**验证**：
- ✅ 高/低 advantage 分组正确：
  ```python
  adv_threshold_high = torch.quantile(target_adv, 0.75)  # Top 25%
  adv_threshold_low = torch.quantile(target_adv, 0.25)   # Bottom 25%
  ```
- ✅ Pair 强度计算正确：`aux_out["pair"][mask].abs().mean()`
- ✅ 边界条件处理正确
- ✅ 日志路径正确：`AuxAdv/PairAbsMean_HighAdv`, `AuxAdv/PairAbsMean_LowAdv`

**注意**：
- 由于训练循环中无法直接获得 episode-level 的 success/failure 标签
- 使用 advantage 作为代理（高 adv ≈ 成功/关键状态，低 adv ≈ 失败状态）
- 这是一个合理的近似，因为高 advantage 的状态-动作对更有可能导致成功

---

## 📊 指标分类总结

### A. 泛化一致性（证明"有用"）
| 指标 | 状态 | 日志路径 |
|------|------|---------|
| Eval Success Rate | ✅ | `Eval/Average_Success_Rate` |
| Eval Success Count | ✅ | `Eval/Success_Count` |
| Rollout Success Rate | ✅ | `Rollout/Average_Success_Rate` |
| Rollout Success Count | ✅ | `Rollout/Success_Count` |
| Gap Absolute | ✅ | `Gap/RolloutMinusEval_Absolute` |
| Gap Relative | ✅ | `Gap/RolloutMinusEval_Relative` |

### B. 机制证据（证明"为什么有用"）
| 指标 | 状态 | 日志路径 | 依赖 AdvStruct |
|------|------|---------|---------------|
| Per-dim AbsLogRho (4维) | ✅ 修复 | `PerDim/AbsLogRho_Dim0~3` | ❌ 通用 |
| AbsLogRho Mean | ✅ 修复 | `Ratio/AbsLogRho_Mean` | ❌ 通用 |
| TailContribution | ✅ | `Contribution/TailContribution` | ❌ 通用 |
| corr(w, \|logρ\|) | ✅ | `AdvStruct/adv_w_corr_abslogrho` | ✅ AdvStruct 专属 |
| weighted_abslogrho | ✅ | `AdvStruct/adv_w_weighted_abslogrho` | ✅ AdvStruct 专属 |

### C. AuxAdv 验证（Part 4 专属）
| 指标 | 状态 | 日志路径 |
|------|------|---------|
| Delta Corr (Full vs Uni) | ✅ | `AuxAdv/DeltaCorr_FullVsUniOnly` |
| R² | ✅ | `AuxAdv/R_Squared` |
| TopK Pair Share | ✅ | `AuxAdv/TopKPairShare` |
| Pair HighAdv | ✅ | `AuxAdv/PairAbsMean_HighAdv` |
| Pair LowAdv | ✅ | `AuxAdv/PairAbsMean_LowAdv` |
| MSE | ✅ | `AuxAdv/MSE` |
| Corr | ✅ | `AuxAdv/Corr` |
| PairAbsShare | ✅ | `AuxAdv/PairAbsShare` |
| PairAbsMean | ✅ | `AuxAdv/PairAbsMean` |
| UniAbsMean | ✅ | `AuxAdv/UniAbsMean` |

---

## 🎯 最小"严格判断"判据验证

### 1. Eval AUC 提升
**可用指标**：
- ✅ `Eval/Average_Success_Rate`
- ✅ `Eval/Average_Return`
- ✅ `System/Total_Episodes_Processed`（X 轴）
- ✅ `System/Total_Env_Steps`（X 轴，公平轴）

### 2. Gap 显著缩小且 Eval 不降
**可用指标**：
- ✅ `Gap/RolloutMinusEval_Absolute`
- ✅ `Gap/RolloutMinusEval_Relative`
- ✅ `Eval/Average_Return`

### 3. Across-seed 稳健性
**需要额外实验**：
- 多 seed 运行，手动聚合指标
- 当前实现提供了单次运行的详细指标

### 4. 机制链条成立
**可用指标组合**：
- ✅ `AuxAdv/DeltaCorr_FullVsUniOnly > 0`（pair terms 带来增益）
- ✅ `AuxAdv/PairAbsMean_HighAdv > AuxAdv/PairAbsMean_LowAdv`（关键状态 pair 更强）
- ✅ `AdvStruct/adv_w_corr_abslogrho < 0`（避开极端 off-policy）
- ✅ `PerDim/AbsLogRho_Dim*` 无极端异常（无维度"锁死"或"独裁"）

---

## 🔧 修复总结

### 修复的问题
1. ✅ Per-dim AbsLogRho 不再依赖 AdvStruct
2. ✅ AbsLogRho Mean 移到通用指标区
3. ✅ 日志路径更合理（`Ratio/AbsLogRho_Mean` 而不是 `AdvStruct/abslogrho_mean`）

### 未修改的设计（正确）
1. ✅ `corr(w, |logρ|)` 仍然在 AdvStruct 分支内（因为需要 `adv_weights`）
2. ✅ `weighted_abslogrho` 仍然在 AdvStruct 分支内（因为需要 `adv_weights`）
3. ✅ AuxAdv 指标在 `AUX_ADV_ENABLE` 时计算（按需启用）

### 代码质量
- ✅ 0 个 linter 错误
- ✅ 所有指标都有明确的计算逻辑
- ✅ 所有指标都有明确的日志路径
- ✅ 边界条件处理完善

---

## 📝 使用建议

### 1. 基础 baseline 监控（ADV_STRUCT_MODE=none）
**可用指标**：
- `Eval/Average_Success_Rate`
- `Gap/RolloutMinusEval_Absolute`
- `PerDim/AbsLogRho_Dim0~3`（检测维度异常）
- `Ratio/AbsLogRho_Mean`
- `Contribution/TailContribution`

### 2. AdvStruct 诊断（ADV_STRUCT_MODE=state_softmax/state_action_softmax）
**额外指标**：
- `AdvStruct/adv_w_corr_abslogrho`（期望 < 0）
- `AdvStruct/adv_w_weighted_abslogrho`（期望 < abslogrho_mean）
- `AdvStruct/Weight_Entropy`（期望 0.5~1.2）
- `AdvStruct/Weight_Std`（期望 > 0.5）

### 3. AuxAdv 验证（AUX_ADV_ENABLE=1）
**关键指标**：
- `AuxAdv/DeltaCorr_FullVsUniOnly`（期望 > 0）
- `AuxAdv/R_Squared`（期望提升）
- `AuxAdv/PairAbsMean_HighAdv vs _LowAdv`（期望 High > Low）
- `AuxAdv/TopKPairShare`（期望 > 0.5，说明少数 pair 支配）

---

## ✅ 最终确认

所有指标实现已检查完毕，修复了 Per-dim AbsLogRho 的依赖问题。
代码逻辑符合 Part 3 和 Part 4 的设计要求。
可以开始实验了！








