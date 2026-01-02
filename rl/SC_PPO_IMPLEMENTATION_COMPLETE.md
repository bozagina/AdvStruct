# SC-PPO 完整实现总结

## ✅ 已完成的实现

根据 `new_v4.md` 规范，SC-PPO 的所有核心模块已完整实现。

---

## 📦 核心模块

### 1. OutcomeModel（第 63-122 行）

**功能**：从历史数据预测成功概率

```python
class OutcomeModel(nn.Module):
    """
    输入：state [B, state_dim] + action tokens [B, action_dim]
    输出：logit_success [B] （成功的 logit）
    """
```

**架构**：
- State Encoder: MLP(39 → 256 → 256)
- Action Embeddings: Embedding(256 bins → 64 dim) × 4 dimensions
- Fusion Network: MLP → 1 (logit)

**训练方法**：`_train_outcome_model_step()` (第 2604-2659 行)
- 使用 Focal Loss 处理类别不平衡
- 记录：accuracy, pos_rate, pred_pos_rate
- 每 `SC_OUTCOME_UPDATE_FREQ` 步更新一次

---

### 2. StructuredAdvantageNetwork（第 124-250 行）

**功能**：分解优势函数为 unary + pairwise 项

```python
A(s,a) = Σ_i u_i(s,a_i) + Σ_{i<j} p_{ij}(s,a_i,a_j)
```

**对于 D=4 维度**：
- 4 个 unary terms: `u_0, u_1, u_2, u_3`
- 6 个 pairwise terms: `p_{01}, p_{02}, p_{03}, p_{12}, p_{13}, p_{23}`

**关键方法**：
- `forward_components(obs, actions)` → 返回 `(u, p, A_phi)`
- `compute_C_from_components(u, p)` → 计算每维度贡献 `C_i`

**训练方法**：`_train_structured_adv_step()` (第 2661-2736 行)
- MSE loss: 拟合目标 advantage
- Pairwise regularization: L2 惩罚（防止过拟合）
- Gauge loss: 强制 unary 均值为 0（可选）
- 每 `SC_ADV_UPDATE_FREQ` 步更新一次

---

### 3. Top-K Counterfactual Baseline（第 252-321 行）

**功能**：计算 per-dimension 的反事实基线

```python
def compute_topk_counterfactual_baseline(
    adv_net, obs, actions, logits_old, topk_K=8
) -> (A_dim, C_actual, b)
```

**原理**（按 new_v4.md）：
1. 计算实际动作的贡献：`C_i(s, a)`
2. 对每个维度 i，用 Top-K from π_old 近似期望：
   ```
   b_i = E_{ã_i ~ π_old}[C_i(s, (ã_i, a_{-i}))]
   ```
3. Per-dimension advantage:
   ```
   A_dim[i] = C_i(s, a) - b_i
   ```

**实现细节**：
- 对每个维度构造 `[B, topk_K, action_dim]` 的候选动作
- Batch 计算所有候选的 `C_i`
- 按 Top-K 概率加权平均

---

## 🔄 训练流程

### Phase 1: Value Warmup (Step 0-499)

**目标**：预训练 Value 网络

**状态**：
- SC 模块已初始化但未激活
- `SC/Is_Policy_Training = 0`

---

### Phase 2: Outcome + StructAdv 训练 (Step 500-1199)

**代码位置**：第 3243-3275 行

```python
if SC_ENABLE and self.global_step >= POLICY_TRAIN_START_STEP:
    # 每 SC_OUTCOME_UPDATE_FREQ 步训练 Outcome Model
    if self.outcome_model is not None and self.global_step % SC_OUTCOME_UPDATE_FREQ == 0:
        outcome_metrics = self._train_outcome_model_step(...)
    
    # 每 SC_ADV_UPDATE_FREQ 步训练 Structured Advantage
    if self.structured_adv is not None and self.global_step % SC_ADV_UPDATE_FREQ == 0:
        # 从 Outcome Model 获取 target advantages
        with torch.no_grad():
            Q_hat = self.outcome_model(obs_t, act_token_t)
            A_tgt = Q_hat - Q_hat.mean()  # Center
        
        adv_metrics = self._train_structured_adv_step(obs_t, act_token_t, A_tgt)
```

**流程**：
1. 训练 Outcome Model 预测成功概率
2. 用 `logit(p_hat)` 作为 Q 值
3. Center 后作为 Structured Advantage 的训练目标

---

### Phase 3: Credit 更新激活 (Step 1200+)

**代码位置**：第 3324-3356 行（策略更新循环中）

```python
# 计算 per-dimension advantages
if (SC_ENABLE and SC_CREDIT_UPDATE and 
    self.global_step >= SC_CREDIT_START_STEP and 
    self.structured_adv is not None):
    
    # 1. 计算 Top-K counterfactual baseline
    A_dim, C_actual, b = compute_topk_counterfactual_baseline(
        adv_net=self.structured_adv,
        obs=mini_obs,
        actions=mini_act_token,
        logits_old=mini_logits_old,
        topk_K=SC_TOPK_K
    )
    # A_dim: [B, ACTION_DIM]
    
    # 2. 获取 scalar A_phi（用于 gate weight）
    _, _, A_phi_scalar = self.structured_adv.forward_components(
        mini_obs, mini_act_token
    )
```

---

## 🎯 策略更新：Variant B（Per-Dimension Credit）

**代码位置**：第 3384-3405 行

```python
# 使用 SC-PPO 的 per-dimension advantages

# 1. 计算 gate weight w（基于 joint ratio 和 scalar A_phi）
A_gate = A_phi_scalar.detach()  # [B] - stopgrad
ratio_clip = ratio.clamp(1 - CLIP_EPS, 1 + CLIP_EPS)

w = torch.where(
    A_gate >= 0,
    torch.min(ratio, ratio_clip),
    torch.max(ratio, ratio_clip)
)  # [B]

# 2. 使用 per-dimension advantages 计算策略损失
# L_pi = -E[w * Σ_i (A_dim[i] * logp[i])]
adv_term = (A_dim.detach() * logp).sum(dim=-1)  # [B]
policy_loss = -(w.detach() * adv_term).mean()
```

**关键设计**（对齐 new_v4.md）：
- ✅ 保持 **joint ratio** `r = π(a|s) / π_old(a|s)`
- ✅ 使用 scalar `A_phi` 决定 min/max 分支（PPO-clip gate）
- ✅ 每个维度使用自己的 advantage `A_dim[i]`
- ✅ `w` 和 `A_dim` 都 detach（不回传到 adv_net）

---

## 📊 高级指标计算

### Sanity Check 指标（第 3325-3370 行）

**调用**：
```python
sanity_metrics = compute_sc_sanity_metrics(
    A_phi_pred=A_phi_pred,      # 预测的 advantage
    A_target=diag_adv,          # 目标 advantage (GAE)
    u=u,                        # Unary terms
    p=p,                        # Pairwise terms
    C_actual=C_actual,          # 实际贡献
    baseline=baseline_diag,     # Top-K baseline
    prob_old=prob_old,          # 旧策略概率
    topk_K=SC_TOPK_K
)
```

**输出指标**：
- `sc_sanity/adv_r2` - R² 拟合优度
- `sc_sanity/adv_corr_pearson` - Pearson 相关
- `sc_sanity/cf_mass_topk` - Top-K 概率覆盖
- `sc_sanity/pair_dominance_ratio` - Pair 主导比例

---

### Effectiveness 指标（第 3372-3410 行）

**调用**：
```python
effectiveness_metrics = compute_sc_effectiveness_metrics(
    logp=logp_last,             # 新策略 log-prob [B, D]
    logp_old=logp_old_last,     # 旧策略 log-prob [B, D]
    ratio=ratio_per_dim,        # Per-dim ratio [B, D]
    A_dim=A_dim_last,           # Per-dim advantages [B, D]
    success_mask=None
)
```

**输出指标**：
- `sc_effect/effective_update_d{0-3}` - 各维度有效更新量
- `sc_effect/clipfrac_d{0-3}` - 各维度 clip 比例
- `sc_effect/delta_logp_abs_mean_d{0-3}` - 策略变化幅度

---

### Superiority 指标（主循环中，第 3825-3835 行）

每 100 步计算：
- Sample efficiency
- Training stability
- Performance trends

---

## 🔧 超参数配置

### 必需的环境变量

```bash
# 启用 SC-PPO
export SC_ENABLE=1

# Outcome Model
export SC_OUTCOME_ENABLE=1         # 是否启用 Outcome Model
export SC_OUTCOME_LR=3e-4          # 学习率
export SC_OUTCOME_WARMUP=500       # 预训练步数
export SC_OUTCOME_UPDATE_FREQ=5    # 更新频率
export SC_OUTCOME_FOCAL_ALPHA=0.25 # Focal loss alpha
export SC_OUTCOME_FOCAL_GAMMA=2.0  # Focal loss gamma

# Structured Advantage
export SC_ADV_LR=3e-4              # 学习率
export SC_ADV_UPDATE_FREQ=5        # 更新频率
export SC_LAM_PAIR=1e-3            # Pairwise 正则系数
export SC_LAM_GAUGE=1e-3           # Gauge 约束系数
export SC_USE_GAUGE_LOSS=1         # 是否使用 gauge loss

# Credit Assignment
export SC_TOPK_K=8                 # Top-K 候选数量
export SC_CREDIT_UPDATE=1          # 是否启用 credit 更新
export SC_CREDIT_START_STEP=1200   # 从第几步开始 credit

# 网络架构
export SC_STATE_HIDDEN=256         # State encoder hidden size
export SC_ACTION_EMB_DIM=64        # Action embedding dim
export SC_UNARY_HIDDEN=128         # Unary head hidden size
export SC_PAIR_HIDDEN=128          # Pair head hidden size
```

---

## 🚀 快速开始

### 运行 SC-PPO 完整模式

```bash
# 1. Baseline PPO（对比用）
CUDA_VISIBLE_DEVICES=0,1 SC_ENABLE=0 \
python rl/ds_metaworld_ppo_mlp_add_vtrace_try_new_v4_with_param.py \
    --task_name reach-v3 \
    --seed 42

# 2. SC-PPO (诊断模式 - 不启用 credit 更新)
CUDA_VISIBLE_DEVICES=0,1 \
SC_ENABLE=1 \
SC_CREDIT_UPDATE=0 \
python rl/ds_metaworld_ppo_mlp_add_vtrace_try_new_v4_with_param.py \
    --task_name reach-v3 \
    --seed 42

# 3. SC-PPO (完整模式 - 启用 credit 更新)
CUDA_VISIBLE_DEVICES=0,1 \
SC_ENABLE=1 \
SC_CREDIT_UPDATE=1 \
SC_CREDIT_START_STEP=1200 \
SC_TOPK_K=8 \
python rl/ds_metaworld_ppo_mlp_add_vtrace_try_new_v4_with_param.py \
    --task_name reach-v3 \
    --seed 42
```

---

## 📈 期望的训练曲线

### Step 500-1200（Outcome + StructAdv 训练）

```
SC/Outcome_Acc:       0.5 → 0.7 → 0.85
sc_sanity/adv_r2:     0.1 → 0.3 → 0.55
SC/Energy_Pair_Ratio: 稳定在 0.2-0.5
```

### Step 1200+（Credit 激活）

```
SC/Credit_Differentiation:  > 0.1
sc_effect/effective_update: 各维度有明显差异
Eval/Success_Rate:          快速提升（超过 Baseline）
```

---

## ⚠️ 常见问题

### Q1: Outcome_Acc 卡在 0.5

**原因**：数据不平衡（成功样本太少）

**解决**：
- 检查 `SC/Data_Success_Rate`
- 调大 `SC_OUTCOME_FOCAL_ALPHA`
- 延长 `SC_OUTCOME_WARMUP`

---

### Q2: adv_r2 < 0.3

**原因**：Outcome Model 质量差，或 pairwise 被过度正则

**解决**：
- 减小 `SC_LAM_PAIR`（从 1e-3 降到 1e-4）
- 延后 `SC_CREDIT_START_STEP`

---

### Q3: Credit_Differentiation < 0.05

**原因**：Credit 未有效分配

**解决**：
- 检查 `SC/Energy_Pair_Ratio` 是否在 0.2-0.5
- 检查 `sc_sanity/adv_r2` 是否 > 0.5
- 可能需要更长训练时间

---

### Q4: Policy_Loss 突然跳变

**原因**：Outcome 误导训练

**解决**：
- 延后 `SC_CREDIT_START_STEP`（1200 → 1500）
- 降低 SC 模块学习率
- 增大 `SC_OUTCOME_WARMUP`

---

## 🔬 验证清单

### 基础功能
- [x] SC 模块正确初始化（第 2542-2583 行）
- [x] Outcome Model 训练（第 2604-2659 行）
- [x] Structured Advantage 训练（第 2661-2736 行）
- [x] Top-K baseline 计算（第 252-321 行）
- [x] Per-dimension credit 更新（第 3324-3405 行）

### 指标收集
- [x] 基础诊断指标（Outcome, Energy, Credit）
- [x] 高级可行性指标（Sanity Check）
- [x] 高级有效性指标（Effectiveness）
- [x] 高级优越性指标（Superiority）

### 训练流程
- [x] Phase 1: Value Warmup
- [x] Phase 2: Outcome + StructAdv
- [x] Phase 3: Credit 激活
- [x] 指标正确记录到 TensorBoard + SwanLab

---

## 📚 相关文档

- **规范文档**：`new_v4.md` - SC-PPO 算法详细规范
- **指标文档**：`SC_PPO_METRICS_COMPLETE.md` - 90+ 指标详细说明
- **快速参考**：`SC_PPO_METRICS_QUICK_REF.md` - 10 个必看指标
- **实现总结**：`SC_PPO_METRICS_IMPLEMENTATION_SUMMARY.md` - 指标实现细节

---

## ✅ 实现状态

| 模块 | 状态 | 代码行数 |
|------|------|---------|
| OutcomeModel | ✅ 完成 | 63-122 |
| StructuredAdvantageNetwork | ✅ 完成 | 124-250 |
| Top-K Counterfactual Baseline | ✅ 完成 | 252-321 |
| Outcome 训练函数 | ✅ 完成 | 2604-2659 |
| StructAdv 训练函数 | ✅ 完成 | 2661-2736 |
| SC 模块初始化 | ✅ 完成 | 2542-2583 |
| SC 训练逻辑 | ✅ 完成 | 3243-3275 |
| Credit 更新（策略循环中）| ✅ 完成 | 3324-3405 |
| Sanity Check 指标 | ✅ 完成 | 3325-3370 |
| Effectiveness 指标 | ✅ 完成 | 3372-3410 |
| Superiority 指标 | ✅ 完成 | 3825-3835 |
| **总计** | **100% 完成** | **~600 行新增代码** |

---

**最后更新**：2024-12-26  
**版本**：v1.0-complete  
**状态**：🎉 **SC-PPO 核心逻辑完整实现，可直接运行实验！**







