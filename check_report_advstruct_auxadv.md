# Check Report: Ultimate AdvStruct & AuxAdv

## 0. 文档信息

- **目标文件**：`ds_metaworld_ppo_mlp_with_param_more_stats_try_new_v5.py`
- **检查范围**：
    - **Part3**：Structured Advantage（AdvStruct）
    - **Part4**：Auxiliary Advantage Decomposition（AuxAdvDecomposer）
    - **“三路线” Route A/B/C**（Residual / Low-rank / PG-target）
    - 与实验指标（gap、权重统计、Aux 预测质量）相关的实现与解释链
- **文档用途**：交给外部大模型进行监督核查
    - 监督核查应以“代码中是否存在证据”作为依据
    - 需要严格区分“代码事实”与“推断解释”

---

## 1. 背景与最初设计目标（Why）

### 1.1 多维离散动作的核心难题

目标任务将迁移到机器人/VLA环境（如 LIBERO），动作常为 7D（xyz+rpy+gripper），且生成方式多为 action chunk / flow matching。

常见工程做法把多维 token 当作独立，使用同一个 advantage 监督所有维度，导致：
- Credit assignment 粗糙
- 组合协同（维度间耦合）难以学习
- 训练 rollout 与 eval 泛化出现巨大 gap（训练投机/分布偏移利用）

### 1.2 Part3 / Part4 的设计定位

- **Part3（AdvStruct）**：改变 advantage 的形状与分配，在 PPO 主目标形式不变的情况下改善 credit assignment，并提升训练→评估一致性（gap 下降）。
- **Part4（AuxAdv）**：引入一个旁路的 advantage 分解器，学习 shared/uni/pair 结构，用于：
    - **诊断**：交互项是否存在、是否可辨识
    - **未来扩展**：为 Part3 提供结构监督或构造更合理的 per-dim credit

---

## 2. 代码客观事实（What is in code）——证据清单（可定位）

> 监督模型必须逐条确认：是否能在代码中找到对应实现证据。
> 若找不到，应标记为“不存在/不确定”，不能推断存在。

### 2.1 Part3（AdvStruct）存在性与作用方式

**事实 F3-1：AdvStruct 会产出 per-dim 权重 w**

- **证据形式**：
    - 存在 `AdvStructMode` 或类似配置开关：`none` / `state_softmax` / `state_token_softmax` ...
    - 存在计算权重的函数/模块（例如 `compute_adv_weights(...)` 或类似）
    - 输出 `adv_weights` 形状为 `[B, D]`（或可广播到 `[B,D]`）

**事实 F3-2：权重用于改变 advantage 的 per-dim 形状**

- **证据形式**：
    - 在计算 policy loss 前，将标量 advantage `A` 转为 per-dim advantage：
      ```python
      A_per_dim = adv_weights * A  # 或等价逻辑
      ```
    - Policy surrogate 仍按 ratio/clip/soft-clip 计算，但输入 advantage 已变为 per-dim

**事实 F3-3：AdvStruct 相关日志指标存在**

- **必须能在 log/metrics 字典中找到**：
    - `AdvStruct/Loss`（注意：当 `AdvWeightReg=0` 时可能恒为 0）
    - `AdvStruct/Weight_Entropy`
    - `AdvStruct/Weight_Std`
    - `AdvStruct/Weight_Max`
    - `AdvStruct/adv_w_corr_abslogrho`
    - `AdvStruct/adv_w_weighted_abslogrho`

### 2.2 Part4（AuxAdvDecomposer）存在性与输出结构

**事实 F4-1：AuxAdvDecomposer 类存在**

- **证据形式**：类定义 `class AuxAdvDecomposer(...)`

**事实 F4-2：AuxAdvDecomposer 输出包含 shared/uni/pair**

- **证据形式**：
    - `forward` 输出 `dict`，包含 key：
        - `"shared"`：形状 `[B]`
        - `"uni"`：形状 `[B, D]`
        - `"pair"`：形状 `[B, num_pairs]`，其中 `num_pairs = D*(D-1)/2`

**事实 F4-3：AuxAdv 的训练 loss 在训练循环中被计算**

- **证据形式**：
    - 在 Trainer 的每次 update 里：
      ```python
      aux_out = aux_model(state, action_tokens)
      # 构造 pred_uni / pred_full / pred_pair
      aux_loss = ... # 并加入 total loss 或用于 aux-only 更新
      ```

### 2.3 Route A/B/C 在该文件中的真实存在性

**事实 RA：Route A（Residual Pair）存在**

- **证据形式**：有 `aux_adv_mode == "residual"` 分支（或等价）
- **必须包含以下关键公式/逻辑**：
  ```python
  pred_uni = shared + sum(uni)
  residual = target_adv - pred_uni.detach() # （stop-grad）
  loss_uni = MSE(pred_uni, target_adv)
  loss_pair = MSE(sum(pair), residual)
  ```

**事实 RB：Route B（Vector/Low-rank pair）不存在**

- **监督核查要找的证据形式（应当找不到）**：
    - `pair_gate_head` 输出维度为 `num_pairs * emb_dim`
    - Vector gate 参与计算：`(e_i * e_j * gate_vec).sum(-1)`
    - 若代码仅为 scalar gate × dot，则 Route B 未实现

**事实 RC：Route C（PG-gradient target）不存在**

- **监督核查要找的证据形式（应当找不到）**：
    - 构造 `target_vec = |A| * grad_mag`（或包含 ratio/clip/u 的 per-dim target）
    - 使用 `pred_uni`（形状 `[B,D]`）直接拟合该 `target_vec` 的分支
    - 若不存在 per-dim target 拟合逻辑，则 Route C 未实现

---

## 3. 实现与预期对照（Does it match intent）

### 3.1 Part3（AdvStruct）是否符合预期？

- ✅ **符合**：
    - 不改变 PPO 主目标形式，仅通过 `w` 重塑 advantage 分配来影响策略更新。
    - 有足够的权重行为监控指标，便于诊断是否塌陷/过激。
- ⚠️ **风险**：
    - 若早期即启用，且学习率/温度过激，可能放大 noisy advantage，造成训练波动与“掉点”。

### 3.2 Part4（AuxAdv）是否符合预期？

- ✅ **符合**：
    - Aux 网络作为旁路拟合器存在，能输出 shared/uni/pair 并训练（MSE/Corr/R²等指标用于自证学习过程）。
- ⚠️ **核心风险（与预期偏差的关键点）**：
    - Route A 使用 `pred_uni.detach()` 仅阻断了 residual 对 uni 的直接梯度，但如果 shared encoder / token embedding 等与 pair 分支共享，则 `loss_pair` 仍会更新共享表示，导致 residual 分解并不严格。

---

## 4. 关键隐患与修正建议（Risks & Fixes）

### 4.1 隐患 R-A：Residual 分解“参数层面不严格”

- **现象**：即使 residual 用了 detach，pair-loss 仍可能通过共享 trunk 改变 uni/shared。
- **后果**：Route A 的“pair 是否解释 residual”的诊断意义下降，可能导致：
    - `ΔCorr ≈ 0` 的结论不可靠
    - Pair 看似学习了，但实际上在共享表征里“自己修自己”
- **修正方案（择一即可）**
    - **Fix A1（最小改动，推荐）**：Residual 模式下，pair 分支使用 `hid.detach()` 或 detach pair 所依赖的表示。
        - **目标**：保证 `loss_pair` 只更新 pair head（不更新 trunk）
    - **Fix A2（更严格）**：为 pair 分支提供独立 trunk/embedding 或单独参数组。

### 4.2 隐患 R-gap：gap 指标在异步系统中混合了 staleness

- **现象**：`gap = rollout_return − eval_return` 同时受以下因素影响：
    - 泛化一致性差（训练投机）
    - Policy 版本滞后（rollout actor 使用旧 policy）
- **建议**：
    - 最少补充 `policy_version_lag`（mean/p90）日志
    - 更严谨：增加 `Eval(behavior policy)`，把 gap 分解为 stale gap + gen-like gap

### 4.3 隐患 R-B/R-C：路线 B/C 未实现导致“方案与代码不一致”

- **建议**：
    - 报告/论文中不得宣称已实现 B/C
    - 若要实现 Part5 的 B/C，应新增对应开关与日志指标，并与 A 做对照 ablation

---

## 5. 当前实验与指标推导链（Metrics reasoning chain）

> 本部分用于说明：我们“用什么指标证明什么”，以及“哪些指标可能误读”。

### 5.1 对 Part3（AdvStruct）的有效性判据

- **主判据（优先级最高）**：
    - `Eval/Average_Return`（或 Success_Rate）
    - `Train–Eval gap`（绝对值与波动）显著下降
    - **已观察**：baseline gap ~1200+ vs advstruct gap ~200（强证据）
- **次判据（机制解释）**：
    - `Weight_Entropy/Std/Max`：权重不应快速塌陷或长期贴上限
    - `adv_w_corr_abslogrho`：权重不应强烈追逐高漂移样本
    - `weighted_abslogrho`：权重机制是否抑制 tail 影响

### 5.2 对 Part4（AuxAdv）的有效性判据

- **学习是否发生**：MSE↓、Corr↑、R²↑（已有）
- **Pair 是否真正带来信息增益**：
    - 当前指标 `DeltaCorr_FullVsUniOnly` 常不敏感
    - **强烈建议新增 “解释方差增益”**：
        - `ExplainedVar_Uni`
        - `ExplainedVar_Full`
        - `PairGain_ExplainedVar = Full − Uni`

### 5.3 Gap 指标必须配合解释

- 若 gap 变化与 version lag 同步变化，则更多反映 staleness，而非泛化
- 需要补 lag 或 behavior-eval 才能写严谨结论

---

## 6. 下一步实现计划（Next steps）与验收标准（DoD）

### 6.1 优先：AdvStruct 稳定化 + α sweep（你已确定）

- **要实现的稳定化项**：
    - **Late-start**：训练前 20% steps 关闭 advstruct（w=1）
    - **Alpha shrink**：`w = 1 + α*(w_norm − 1)`，初始 `α=0.2`
    - **Adv_weight_lr**：`0.1 × policy_lr`（独立 param group）
    - **W_max**：2.0（建议加 `w_min=0.5` 或 `0.25`）
- **α sweep 推荐**：
    - `α ∈ {0.0, 0.1, 0.2, 0.4, 0.8}`
- **DoD（至少满足两条）**：
    - Eval 不下降（最好上升）且波动更小
    - Gap（`|gap|`）显著下降且更平滑
    - `Weight_Max` 不长期贴上限；Entropy 不快速塌陷
    - Ratio tail（p99/max）更受控（不频繁爆冲）

### 6.2 Part5-A：把 Route A 做成严格 residual（强烈建议先做）

- **动作**：采用 Fix A1 或 Fix A2
- **新增**：Explained variance 增益指标（`PairGain_ExplainedVar`）
- **DoD**：
    - Residual 拟合 Corr/MSE 明显改善
    - `PairGain_ExplainedVar > 0` 且稳定
    - 与 non-strict residual 对比差异清晰（诊断更可信）

### 6.3 Part5-B：实现 Route B（vector gate / 低秩交互）

- **新增**：配置开关 `pair_mode: scalar|vector`（或更通用 low-rank）
- **新增**：Gate norm/clip 与 `pair_coef`
- **DoD**：
    - Vector 模式相较 scalar：`PairGain_ExplainedVar` 更高（至少在 residual 上）
    - Gate 不爆、训练不发散

### 6.4 Part5-C：实现 Route C（有效更新贡献 target）

- **建议**：不建议仅用 `|A|`；建议用 PPO 实际有效权重（ratio + clip/soft-clip）构造目标
- **DoD**：
    - Per-dim target 的 Corr 更高
    - 最终带来 eval 更稳或 gap 更小（否则只是学 attention）

---

## 7. 监督检查 Checklist（脚本式）

> 监督模型应按以下 checklist 输出结论：每条 = ✅/❌/⚠️（不确定），并说明证据位置。

### 7.1 基础存在性

- [ ] ✅/❌ 是否存在 AdvStruct 模块与开关（mode）
- [ ] ✅/❌ 是否存在 AuxAdvDecomposer 类
- [ ] ✅/❌ AuxAdv 输出是否包含 shared/uni/pair（三者形状是否符合）

### 7.2 Route 核查

- [ ] ✅/❌ Route A residual 分支是否存在（含 detach residual）
- [ ] ❌ 是否存在 Route B vector gate（若不存在应明确“找不到”证据）
- [ ] ❌ 是否存在 Route C PG-target（若不存在应明确“找不到”证据）

### 7.3 梯度路径核查（最关键）

- [ ] ⚠️/✅ Residual 模式下，`loss_pair` 是否会更新共享 trunk/embedding？
    - 若共享，必须标记为风险点（与严格 residual 预期不符）
- [ ] ✅/❌ Aux loss 是否会进入主 policy loss（是否意外影响 PPO）
    - 若进入，需要说明是否按设计

### 7.4 指标与结论链核查

- [ ] ✅/❌ 是否记录 AdvStruct 权重行为指标（Entropy/Std/Max）
- [ ] ✅/❌ 是否记录 AuxAdv 学习质量指标（MSE/Corr/R²/ΔCorr）
- [ ] ⚠️ 是否缺少 explained variance 增益指标（推荐新增）

### 7.5 实验结论一致性核查

- [ ] 是否能用 gap + eval 曲线支持“AdvStruct 提升泛化一致性”的叙事
- [ ] 是否提示 gap 在异步系统中混入 staleness，需要 lag 指标辅助解释

---

## 8. 最终结论（当前阶段可写入项目日志的版本）

> 当前代码中已实现：**Part3（AdvStruct）** 与 **Part4（AuxAdvDecomposer）** 以及 **Route A（residual）** 训练模式。

1. **Route B**（vector/low-rank pair）与 **Route C**（PG-target）在该文件中并未实现，后续如需纳入 Part5 必须补齐实现与 ablation。
2. **Route A** 虽使用 detach 构造 residual，但若共享 trunk/embedding，pair-loss 可能仍更新共享表示，导致 residual 分解不严格；建议优先按 **Fix A1/A2** 修正并新增 explained variance 增益指标，以便严格判断 pair 是否提供真实增益。
3. 下一步优先做 **AdvStruct 稳定化与 α sweep**，以提升训练稳定性并巩固 gap/泛化优势；之后进入 Part5 的 A/B/C 逐项验证。
