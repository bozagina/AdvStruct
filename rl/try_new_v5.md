# 实现记录 Part 1：Structured Advantage（state-conditioned per-dim 权重）

## 目标
在不改变 joint PPO 的 ratio 计算与整体标量目标尺度的前提下，引入 per-dim credit assignment：
- 原实现：A(s) broadcast 到所有动作维度
- 新实现：A_i^{eff}(s) = A(s) * w_i(s)，其中 mean(w)=1（sum w = D）

## 关键设计
- w_i(s) 由小 MLP 输出 logits -> softmax(logits/temp) * D
- 这样 w_i >= 0 且 mean(w)=1，避免整体 advantage 尺度漂移
- 可选正则：L_reg = λ * E[(w-1)^2]（默认 λ=0）

## 工程实现
1. 新增模块：
   - AdvantageWeighting(state_dim -> action_dim)
   - ActorCriticWithAdvStruct wrapper：保持 forward 返回 (action_logits, value) 不变；新增 compute_adv_weights()

2. TrainerActor：
   - 用 wrapper 包裹 base_model，确保 DeepSpeed 管理新增参数
   - 在计算 ratio 后构造 adv_for_policy：
     - 若 ADV_STRUCT_MODE=none：adv_for_policy = A.unsqueeze(-1)
     - 若 state_softmax：adv_for_policy = A.unsqueeze(-1) * w(obs)
   - loss += adv_struct_loss（正则项）

3. 日志诊断：
   - adv_struct_loss
   - adv_w_entropy / adv_w_std / adv_w_max

## 使用方式
- 默认关闭：--adv-struct-mode none
- 开启：--adv-struct-mode state_softmax --adv-weight-temp 1.0 --adv-weight-reg 0.0


# 实现记录 Part 2：Structured Advantage (state_action_softmax)

## 目标
把 Part1 的 per-dim credit assignment 从 state-only 升级为 token-conditioned：
- Part1: A_i = A * w_i(s)
- Part2: A_i = A * w_i(s, a^i)

其中 w_i 依赖每个维度执行的离散 token，逼近 ΔA^{(i)}(s, a^i) 的思想。

## 数学形式
1) 预测每个维度、每个 token 的打分：
   score_{i,k}(s) = g(s)_{i,k}
2) gather 执行 token 的分数：
   score_i(s,a^i) = score_{i, a^i}(s)
3) 在维度轴 softmax 得到 mean-preserving 权重：
   w_i = D * softmax(score_i / T), 使 mean(w)=1
4) Actor 使用 per-dim advantage：
   A_i^{eff} = A * w_i

## 工程实现
- 新增模块 AdvantageActionWeighting：
  - net(obs)->[B, D*K] reshape->[B,D,K]
  - gather by act_token -> score [B,D]
  - softmax(score/T)*D -> weights [B,D]

- wrapper ActorCriticWithAdvStruct 扩展 mode:
  - state_softmax: AdvantageWeighting
  - state_action_softmax: AdvantageActionWeighting

- 关键兼容修复：
  - wrapper 增加 __getattr__ 转发 base_model 的 prepare_inputs_batch / post_process 等接口
  - InferenceActor 也包一层 wrapper，保证结构一致

## 新增/复用诊断
沿用 Part1 的：
- adv_w_entropy / adv_w_std / adv_w_max
用于确认权重是否从“均匀”变为“与 token/state 相关”的分配。


# 实现记录 Part 3 & 4：AdvStruct 稳定化与辅助分解 (Stabilization & Aux Decomp)

## 3. AdvStruct 稳定化 (Stabilization)

为了防止 AdvStruct 在训练早期对 Policy 产生过强的干扰，引入了以下温和偏置机制：

### 3.1 关键参数
- **Late-start**: `adv_struct_late_start_frac` (默认 0.2)
  - 训练前 20% 步数，强制 `alpha=0` (即 w=1)，不进行干预，让 Policy 先学会基本技能。
- **Alpha Shrinkage**: `adv_struct_alpha` (默认 0.2)
  - 权重收缩公式：$w_{final} = 1 + \alpha (w_{raw} - 1)$
  - 即使网络输出了极端的权重，通过 $\alpha=0.2$ 将其拉回 1.0 附近，变成温和的“建议”而非强制分配。
- **Hard Constraints**: `w_min` / `w_max` (默认 0.5 / 2.0)
  - 强制截断权重范围，防止某个维度权重归零（梯度消失）或过大（梯度爆炸）。
- **Separate LR**: `adv_struct_lr_mult` (默认 0.1)
  - 权重网络的学习率是 Policy 的 0.1 倍，使其演化更平缓。

## 4. 辅助优势分解 (Auxiliary Advantage Decomposition)

为了探究 Advantage 的真实结构，引入了一个独立的辅助任务（Aux Task），不干扰 Policy 更新，仅用于诊断。

### 4.1 模型结构
$$
\hat{A}_{aux}(s, a) = V_{shared}(s) + \sum_i A_i(s, a_i) + \sum_{i<j} A_{ij}(s, a_i, a_j)
$$
- **Uni-term**: $A_i(s, a_i)$
- **Pair-term**: $A_{ij}(s, a_i, a_j) = \text{PairNet}(s) \cdot (e_i(a_i) \odot e_j(a_j))$ (Interaction)

### 4.2 诊断指标
- **Delta Corr**: `Corr(Full) - Corr(Uni-only)`
  - 如果 > 0，说明 Pairwise 交互项确实捕捉到了 Uni-term 无法解释的 Advantage 结构。
- **Pair Share**: Pair-term 的绝对值在总预测中的占比。
- **TopK Pair Share**: 最强的几个 Pair 占总 Pair 能量的比例（稀疏性）。

---

# 计划 Part 5：Residual Pair & 结构化探索 (Next Steps)

## 5.1 近期最优先：AdvStruct 稳定化 + α Sweep
- **目标**：把 AdvStruct 变成温和偏置，寻找最佳平衡点。
- **执行方案**：
  - 固定 `late-start=20%`, `lr=0.1x`, `w_max=2.0`, `w_min=0.5`。
  - Sweep `alpha` ∈ {0, 0.1, 0.2, 0.4, 0.8}。
  - 选出“eval 更好且 gap 更小且更稳”的 α。

## 5.2 路线 A：Residual Pair (推荐)
- **核心思想**：先用 Uni-only 解释 Advantage，剩下的 Residual 再交给 Pair 去解释。
- **公式**：
  $$ r = A - \hat{A}_{uni} $$
  $$ \hat{r} = \sum_{i<j} \hat{A}_{ij}(s, a_i, a_j) $$
- **优势**：
  - 避免 Pair-term 抢占 Uni-term 的功劳。
  - 诊断指标 `Corr(r, \hat{r})` 更直接地反映交互是否存在。

## 5.3 路线 B：Low-rank Pair Modeling
- **核心思想**：避免 $256 \times 256$ 的大表，使用低秩/Embedding 建模 Pair。
- **公式**：
  $$ A_{ij} = (e_i(a_i) \odot e_j(a_j))^T g_{ij}(s) $$
  或
  $$ A_{ij} = e_i^T W_{ij}(s) e_j $$
- **优势**：
  - 参数量 $O(D^2 \cdot d)$，可扩展到 7 维甚至 Action Chunk。
  - 支持 Unseen Token 泛化。

## 5.4 路线 C：Gradient/Contrastive Structure Learning
- **核心思想**：不要直接拟合 Noisy 的 Advantage，而是学习“哪些维度需要协同”。
- **方法**：
  - **C1 (PG Decomposition)**: 预测目标设为 $| \nabla_{\theta_i} \log \pi | \cdot |A|$（梯度贡献）。
  - **C2 (Contrastive)**: 对比 Success/Failure 轨迹，学习图结构 $c_{ij}(s)$，再用图结构门控 Advantage。
