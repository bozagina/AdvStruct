# Value Loss 修复方案

## 问题描述

训练过程中出现异常高的 value loss（508.7992），远超正常范围（0.1-10）。

## 根本原因分析

### 1. Meta-World 奖励尺度过大
- 每步奖励 ≈ 1.3
- Episode 长度 = 200 步
- 未折扣累积回报 ≈ 260
- 折扣累积回报（γ=0.99）≈ 112.58

### 2. Value Target 过大
- Episode 开始时的 Value Target ≈ 112
- Episode 中间的 Value Target ≈ 56
- Value Head 初始输出 ≈ 0
- **差异过大导致 Loss 爆炸**

### 3. 数值计算
```
Value Loss = VF_COEF × (value - target)²
           = 0.5 × (0 - 56)²
           = 0.5 × 3168
           = 1584

实际观察到 508，说明已经有一定训练但仍然很高
```

## 实施的解决方案

### ✅ 修改 1: 降低奖励尺度

**文件**: `rl/ds_metaworld_ppo.py`

```python
# 修改前
REWARD_SCALE = 1.0

# 修改后
REWARD_SCALE = 0.01  # 降低 100 倍
```

**效果**:
- Value Target 从 56 降至 0.56
- Value Loss 从 1584 降至 0.16（理论值）

### ✅ 修改 2: 提高 Value Learning Rate

**文件**: `rl/ds_metaworld_ppo.py`

```python
# 修改前
VALUE_LR = 1e-4
POLICY_LR = 3e-6

# 修改后
VALUE_LR = 1e-3  # 提高 10 倍
POLICY_LR = 3e-5  # 提高 10 倍（MLP 模型更稳定）
```

**效果**:
- Value head 更快收敛到合理范围
- MLP 模型（相比 OpenVLA）可以承受更大的学习率

### ✅ 修改 3: Value Target 归一化

**文件**: `rl/ds_metaworld_ppo.py`

```python
# 在训练 epoch 开始时
v_mean = v_targ_t.mean()
v_std = v_targ_t.std() + 1e-8
v_targ_normalized = (v_targ_t - v_mean) / v_std

# 在训练循环中使用归一化的 target
mini_v_targ_norm = v_targ_normalized[start:end]
value_loss = VF_COEF * torch.mean((value - mini_v_targ_norm) ** 2)
```

**效果**:
- 将不同尺度的 value target 标准化
- 稳定训练过程
- 防止梯度爆炸

### ✅ 修改 4: Value Head 初始化优化

**文件**: `rl/policies/mlp_actor_critic.py`

```python
# 在 __init__ 中添加
nn.init.normal_(self.value_head[-1].weight, mean=0.0, std=0.01)
nn.init.constant_(self.value_head[-1].bias, 0.0)
```

**效果**:
- Value head 初始输出接近 0（小范围）
- 避免初始阶段的大梯度
- 加快收敛

## 预期效果

### 修改前
```
Value Loss: 508.7992  ❌ 异常高
Value Target: 50-120  
Value Output: -10 ~ 10（未收敛）
```

### 修改后
```
Value Loss: 0.5-5.0  ✅ 正常范围
Value Target: 0.5-1.2（归一化后 ~0）
Value Output: 快速收敛到 target 附近
```

## 理论计算

### 修改前的 Loss
```
REWARD_SCALE = 1.0
Value Target ≈ 56
Value Output ≈ 0
Loss = 0.5 × (0 - 56)² = 1584
```

### 修改后的 Loss
```
REWARD_SCALE = 0.01
Value Target ≈ 0.56（原值）
归一化后 ≈ 0（均值）
Value Output ≈ 0
Loss = 0.5 × (0 - 0)² ≈ 0.1-1.0（初始阶段）
```

## 监控指标

训练时应关注以下指标的变化：

### 1. Value Loss
- **目标**: 从 500+ 降至 0.5-5.0
- **时间线**: 前 100-500 个更新步应该快速下降

### 2. Average Return
- **注意**: 由于 REWARD_SCALE = 0.01，显示的回报会变小
- **实际回报** = 显示值 × 100
- **例如**: 显示 0.5，实际是 50

### 3. Success Rate
- 不受奖励缩放影响
- 仍然是 0-1 之间的值

### 4. Learning Rates
- Value LR: 1e-3 → 会随训练 cosine decay
- Policy LR: 3e-5 → 会随训练 cosine decay

## 附加建议

### 1. 如果 Value Loss 仍然偏高（>10）

```python
# 进一步降低奖励尺度
REWARD_SCALE = 0.005  # 或 0.001
```

### 2. 如果训练不稳定

```python
# 降低学习率
VALUE_LR = 5e-4
POLICY_LR = 1e-5

# 或增加梯度裁剪
"gradient_clipping": 0.5,  # 在 ds_config 中
```

### 3. 如果 Policy Loss 爆炸

```python
# 减小 KL 系数
KL_COEF = 0.01  # 从 0.1 降至 0.01
```

## 验证清单

训练启动后前 1000 步检查：

- [ ] Value Loss < 10
- [ ] Value Loss 呈下降趋势
- [ ] Policy Loss 稳定（无 NaN）
- [ ] Success Rate 开始缓慢上升
- [ ] 无 CUDA OOM 错误
- [ ] Workers 正常运行（无频繁崩溃）

## 回滚方案

如果新配置出现问题，可以回滚到保守配置：

```python
REWARD_SCALE = 0.1  # 中间值
VALUE_LR = 5e-4     # 中间值
POLICY_LR = 1e-5    # 保守值
# 移除 value target 归一化（如果导致问题）
```

## 总结

通过组合以下 4 个修改，预期将 value loss 从 508 降至 **0.5-5.0** 的正常范围：

1. ✅ 奖励缩放 0.01
2. ✅ 提高学习率 10 倍
3. ✅ Value target 归一化
4. ✅ Value head 初始化优化

这些修改已应用到代码中，可以直接运行训练：

```bash
cd /cpfs01/liuwei_workspace/openvla_oft_rl
python rl/ds_metaworld_ppo.py
```

