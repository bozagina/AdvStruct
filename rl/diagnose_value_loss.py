"""
诊断 Value Loss 过高的原因
"""

import numpy as np

# Meta-World 的典型参数
GAMMA = 0.99
LAMBDA = 0.95
REWARD_PER_STEP = 1.3  # 从测试中观察到的
MAX_EPISODE_STEPS = 200
VF_COEF = 0.5

print("=" * 70)
print("Meta-World Value Loss 诊断")
print("=" * 70)

# 1. 估算单个 episode 的总回报
print("\n【1. Episode 回报估算】")
undiscounted_return = REWARD_PER_STEP * MAX_EPISODE_STEPS
print(f"未折扣总回报: {REWARD_PER_STEP} × {MAX_EPISODE_STEPS} = {undiscounted_return:.2f}")

# 使用几何级数公式估算折扣回报
# Sum of geometric series: a * (1 - r^n) / (1 - r)
discounted_return = REWARD_PER_STEP * (1 - GAMMA**MAX_EPISODE_STEPS) / (1 - GAMMA)
print(f"折扣总回报（γ={GAMMA}）: {discounted_return:.2f}")

# 2. 估算 Value Target 的典型范围
print("\n【2. Value Target 范围】")
print(f"Episode 开始时的 Value Target ≈ {discounted_return:.2f}")
print(f"Episode 中间的 Value Target ≈ {discounted_return/2:.2f}")
print(f"Episode 结束时的 Value Target ≈ 0")

# 3. 计算如果 Value Head 输出为 0 时的 Loss
print("\n【3. 初始化时的 Value Loss（假设 Value Head 输出 ≈ 0）】")
initial_value_output = 0.0
typical_value_target = discounted_return / 2  # 中间状态的典型 target

mse = (initial_value_output - typical_value_target) ** 2
value_loss = VF_COEF * mse

print(f"Value Head 输出: {initial_value_output:.2f}")
print(f"典型 Value Target: {typical_value_target:.2f}")
print(f"MSE: ({initial_value_output:.2f} - {typical_value_target:.2f})² = {mse:.2f}")
print(f"Value Loss (VF_COEF={VF_COEF}): {VF_COEF} × {mse:.2f} = {value_loss:.2f}")

# 4. 用户报告的实际 loss
print("\n【4. 用户报告的实际 Loss】")
reported_loss = 508.7992
print(f"报告的 Value Loss: {reported_loss:.4f}")

# 反推 value 和 target 的差异
# value_loss = VF_COEF * (value - target)²
# 508.7992 = 0.5 * (value - target)²
# (value - target)² = 1017.5984
# |value - target| = 31.9
diff = np.sqrt(reported_loss / VF_COEF)
print(f"推算的 |Value - Target| ≈ {diff:.2f}")

# 5. 可能的解释
print("\n【5. 可能的原因分析】")
print("❌ 原因 1: Value Head 初始化输出 ≈ 0，但 Target ≈ 60-130")
print(f"   → 差异 ≈ {typical_value_target:.2f}，Loss ≈ {value_loss:.2f}")
print(f"   → 与报告的 {reported_loss:.2f} 数量级相符！")

print("\n❌ 原因 2: Meta-World 奖励尺度过大（每步 ~1.3）")
print(f"   → 未折扣累积 = {undiscounted_return:.2f}")
print(f"   → 折扣累积 ≈ {discounted_return:.2f}")

print("\n❌ 原因 3: 没有对 Value Target 进行归一化")
print("   → 许多 PPO 实现会对 value 进行归一化")
print("   → 例如：(value_target - mean) / (std + 1e-8)")

# 6. 建议的解决方案
print("\n" + "=" * 70)
print("【建议的解决方案】")
print("=" * 70)

print("\n✅ 方案 1: 降低奖励尺度（推荐）")
print("   修改 REWARD_SCALE = 0.01")
print(f"   → Value Target 变为 {typical_value_target * 0.01:.2f}")
print(f"   → Value Loss 变为 {value_loss * 0.01**2:.2f}")

print("\n✅ 方案 2: Value Target 归一化")
print("   在训练循环中归一化 value target:")
print("   ```python")
print("   v_mean = v_targ_t.mean()")
print("   v_std = v_targ_t.std() + 1e-8")
print("   v_targ_normalized = (v_targ_t - v_mean) / v_std")
print("   value_loss = VF_COEF * torch.mean((value - v_targ_normalized) ** 2)")
print("   ```")

print("\n✅ 方案 3: 增大 Value Learning Rate")
print("   当前 VALUE_LR = 1e-4")
print("   → 改为 VALUE_LR = 1e-3 或 5e-4")
print("   → 让 value head 更快适应大的 target 值")

print("\n✅ 方案 4: Value Head 初始化改进")
print("   将 value head 的最后一层初始化为接近 0 的小值:")
print("   ```python")
print("   nn.init.normal_(self.value_head[-1].weight, mean=0.0, std=0.01)")
print("   nn.init.constant_(self.value_head[-1].bias, 0.0)")
print("   ```")

print("\n✅ 方案 5: 组合方案（最推荐）")
print("   1. REWARD_SCALE = 0.01")
print("   2. VALUE_LR = 1e-3")
print("   3. Value Target 归一化（可选）")

print("\n" + "=" * 70)
print("预期效果：Value Loss 应该降至 0.1-10 的正常范围")
print("=" * 70)

