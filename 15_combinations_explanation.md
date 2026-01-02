# 15个完整组合说明

根据 `scripts/run_metaworld_ppo_interactive.sh` 中的 Comprehensive 预设（选项5），15个组合是指以下实验配置：

## 配置格式说明

配置字符串格式为：
```
group_name|label|adv_mode|adv_temp|late_frac|alpha|lr_mult|w_min|w_max|aux_enable|aux_coef|aux_mode|aux_target_mode|aux_pair_mode
```

参数含义：
- `adv_mode`: AdvStruct模式 (none/state_softmax/state_action_softmax)
- `adv_temp`: AdvStruct温度
- `late_frac`: 延迟启动比例
- `alpha`: 权重收缩系数
- `lr_mult`: 学习率倍数
- `w_min/w_max`: 权重上下限
- `aux_enable`: 是否启用AuxAdv (0/1)
- `aux_coef`: AuxAdv损失系数
- `aux_mode`: AuxAdv模式 (residual/joint) - Route A
- `aux_target_mode`: AuxAdv目标模式 (advantage/pg_grad) - Route C
- `aux_pair_mode`: AuxAdv交互项模式 (scalar/vector) - Route B

## 15个组合列表

### 1. baseline
- **配置**: `none|1.0|0.0|1.0|1.0|-1.0|-1.0|0|0.0|residual|advantage|scalar`
- **说明**: 基准配置，不使用AdvStruct和AuxAdv

### 2. part3_basic (Part 3 Only)
- **配置**: `state_softmax|0.5|0.0|1.0|1.0|-1.0|-1.0|0|0.0|residual|advantage|scalar`
- **说明**: 仅使用Part 3 (AdvStruct)，基础配置

### 3. part4_basic (Part 4 Only)
- **配置**: `none|1.0|0.0|1.0|1.0|-1.0|-1.0|1|0.1|residual|advantage|scalar`
- **说明**: 仅使用Part 4 (AuxAdv)，基础配置，Route A (residual_advantage_scalar)

### 4. combined (Part 3 + Part 4)
- **配置**: `state_softmax|0.5|0.0|1.0|1.0|-1.0|-1.0|1|0.1|residual|advantage|scalar`
- **说明**: Part 3 和 Part 4 结合，基础配置

### 5. part3_late (Late Start)
- **配置**: `state_softmax|0.5|0.2|1.0|1.0|-1.0|-1.0|0|0.0|residual|advantage|scalar`
- **说明**: Part 3 延迟启动（训练20%后启用）

### 6. part3_alpha (Alpha Shrinkage)
- **配置**: `state_softmax|0.5|0.0|0.2|1.0|-1.0|-1.0|0|0.0|residual|advantage|scalar`
- **说明**: Part 3 使用权重收缩系数 α=0.2

### 7. part3_lr (Separate Learning Rate)
- **配置**: `state_softmax|0.5|0.0|1.0|0.1|-1.0|-1.0|0|0.0|residual|advantage|scalar`
- **说明**: Part 3 使用独立学习率（lr_mult=0.1）

### 8. part3_wmax (Hard Clamp)
- **配置**: `state_softmax|0.5|0.0|1.0|1.0|-1.0|2.0|0|0.0|residual|advantage|scalar`
- **说明**: Part 3 使用权重上限约束 w_max=2.0

### 9. part3_alpha_wmax (Alpha + Hard Clamp)
- **配置**: `state_softmax|0.5|0.0|0.2|1.0|-1.0|2.0|0|0.0|residual|advantage|scalar`
- **说明**: Part 3 组合使用 α=0.2 和 w_max=2.0

### 10. part3_late_alpha (Late Start + Alpha)
- **配置**: `state_softmax|0.5|0.2|0.2|1.0|-1.0|-1.0|0|0.0|residual|advantage|scalar`
- **说明**: Part 3 组合使用延迟启动和权重收缩

### 11. part3_alpha_lr (Alpha + Separate LR)
- **配置**: `state_softmax|0.5|0.0|0.2|0.1|-1.0|-1.0|0|0.0|residual|advantage|scalar`
- **说明**: Part 3 组合使用权重收缩和独立学习率

### 12. part3_conservative (Conservative)
- **配置**: `state_softmax|0.5|0.2|0.2|0.1|0.5|2.0|0|0.0|residual|advantage|scalar`
- **说明**: Part 3 保守配置，组合使用所有正则化技术（late_start + alpha + lr_mult + w_min/w_max）

### 13. combined_late (Part 3+4 + Late Start)
- **配置**: `state_softmax|0.5|0.2|1.0|1.0|-1.0|-1.0|1|0.1|residual|advantage|scalar`
- **说明**: Part 3+4 结合，Part 3 延迟启动

### 14. combined_alpha (Part 3+4 + Alpha)
- **配置**: `state_softmax|0.5|0.0|0.2|1.0|-1.0|2.0|1|0.1|residual|advantage|scalar`
- **说明**: Part 3+4 结合，Part 3 使用权重收缩和上限约束

### 15. combined_conservative (Part 3+4 + Conservative)
- **配置**: `state_softmax|0.5|0.2|0.2|0.1|0.5|2.0|1|0.1|residual|advantage|scalar`
- **说明**: Part 3+4 结合，Part 3 使用所有正则化技术

## 实验设计逻辑

这15个组合涵盖了：

1. **基线对比**: baseline vs part3 vs part4 vs combined
2. **Part 3 消融**: 测试各个单独技术（late_start, alpha, lr_mult, w_max）的效果
3. **Part 3 组合**: 测试多个技术的组合效果
4. **Part 3+4 组合**: 测试Part 3和Part 4结合时的效果

**注意**: 在这15个组合中，所有AuxAdv配置都使用相同的route：
- `aux_mode`: residual (Route A)
- `aux_target_mode`: advantage (Route C的默认值)
- `aux_pair_mode`: scalar (Route B的默认值)

如果要测试不同的route组合（如Route A/B/C的不同选择），需要额外添加更多配置。

