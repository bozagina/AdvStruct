# Extended Comprehensive 预设说明

## 概述

Extended Comprehensive 预设（选项6）扩展了原有的15个组合，新增了Part4单独的路由探索和Part3+Part4组合的路由探索。

## 总组合数

**21个组合** = 15个原组合 + 3个Part4路由 + 3个Part3+Part4路由

注意：Route A基础配置 (residual_advantage_scalar) 已经包含在原有的part4_basic和combined中，所以新增的路由探索只有Route B、Route C和Route ABC三种。

## 详细列表

### 一、原有15个组合（保持完整）

这些组合与Comprehensive预设中的完全相同，用于对比基线：

1. **baseline** - 基准配置
2. **part3_basic** - Part3基础配置
3. **part4_basic** - Part4基础配置（Route A: residual_advantage_scalar）
4. **combined** - Part3+Part4基础组合（Route A: residual_advantage_scalar）
5-12. Part3的各种单技术和组合配置
13-15. Part3+Part4的基础组合配置

### 二、Part4单独的路由探索（新增3个）

探索Part4在不同Route配置下的效果（不启用Part3）：

**注意**：Route A基础配置 (residual_advantage_scalar) 已包含在part4_basic（组合3）中。

#### 16. part4_routeB (Route A + Route B)
- **Route配置**: `residual|advantage|vector`
- **说明**: 使用向量门控（vector pair gate）而不是标量门控
- **用途**: 测试Route B（低秩向量交互）的效果

#### 17. part4_routeC (Route A + Route C)  
- **Route配置**: `residual|pg_grad|scalar`
- **说明**: 使用PG梯度贡献作为目标而不是Advantage
- **用途**: 测试Route C（PG梯度目标）的效果

#### 18. part4_routeABC (Route A + Route B + Route C)
- **Route配置**: `residual|pg_grad|vector`
- **说明**: 组合使用Route B和Route C
- **用途**: 测试所有Route组合的联合效果

### 三、Part3+Part4组合的路由探索（新增3个）

**注意**：Route A基础配置 (residual_advantage_scalar) 已包含在combined（组合4）中。

在Part3启用的情况下，探索不同Route配置的效果：

#### 19. combined_routeB (Part3 + Route A+B)
- **Route配置**: `residual|advantage|vector`
- **说明**: Part3基础配置 + Route B（向量门控）
- **用途**: 测试Part3与Route B的协同效果

#### 20. combined_routeC (Part3 + Route A+C)
- **Route配置**: `residual|pg_grad|scalar`
- **说明**: Part3基础配置 + Route C（PG梯度目标）
- **用途**: 测试Part3与Route C的协同效果

#### 21. combined_routeABC (Part3 + Route A+B+C)
- **Route配置**: `residual|pg_grad|vector`
- **说明**: Part3基础配置 + Route B+C组合
- **用途**: 测试Part3与所有Route的协同效果

**注意**: combined (组合4) 已经包含了Part3+Route A基础配置

## Route配置说明

### Route A: aux_mode
- **residual** (推荐): 残差拟合模式，pair项拟合residual
- **joint** (旧版): 联合拟合模式（此预设中不使用）

### Route B: aux_pair_mode  
- **scalar**: 标量门控，每个pair使用一个标量系数
- **vector**: 向量门控，每个pair使用低秩向量交互

### Route C: aux_target_mode
- **advantage**: 拟合Advantage A
- **pg_grad**: 拟合PG梯度贡献 |grad_log_pi| * |A|

## 实验设计逻辑

### Part4单独探索
- 在无Part3干扰的情况下，纯测试Route B/C/ABC的效果
- 可以与part4_basic (Route A基础) 对比，看不同Route的贡献

### Part3+Part4路由探索  
- 测试Part3（AdvStruct）与不同Route配置的协同作用
- 可以与combined (Route A基础) 对比，看Route B/C是否带来额外增益

## 完整组合矩阵

| 组合编号 | 名称 | AdvStruct | AuxAdv | Route配置 | 说明 |
|---------|------|-----------|--------|-----------|------|
| 1 | baseline | none | 否 | - | 基准 |
| 2 | part3_basic | state_softmax | 否 | - | Part3基础 |
| 3 | part4_basic | none | 是 | residual_advantage_scalar | Part4基础 (Route A) |
| 4 | combined | state_softmax | 是 | residual_advantage_scalar | Part3+Part4基础 |
| ... | ... | ... | ... | ... | ... |
| 16 | part4_routeB | none | 是 | residual_advantage_vector | Route A+B |
| 17 | part4_routeC | none | 是 | residual_pg_grad_scalar | Route A+C |
| 18 | part4_routeABC | none | 是 | residual_pg_grad_vector | Route A+B+C |
| 19 | combined_routeB | state_softmax | 是 | residual_advantage_vector | Part3 + Route B |
| 20 | combined_routeC | state_softmax | 是 | residual_pg_grad_scalar | Part3 + Route C |
| 21 | combined_routeABC | state_softmax | 是 | residual_pg_grad_vector | Part3 + Route B+C |

## 使用建议

1. **首先运行原有15个组合**，建立基线对比
2. **然后分析Part4路由探索结果**，确定哪个Route最有效
3. **最后分析Part3+Part4路由组合**，看Route B/C是否与Part3有协同作用

这样的设计可以系统性地探索：
- Route B（向量门控）是否优于标量门控
- Route C（PG梯度目标）是否优于Advantage目标  
- Part3与不同Route的协同效果

