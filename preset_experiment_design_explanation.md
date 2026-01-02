# 快速预设实验设计说明

本文档详细解释快速预设中选项5、6、7、8的实验设计和能得出的结论。

---

## 选项5：Comprehensive (15个完整组合)

### 实验目的
系统性测试Part3 (AdvStruct) 和Part4 (AuxAdv) 的各种技术组合，建立完整的基线对比。

### 组合列表（15个）

#### 基线对比（4个）
1. **baseline** - 无AdvStruct，无AuxAdv（纯PPO基准）
2. **part3_basic** - 仅Part3基础配置
3. **part4_basic** - 仅Part4基础配置（Route A: residual_advantage_scalar）
4. **combined** - Part3 + Part4基础组合

#### Part3单技术消融（4个）
5. **part3_late** - 延迟启动（训练20%后启用）
6. **part3_alpha** - 权重收缩系数 α=0.2
7. **part3_lr** - 独立学习率（lr_mult=0.1）
8. **part3_wmax** - 权重上限约束（w_max=2.0）

#### Part3多技术组合（4个）
9. **part3_alpha_wmax** - Alpha + Hard Clamp组合
10. **part3_late_alpha** - Late Start + Alpha组合
11. **part3_alpha_lr** - Alpha + Separate LR组合
12. **part3_conservative** - 全部正则化技术组合（最保守配置）

#### Part3+Part4组合（3个）
13. **combined_late** - Part3延迟启动 + Part4
14. **combined_alpha** - Part3 Alpha+Clamp + Part4
15. **combined_conservative** - Part3保守配置 + Part4

### 能得出的结论

#### 1. Part3 vs Part4 独立效果
- **结论1.1**: Part3单独是否能提升性能（对比baseline vs part3_basic）
- **结论1.2**: Part4单独是否能提升性能（对比baseline vs part4_basic）
- **结论1.3**: Part3和Part4哪个更有效（对比part3_basic vs part4_basic）

#### 2. Part3+Part4协同效应
- **结论2.1**: Part3和Part4结合是否有协同增益（对比part3_basic+part4_basic vs combined）
- **结论2.2**: 是否存在负交互（combined效果是否比单独使用更差）

#### 3. Part3技术消融
- **结论3.1**: 延迟启动是否有必要（part3_basic vs part3_late）
- **结论3.2**: 权重收缩是否有帮助（part3_basic vs part3_alpha）
- **结论3.3**: 独立学习率是否有帮助（part3_basic vs part3_lr）
- **结论3.4**: 权重约束是否有帮助（part3_basic vs part3_wmax）

#### 4. Part3技术组合
- **结论4.1**: 哪些技术组合最有效（对比所有Part3组合）
- **结论4.2**: 保守配置（全部正则化）是否最稳定（part3_conservative vs 其他）

#### 5. Part3+Part4最佳配置
- **结论5.1**: 在Part3+Part4组合中，哪种Part3配置最有效（combined vs combined_late vs combined_alpha vs combined_conservative）

### 局限性
- **所有AuxAdv配置都使用相同Route** (residual_advantage_scalar)
- **无法探索Route B/C的效果**

---

## 选项6：Extended Comprehensive (21个组合)

### 实验目的
在Comprehensive基础上，扩展探索Part4的不同Route配置，以及Part3+Part4组合下的Route效果。

### 组合列表（21个）

#### 包含选项5的全部15个组合（略）

#### Part4单独的路由探索（新增3个）
16. **part4_routeB** - Route A+B (residual_advantage_vector)
17. **part4_routeC** - Route A+C (residual_pg_grad_scalar)
18. **part4_routeABC** - Route A+B+C (residual_pg_grad_vector)

#### Part3+Part4组合的路由探索（新增3个）
19. **combined_routeB** - Part3基础 + Route B
20. **combined_routeC** - Part3基础 + Route C
21. **combined_routeABC** - Part3基础 + Route B+C

### 能得出的结论

#### 1. Route B效果（向量门控 vs 标量门控）
- **结论1.1**: Route B是否优于Route A（part4_basic vs part4_routeB）
  - **假设**: 向量门控能捕捉更丰富的交互模式
  - **验证**: 如果part4_routeB表现更好，说明向量交互确实有效

#### 2. Route C效果（PG梯度目标 vs Advantage目标）
- **结论1.2**: Route C是否优于Route A（part4_basic vs part4_routeC）
  - **假设**: 拟合PG梯度贡献比拟合Advantage更直接
  - **验证**: 如果part4_routeC表现更好，说明PG梯度目标更有效

#### 3. Route组合效果
- **结论1.3**: Route B+C组合是否优于单独使用（part4_routeB/routeC vs part4_routeABC）
  - **假设**: 向量门控+PG梯度目标可能互补
  - **验证**: 如果routeABC最优，说明Route B和C有协同作用

#### 4. Part3+Route协同
- **结论4.1**: Part3与Route B是否协同（combined vs combined_routeB）
  - **假设**: AdvStruct的权重分配可能与向量交互有协同
- **结论4.2**: Part3与Route C是否协同（combined vs combined_routeC）
  - **假设**: AdvStruct可能与PG梯度目标有协同
- **结论4.3**: Part3与Route B+C的最佳组合（combined vs combined_routeABC）

#### 5. 最佳Route选择
- **结论5.1**: 在Part4单独使用时，哪个Route最优
- **结论5.2**: 在Part3+Part4组合时，哪个Route最优
- **结论5.3**: 是否存在"Part3+特定Route"的最优组合

### 优势
- **系统性探索Route空间**：涵盖Route A/B/C的所有主要组合
- **分离变量**：可以区分Route B和Route C的独立贡献
- **协同分析**：可以分析Part3与不同Route的协同效果

---

## 选项7：New Features (4个新特性测试)

### 实验目的
测试Part3（AdvStruct）中新增特性的独立效果，用于快速验证新技术的有效性。

### 组合列表（4个）

1. **late_start** - 延迟启动（late_frac=0.2）
2. **alpha_shrink** - 权重收缩（alpha=0.2）
3. **separate_lr** - 独立学习率（lr_mult=0.1）
4. **hard_clamp** - 硬约束（w_min=0.5, w_max=2.0）

### 能得出的结论

#### 1. 延迟启动效果
- **结论1.1**: 延迟启动是否能避免早期训练不稳定
- **验证方法**: 对比late_start vs part3_basic（选项5）的训练曲线
- **预期**: 延迟启动应该让训练更稳定，但可能收敛稍慢

#### 2. 权重收缩效果
- **结论2.1**: 权重收缩是否能让AdvStruct更保守
- **验证方法**: 对比alpha_shrink vs part3_basic的权重分布
- **预期**: alpha=0.2应该让权重更接近1，减少极端值

#### 3. 独立学习率效果
- **结论3.1**: 独立学习率是否能让AdvStruct学习更稳定
- **验证方法**: 对比separate_lr vs part3_basic的权重变化
- **预期**: lr_mult=0.1应该让权重网络学习更慢但更稳定

#### 4. 硬约束效果
- **结论4.1**: 硬约束是否能防止权重塌陷或爆炸
- **验证方法**: 对比hard_clamp vs part3_basic的权重范围
- **预期**: w_min/w_max应该限制权重在合理范围内

### 使用场景
- **快速验证新特性**：不需要运行完整的15个组合
- **针对性测试**：只关注某个特定技术
- **开发阶段**：在加入Comprehensive预设前先验证有效性

---

## 选项8：Part 5 Routes (A/B/C路线测试)

### 实验目的
专门测试Part4（AuxAdv）的不同Route配置，用于Route消融研究。

### 组合列表（4个）

1. **route_a** - Route A基础 (residual_advantage_scalar)
2. **route_b** - Route A+B (residual_advantage_vector)
3. **route_c** - Route A+C (residual_pg_grad_scalar)
4. **route_abc** - Route A+B+C (residual_pg_grad_vector)

### 能得出的结论

#### 1. Route A基线
- **结论1.1**: Route A（残差拟合+Advantage目标+标量门控）的基线性能
- **用途**: 作为其他Route的对比基准

#### 2. Route B独立效果（向量门控）
- **结论2.1**: 向量门控是否优于标量门控（route_a vs route_b）
- **机制差异**:
  - **标量门控**: gate(s) * dot(e_i, e_j)，每个pair一个标量
  - **向量门控**: (e_i * e_j * gate_vec).sum()，每个pair一个向量
- **预期**: 向量门控可能捕捉更复杂的交互模式

#### 3. Route C独立效果（PG梯度目标）
- **结论3.1**: PG梯度目标是否优于Advantage目标（route_a vs route_c）
- **机制差异**:
  - **Advantage目标**: 拟合 A(s,a)
  - **PG梯度目标**: 拟合 |grad_log_pi| * |A| = (1-p_selected) * |A|
- **预期**: PG梯度目标更直接反映对策略更新的贡献

#### 4. Route组合效果
- **结论4.1**: Route B+C组合是否最优（route_abc vs route_a/b/c）
- **假设**: 向量门控和PG梯度目标可能互补
  - 向量门控：更丰富的交互表示
  - PG梯度目标：更直接的学习信号
- **验证**: 如果route_abc最优，说明两者协同有效

#### 5. Route贡献分解
- **结论5.1**: Route B和Route C的独立贡献（通过对比route_a/b/c/abc）
- **结论5.2**: 是否存在Route之间的负交互

### 使用场景
- **Route消融研究**：专注于AuxAdv的Route设计
- **快速Route筛选**：在加入Extended Comprehensive前先筛选
- **理论验证**：验证Route B/C的理论假设

---

## 四个预设的关系和使用建议

### 实验流程建议

#### 阶段1：初步探索
1. **使用选项7 (New Features)** - 快速验证新特性是否有效
2. **使用选项8 (Part 5 Routes)** - 快速筛选最佳Route

#### 阶段2：系统性测试
3. **使用选项5 (Comprehensive)** - 完整的Part3+Part4技术组合测试
   - 如果时间有限，先运行这个建立基线

#### 阶段3：深度探索
4. **使用选项6 (Extended Comprehensive)** - 完整的技术+Route组合测试
   - 在确认Part3和Part4都有效后进行
   - 需要更多计算资源（21个组合）

### 实验对比矩阵

| 预设 | 组合数 | Part3测试 | Part4测试 | Route测试 | 适用阶段 |
|------|--------|-----------|-----------|-----------|----------|
| 选项5 | 15 | ✅ 完整 | ✅ 基础 | ❌ 仅Route A | 系统性基线 |
| 选项6 | 21 | ✅ 完整 | ✅ 完整 | ✅ 完整 | 深度探索 |
| 选项7 | 4 | ✅ 新特性 | ❌ | ❌ | 快速验证 |
| 选项8 | 4 | ❌ | ✅ Route | ✅ 完整 | Route筛选 |

### 结论层次

#### 第一层结论（选项5/7）
- Part3和Part4是否有效
- 哪些Part3技术最有效
- 新特性是否值得使用

#### 第二层结论（选项8）
- 哪个Route配置最有效
- Route B/C是否带来增益

#### 第三层结论（选项6）
- Part3+Part4的最佳Route配置
- Part3与Route的协同效应
- 完整的消融分析

---

## 实验结论示例

### 示例1：如果选项5显示combined > part3_basic > part4_basic > baseline

**结论**:
- Part3和Part4都有效
- Part3比Part4更有效
- Part3和Part4有协同增益（combined > part3_basic + part4_basic的预期）

**下一步**:
- 运行选项6，探索Part3+Part4的最佳Route配置

### 示例2：如果选项8显示route_c > route_b > route_a

**结论**:
- Route C（PG梯度目标）最有效
- Route B（向量门控）也有帮助但不如Route C
- Route A（基础配置）作为基准

**下一步**:
- 在选项6中使用route_c或route_abc配置

### 示例3：如果选项6显示combined_routeABC > combined > part3_basic > part4_routeABC

**结论**:
- Part3+Part4组合最优，且Route B+C组合最优
- Part3单独使用比Part4单独使用更有效
- Part3和Route B+C有显著协同（combined_routeABC显著优于combined）

**最终结论**:
- **推荐配置**: Part3基础配置 + Part4 Route B+C组合

---

## 总结

- **选项5**: 建立Part3和Part4的完整技术基线
- **选项6**: 在基线基础上探索Route空间，找到最优组合
- **选项7**: 快速验证新特性
- **选项8**: 快速筛选最佳Route

建议的实验顺序：7 → 8 → 5 → 6，从快速验证到完整探索。

