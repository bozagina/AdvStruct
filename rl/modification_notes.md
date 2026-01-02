# 修改说明：从 Libero PPO 训练脚本适配到 MetaWorld MLP Actor-Critic 训练脚本

## 概述
将 `ds_libero_ppo_discrete.py` 适配为 MetaWorld 环境的 MLP-based Actor-Critic 训练脚本。主要修改包括：
- 环境从 Libero 改为 MetaWorld
- 模型从 OpenVLA ActorCritic 改为 MLPActorCritic
- 动作处理逻辑从多动作chunk改为单动作
- 配置参数调整

## 已完成修改部分

### ✅ 1. 导入和依赖修改
**状态**: 已完成

**修改内容**:
- 移除 OpenVLA 相关导入：`from experiments.robot.sole_utils import (get_processor,)`, `from prismatic.vla.constants import NUM_ACTIONS_CHUNK, ACTION_DIM`
- 移除 Libero 相关导入：`from experiments.robot.libero.libero_utils import GenerateConfig, TaskSuite`
- 移除 `from rl.actor_critic_model_discrete import ActorCritic`
- 移除 `from rl.utils import prepare_one_obs`
- 添加 MetaWorld 相关导入：`from rl.metaworld_env import MetaWorldWrapperDiscrete`
- 添加 MLP 模型导入：`from rl.policies.mlp_actor_critic import MLPActorCritic`

**原因**: 新的环境和模型有不同的接口和依赖。

### ✅ 2. 配置参数修改

**状态**: 已完成

**修改内容**:
- BENCHMARK: 从 `TaskSuite.LIBERO_OBJECT` 改为 MetaWorld 任务列表 `METAWORLD_TASKS`
- 移除 OpenVLA 相关配置：`PRETRAINED_CHECKPOINT`, `USE_BF16`, `TORCH_DTYPE`
- 添加 MLP 模型配置：`STATE_DIM = 39`, `ACTION_DIM = 4`, `N_ACTION_BINS = 256`
- 调整训练参数：减少 `NUM_ROLLOUT_WORKERS` 从40到10，`NUM_EVAL_WORKERS` 从1到2（MetaWorld 环境更轻量）
- CKPT_DIR 调整为 MetaWorld 路径

**原因**: MetaWorld 使用低维状态空间，MLP 模型配置不同。

### ✅ 3. 数据结构修改

**状态**: 已完成

**修改内容**:
- Experience dataclass: `obs` 从 `Dict[str, torch.Tensor]` 改为 `np.ndarray`（直接存储状态向量）
- ReplayBufferActor.sample(): 修改为返回 numpy 数组而不是字典列表

**原因**: MLP 模型直接处理 numpy 数组状态向量。

### ✅ 4. Worker 类修改

**状态**: 已完成

**修改内容**:
- **BaseWorkerActor**:
  - 移除 `get_processor` 调用和 `cfg` 参数
  - 环境初始化改为 `MetaWorldWrapperDiscrete`
  - 移除 `prepare_one_obs` 调用，直接使用状态向量

- **RolloutWorkerActor.run()**:
  - 移除 `for i in range(len(action_env))` 循环
  - 直接使用单个动作 `action_env` 执行环境步骤
  - 移除 chunk 相关逻辑

- **EvaluationWorkerActor.run()**:
  - 同上，移除动作chunk循环

**原因**: MLP 模型输出单步动作，不需要多步chunk处理。

### ✅ 5. InferenceActor 修改

**状态**: 已完成

**修改内容**:
- 移除 `get_processor` 和 OpenVLA 相关初始化
- 模型初始化改为 `MLPActorCritic`
- 移除 `NUM_ACTIONS_CHUNK` 相关张量重塑
- 动作处理：直接返回单动作而不是动作序列
- 添加离散到连续动作的转换逻辑
- 移除 `unnormalize_actions` 调用（使用简单的线性映射）

**原因**: MLP 模型架构和接口与 OpenVLA 完全不同。

### ✅ 6. TrainerActor 修改

**状态**: 已完成

**修改内容**:
- 移除 OpenVLA 配置相关代码
- 模型初始化改为 `MLPActorCritic`
- 数据获取：直接处理 numpy 数组而不是字典
- 动作损失计算：移除 `NUM_ACTIONS_CHUNK` 维度处理
- 保持 PPO 算法逻辑不变

**原因**: 核心 PPO 算法相同，只是模型接口不同。

### ✅ 7. 主函数和配置修改

**状态**: 已完成

**修改内容**:
- 日志目录调整为 MetaWorld
- 环境任务数调整（使用 `len(METAWORLD_TASKS)`）
- 移除 OpenVLA 配置函数

**原因**: 适配新的环境和模型配置。

## 关键技术细节

### 动作处理差异
- **原代码**: OpenVLA 输出动作chunk（序列），需要循环执行每个动作
- **新代码**: MLP 输出单步离散动作，直接执行

### 观测处理差异
- **原代码**: 图像 + 文本描述，需要复杂预处理
- **新代码**: 直接使用39维状态向量，无需预处理

### 模型接口差异
- **原代码**: OpenVLA 有复杂的预处理器和后处理
- **新代码**: MLP 模型接口简单，直接状态->动作logits

## 修复的问题

### 1. 动作转换逻辑
**问题**: 最初在 InferenceActor 中错误地引用了 `self.model.env` 属性
**解决方案**: 使用简单的线性映射将离散动作转换为连续动作范围 [-1, 1]

### 2. 广播组名称错误
**问题**: 主函数中拼写错误 `BROADCAST_GROUP_GROUP`
**解决方案**: 修正为正确的 `BROADCAST_GROUP_NAME`

### 3. 数据类型处理
**问题**: ReplayBuffer 需要处理 numpy 数组而不是字典
**解决方案**: 修改 Experience 和 ReplayBufferActor 以直接处理 numpy 数组

## 测试和验证要点

1. **环境接口测试**: 确保 MetaWorldWrapperDiscrete 正常工作
2. **模型接口测试**: 确保 MLPActorCritic 前向传播正常
3. **动作转换测试**: 确保离散动作正确转换为连续动作
4. **分布式训练测试**: 确保 Ray actors 正常通信
5. **PPO 算法测试**: 确保策略和价值损失计算正确

## 总结

✅ **所有修改已完成** - 新训练脚本 `ds_metaworld_ppo_mlp.py` 已创建完成
- 语法检查通过
- 所有核心组件已适配
- 动作处理逻辑已修复（移除chunk循环）
- 配置参数已调整适配 MetaWorld 和 MLP 模型
**文件位置**: `ds_libero_ppo_discrete.py` -> `ds_metaworld_ppo_mlp.py`

**修改内容**:
- 移除 OpenVLA 相关导入：`from experiments.robot.sole_utils import (get_processor,)`, `from prismatic.vla.constants import NUM_ACTIONS_CHUNK, ACTION_DIM`
- 移除 Libero 相关导入：`from experiments.robot.libero.libero_utils import GenerateConfig, TaskSuite`
- 移除 `from rl.actor_critic_model_discrete import ActorCritic`
- 移除 `from rl.utils import prepare_one_obs`
- 添加 MetaWorld 相关导入：`from rl.metaworld_env import MetaWorldWrapperDiscrete`
- 添加 MLP 模型导入：`from rl.policies.mlp_actor_critic import MLPActorCritic`

**原因**: 新的环境和模型有不同的接口和依赖。

### 2. 配置参数修改

**修改内容**:
- BENCHMARK: 从 `TaskSuite.LIBERO_OBJECT` 改为 MetaWorld 任务列表
- 移除 OpenVLA 相关配置：`PRETRAINED_CHECKPOINT`, `USE_BF16`, `TORCH_DTYPE`
- 添加 MLP 模型配置：`STATE_DIM = 39`, `ACTION_DIM = 4`, `N_ACTION_BINS = 256`
- 调整训练参数：减少 `NUM_ROLLOUT_WORKERS` 和 `NUM_EVAL_WORKERS`（MetaWorld 环境更轻量）

**原因**: MetaWorld 使用低维状态空间，MLP 模型配置不同。

### 3. 数据结构修改

**修改内容**:
- Experience dataclass 保持不变，但动作相关字段调整
- `action_token` 从 `(ACTION_DIM,)` 改为 `(ACTION_DIM,)`（保持一致）
- 移除 `NUM_ACTIONS_CHUNK` 相关逻辑

**原因**: MLP 模型直接输出单步动作，不需要chunk处理。

### 4. Worker 类修改

**修改内容**:
- BaseWorkerActor:
  - 移除 `get_processor` 调用
  - 环境初始化改为 `MetaWorldWrapperDiscrete`
  - 移除 `prepare_one_obs` 调用，直接使用状态向量

- RolloutWorkerActor.run():
  - 移除 `for i in range(len(action_env))` 循环
  - 直接使用单个动作 `action_env[0]` 执行环境步骤
  - 移除 chunk 相关逻辑

- EvaluationWorkerActor.run():
  - 同上，移除动作chunk循环

**原因**: MLP 模型输出单步动作，不需要多步chunk处理。

### 5. InferenceActor 修改

**修改内容**:
- 移除 `get_processor` 和 OpenVLA 相关初始化
- 模型初始化改为 `MLPActorCritic`
- 移除 `NUM_ACTIONS_CHUNK` 相关张量重塑
- 动作处理：直接返回单动作而不是动作序列
- 移除 `unnormalize_actions` 调用（MLP 模型直接输出离散动作）

**原因**: MLP 模型架构和接口与 OpenVLA 完全不同。

### 6. TrainerActor 修改

**修改内容**:
- 移除 OpenVLA 配置相关代码
- 模型初始化改为 `MLPActorCritic`
- 动作损失计算：移除 `NUM_ACTIONS_CHUNK` 维度处理
- 保持 PPO 算法逻辑不变

**原因**: 核心 PPO 算法相同，只是模型接口不同。

### 7. 主函数和配置修改

**修改内容**:
- `build_openvla_cfg()` -> `build_mlp_cfg()` 或移除
- 日志目录调整为 MetaWorld
- 环境任务数调整（MetaWorld 有固定任务数）

**原因**: 适配新的环境和模型配置。

## 关键技术细节

### 动作处理差异
- **原代码**: OpenVLA 输出动作chunk（序列），需要循环执行每个动作
- **新代码**: MLP 输出单步离散动作，直接执行

### 观测处理差异
- **原代码**: 图像 + 文本描述，需要复杂预处理
- **新代码**: 直接使用39维状态向量，无需预处理

### 模型接口差异
- **原代码**: OpenVLA 有复杂的预处理器和后处理
- **新代码**: MLP 模型接口简单，直接状态->动作logits

## 测试和验证要点

1. 环境接口测试：确保 MetaWorldWrapperDiscrete 正常工作
2. 模型接口测试：确保 MLPActorCritic 前向传播正常
3. 动作转换测试：确保离散动作正确转换为连续动作
4. 分布式训练测试：确保 Ray actors 正常通信
5. PPO 算法测试：确保策略和价值损失计算正确

## 潜在问题和解决方案

1. **内存使用**: MetaWorld 环境更轻量，可能需要调整批次大小
2. **训练稳定性**: MLP 模型可能需要调整学习率和正则化
3. **收敛速度**: MetaWorld 任务可能比 Libero 更容易或更难收敛
4. **动作离散化**: 256 bins 可能需要调整以获得更好的性能
