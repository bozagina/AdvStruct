# 训练速度下降问题调查报告

## 问题概述
训练速度在约22,000步后突然跌至接近0 Steps/Sec，导致训练几乎停滞。

## 调查发现

### 1. **Ray对象存储溢出（主要瓶颈）**

**问题描述：**
- 日志显示Ray对象存储已经溢出，大量数据被spill到磁盘：
  - Spilled 2048 MiB (2GB)
  - Spilled 4096 MiB (4GB)
  - Spilled 8192 MiB (8GB)
  - Spilled 16386 MiB (16GB+)
- 写入吞吐量在下降：85 MiB/s → 83 MiB/s → 63 MiB/s → 66 MiB/s

**根本原因：**
- 当前脚本中Ray对象存储只分配了**10GB**（`ds_metaworld_ppo_mlp_with_param_more_stats_try_new_v5_dev.py` 第3089行）
- 随着训练进行，replay buffer中存储的数据越来越多，超过了10GB的限制
- 当对象存储满了后，Ray会频繁将数据spill到磁盘，导致严重的I/O瓶颈

**影响：**
- 频繁的磁盘I/O操作会阻塞训练流程
- 数据在内存和磁盘之间频繁交换，导致训练速度急剧下降

### 2. **进程资源占用情况**

#### CPU占用：
- **InferenceActor**: 116% CPU（非常高，说明推理任务繁忙）
- **ReplayBufferActor**: 55.9% CPU（数据操作频繁）
- **TrainerActor**: 21.7% CPU（相对正常）

#### 内存占用：
- **ReplayBufferActor**: 26.9GB（占用大量内存，说明replay buffer中存储了大量轨迹数据）
- **TrainerActor**: 12.4GB（正常）
- **InferenceActor**: 1.5GB（正常）
- **系统总内存**: 2TB，已用369GB，可用1.6TB（内存充足，不是OOM问题）

### 3. **系统资源状态**

- **内存**: 充足（2TB总内存，1.6TB可用）
- **CPU**: 负载较高（load average: 42.67），但主要是Ray worker进程占用
- **磁盘**: 充足（文件系统使用率48%）

## 解决方案建议

### 方案1：增加Ray对象存储大小（推荐）

修改 `ds_metaworld_ppo_mlp_with_param_more_stats_try_new_v5_dev.py` 第3089行：

```python
# 当前配置（不足）
object_store_size_gb = 10

# 建议配置（根据系统内存调整）
object_store_size_gb = 64  # 或更大，如128GB
```

**理由：**
- 系统有充足的内存（2TB总内存，1.6TB可用）
- ReplayBufferActor已经占用26.9GB内存，说明需要更大的对象存储
- 其他版本的脚本使用了64GB或256GB的对象存储

### 方案2：优化Replay Buffer大小

如果replay buffer存储了过多历史数据，可以考虑：
- 减少replay buffer的容量
- 更频繁地清理旧数据
- 使用更高效的数据结构

### 方案3：调整Ray配置

在 `ray.init()` 中添加更多配置：

```python
ray.init(
    ignore_reinit_error=True,
    _temp_dir=ray_tmp_dir,
    include_dashboard=False,
    object_store_memory=object_store_memory_bytes,
    # 添加以下配置
    _system_config={
        "object_spilling_config": {
            "type": "filesystem",
            "params": {
                "directory_path": "/2025233147/zzq/ray_tmp/spill"
            }
        }
    }
)
```

## 日志证据

### Ray对象存储溢出日志：
```
[36m(raylet)[0m Spilled 2048 MiB, 7045 objects, write throughput 85 MiB/s.
[36m(raylet)[0m Spilled 4096 MiB, 14152 objects, write throughput 83 MiB/s.
[36m(raylet)[0m Spilled 8192 MiB, 28308 objects, write throughput 63 MiB/s.
[36m(raylet)[0m Spilled 16386 MiB, 56712 objects, write throughput 66 MiB/s.
```

### 初始警告：
```
WARNING: The object store is using /2025233147/zzq/ray_tmp instead of /dev/shm 
because /dev/shm has only 4294905856 bytes available. This will harm performance!
```

## 结论

**主要问题**：Ray对象存储配置过小（10GB），导致数据溢出到磁盘，造成严重的I/O瓶颈。

**建议行动**：
1. 立即将Ray对象存储大小增加到64GB或更大
2. 监控训练过程中的对象存储使用情况
3. 如果问题持续，考虑优化replay buffer的数据管理策略

