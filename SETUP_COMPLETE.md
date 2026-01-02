# AdvStruct 环境配置完成总结

## ✅ 已完成的配置

### 1. CUDA 和深度学习库安装

#### 降级到 CUDA 12.1 兼容版本
由于系统 CUDA 为 12.1，已将所有包降级到兼容版本：

| 包名 | 版本 | 说明 |
|------|------|------|
| **torch** | 2.4.0+cu121 | 从 2.5.1+cu124 降级 |
| **torchvision** | 0.19.0+cu121 | 匹配 PyTorch 2.4.0 |
| **torchaudio** | 2.4.0+cu121 | 匹配 PyTorch 2.4.0 |
| **xformers** | 0.0.27.post2 | 兼容 PyTorch 2.4.0 |
| **flash-attn** | 2.7.2.post1 | ✅ 成功从源码编译 |

#### CUDA 环境变量配置
创建了 conda 环境激活脚本：`$CONDA_PREFIX/etc/conda/activate.d/cuda_env.sh`

```bash
export CUDA_HOME=/usr/local/cuda-12.1
export PATH=$CUDA_HOME/bin:$PATH
export LD_LIBRARY_PATH=$CUDA_HOME/lib64:$LD_LIBRARY_PATH
export CUDAHOSTCXX=/usr/bin/gcc
export CC=/usr/bin/gcc
export CXX=/usr/bin/g++
```

### 2. Python 包结构修复

#### 创建 setup.py
将项目安装为可编辑包，解决 `ModuleNotFoundError: No module named 'rl'` 问题：

```bash
pip install -e .
```

现在可以正常使用：
- `from rl.metaworld_env import ...`
- `from rl.policies.mlp_actor_critic import ...`
- `from rl.com_utils import ...`

### 3. Ray 临时目录配置

#### 问题
- `/dev/shm` 在容器中限制为 4GB
- Ray 对象存储需求：32-896 GB

#### 解决方案
使用自定义磁盘目录：`/2025233147/zzq/ray_tmp`
- 磁盘空间：2.6 PB 总量，1.4 PB 可用
- 系统内存：2 TB（文件系统缓存充足）

#### 修改内容
已修改所有 17 个文件：
- `TMPDIR`: → `/2025233147/zzq/ray_tmp`
- `TORCH_EXTENSIONS_DIR`: → `/2025233147/zzq/ray_tmp/torch_ext`
- `ray.init(_temp_dir)`: → `/2025233147/zzq/ray_tmp`
- `object_store_memory`: 根据任务调整（32-256 GB）

## 🚀 使用指南

### 激活环境
```bash
conda activate advstruct
```

CUDA 环境变量会自动设置（通过激活脚本）

### 运行训练脚本
```bash
cd /2025233147/zzq/AdvStruct
python rl/ds_metaworld_ppo_mlp_with_param_more_stats_try_new_v5_dev.py
```

### 清理临时文件
定期清理 Ray 临时目录以释放磁盘空间：
```bash
rm -rf /2025233147/zzq/ray_tmp/*
```

## 📝 注意事项

1. **dlimp 包**: environment.yml 中已注释（`# - dlimp==0.0.1`），如需使用请从 GitHub 安装：
   ```bash
   git clone https://github.com/kvablack/dlimp.git
   cd dlimp && pip install -e .
   ```

2. **性能考虑**: 使用磁盘作为 Ray 临时目录比 `/dev/shm` 稍慢，但 2TB 内存的文件系统缓存会大大缓解这个问题。

3. **磁盘空间监控**: 定期检查 `/2025233147/zzq/ray_tmp` 目录大小，避免占用过多空间。

## ✅ 验证安装

```bash
# 验证 CUDA
nvcc --version

# 验证 PyTorch
python -c "import torch; print(f'PyTorch: {torch.__version__}, CUDA: {torch.cuda.is_available()}')"

# 验证 flash-attn
python -c "import flash_attn; print(f'flash-attn: {flash_attn.__version__}')"

# 验证模块导入
python -c "from rl.metaworld_env import MetaWorldWrapperDiscrete; print('✅ rl 模块导入成功')"
```

## 🎉 配置完成！
所有依赖和配置问题已解决，可以正常运行训练脚本。
EOF
cat /2025233147/zzq/AdvStruct/SETUP_COMPLETE.md

