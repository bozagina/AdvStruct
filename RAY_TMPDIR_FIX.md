# Ray 临时目录配置修复

## 问题
- `/dev/shm` 在容器中限制为 4GB
- Ray 对象存储需要更大的空间（32-896 GB）

## 解决方案
使用自定义磁盘目录：`/2025233147/zzq/ray_tmp`

## 已修改的文件
以下所有文件的 Ray 配置已更新：

1. ds_metaworld_ppo_mlp_with_param_more_stats_try_new_v5_dev.py (64 GB)
2. ds_metaworld_ppo_mlp_with_param_more_stats_try_new_v5.py (64 GB)
3. ds_metaworld_ppo_mlp_with_param_more_stats_try_new_v4.py (64 GB)
4. ds_metaworld_ppo_mlp_with_param_more_stats.py (64 GB)
5. ds_metaworld_ppo_mlp_add_vtrace_try_new_v4_with_param.py (64 GB)
6. ds_metaworld_ppo_mlp_add_vtrace_try_new_v4_with_param_fix.py (64 GB)
7. ds_wm_discrete_param_server.py (256 GB)
8. ds_wm_discrete.py (256 GB)
9. ds_wm_only_discrete.py (128 GB)
10. ds_wm.py (128 GB)
11. ds_wm_grpo.py (128 GB)
12. ds_libero_ppo.py (64 GB)
13. ds_libero_ppo_discrete.py (64 GB)
14. ds_meta.py (64 GB)
15. ds_demo.py (64 GB)
16. ds_metaworld_ppo.py (64 GB)
17. ray_eval.py (32 GB)

## 修改内容
- `TMPDIR`: /dev/shm → /2025233147/zzq/ray_tmp
- `TORCH_EXTENSIONS_DIR`: /dev/shm/torch_ext → /2025233147/zzq/ray_tmp/torch_ext
- `ray.init(_temp_dir)`: /dev/shm → /2025233147/zzq/ray_tmp
- `object_store_memory`: 根据任务复杂度调整为合理值

## 优势
- ✅ 不受 /dev/shm 4GB 限制
- ✅ 可以使用更大的对象存储（64-256 GB）
- ✅ 磁盘空间充足（1.4 PB 可用）
- ✅ 系统有 2TB 内存，磁盘缓存足够

## 注意事项
- 目录会自动创建（`os.makedirs(ray_tmp_dir, exist_ok=True)`）
- 建议定期清理 `/2025233147/zzq/ray_tmp` 目录
