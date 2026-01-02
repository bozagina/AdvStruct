#!/usr/bin/env python3
"""批量添加 RAY_OBJECT_STORE_ALLOW_SLOW_STORAGE 环境变量"""
import os
import re

TARGET_DIR = "/2025233147/zzq/AdvStruct/rl"

count = 0
for root, dirs, files in os.walk(TARGET_DIR):
    for file in files:
        if file.endswith(".py"):
            filepath = os.path.join(root, file)
            try:
                with open(filepath, 'r', encoding='utf-8') as f:
                    content = f.read()
                
                # 检查是否已经设置了这个环境变量
                if 'RAY_OBJECT_STORE_ALLOW_SLOW_STORAGE' in content:
                    continue
                
                # 在 RAY_DEDUP_LOGS 之后添加
                pattern = r'(os\.environ\["RAY_DEDUP_LOGS"\]\s*=\s*"0")'
                replacement = r'\1\n    # 允许 Ray 使用磁盘存储（绕过 /dev/shm 大小检查）\n    os.environ["RAY_OBJECT_STORE_ALLOW_SLOW_STORAGE"] = "1"'
                
                new_content = re.sub(pattern, replacement, content)
                
                if new_content != content:
                    with open(filepath, 'w', encoding='utf-8') as f:
                        f.write(new_content)
                    print(f"✅ 已修改: {filepath}")
                    count += 1
            except Exception as e:
                print(f"❌ 处理 {filepath} 时出错: {e}")

print(f"\n总共修改了 {count} 个文件")

