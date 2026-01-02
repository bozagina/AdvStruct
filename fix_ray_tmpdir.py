#!/usr/bin/env python3
"""批量替换 rl 目录下所有文件中的 /dev/shm 为自定义目录"""
import os
import re

TARGET_DIR = "/2025233147/zzq/AdvStruct/rl"
NEW_TMPDIR = "/2025233147/zzq/ray_tmp"

replacements = [
    (r'os\.environ\["TMPDIR"\]\s*=\s*"/dev/shm"', f'os.environ["TMPDIR"] = "{NEW_TMPDIR}"'),
    (r'os\.environ\.setdefault\("TORCH_EXTENSIONS_DIR",\s*"/dev/shm/torch_ext"\)', f'os.environ.setdefault("TORCH_EXTENSIONS_DIR", "{NEW_TMPDIR}/torch_ext")'),
]

count = 0
for root, dirs, files in os.walk(TARGET_DIR):
    for file in files:
        if file.endswith(".py"):
            filepath = os.path.join(root, file)
            try:
                with open(filepath, 'r', encoding='utf-8') as f:
                    content = f.read()
                
                original = content
                for pattern, replacement in replacements:
                    content = re.sub(pattern, replacement, content)
                
                if content != original:
                    with open(filepath, 'w', encoding='utf-8') as f:
                        f.write(content)
                    print(f"✅ 已修改: {filepath}")
                    count += 1
            except Exception as e:
                print(f"❌ 处理 {filepath} 时出错: {e}")

print(f"\n总共修改了 {count} 个文件")


