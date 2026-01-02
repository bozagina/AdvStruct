import os
import re

TARGET_DIR = "/2025233147/zzq/AdvStruct/rl"

# 映射：绝对路径前缀 -> 替换后的 Python 表达式
# 注意顺序：长路径优先
REPLACEMENTS = [
    ("/cpfs01/qianfy_workspace/openvla_oft_rl", "PROJECT_ROOT"),
    ("/cpfs01/liuwei_workspace/openvla_oft_rl", "PROJECT_ROOT"),
    ("/cpfs01/jinshiji_workspace/openvla_oft_rl", "PROJECT_ROOT"),
    ("/cpfs01/liuwei_workspace/models", "os.path.join(PROJECT_ROOT, 'models', 'liuwei')"),
    ("/cpfs01/lcx_workspace/models", "os.path.join(PROJECT_ROOT, 'models', 'lcx')"),
]

def get_project_root_code():
    return """
import os
import sys
# AdvStruct/rl -> AdvStruct
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
"""

def process_file(filepath):
    with open(filepath, 'r') as f:
        content = f.read()
    
    original_content = content
    modified = False
    
    # 检查是否需要插入 PROJECT_ROOT 定义
    needs_root = False
    for old, _ in REPLACEMENTS:
        if old in content:
            needs_root = True
            break
            
    if not needs_root:
        return

    # 替换路径
    for old, new_base in REPLACEMENTS:
        # Pattern: (f?['"]){old}(.*?)['"]
        pattern = r"(f?)(['\"])" + re.escape(old) + r"(.*?)(\2)"
        
        def replace_func(match):
            prefix = match.group(1) # f or empty
            quote = match.group(2)
            rest = match.group(3)
            
            # 去掉开头的 /
            if rest.startswith('/'):
                rest = rest[1:]
            
            # 如果 rest 为空，直接返回 base
            if not rest:
                return new_base
                
            return f"os.path.join({new_base}, '{rest}')"

        if old in content:
            content = re.sub(pattern, replace_func, content)
            modified = True

    if modified:
        # 插入 PROJECT_ROOT 定义
        if "PROJECT_ROOT =" not in content:
            # 尝试在 import os 之后插入
            # 查找第一个 import os（单独一行或在开头）
            match = re.search(r"^import os\s*$", content, re.MULTILINE)
            if match:
                content = content[:match.end()] + get_project_root_code() + content[match.end():]
            else:
                # 在文件开头插入
                # 检查是否有 shebang
                if content.startswith("#!"):
                    first_line_end = content.find('\n') + 1
                    content = content[:first_line_end] + get_project_root_code() + content[first_line_end:]
                else:
                    content = get_project_root_code() + content
                
        # 再次清理：
        # 1. 重复导入
        content = content.replace("import os\nimport os", "import os")
        # 2. os.path.join(..., '') -> ...
        content = content.replace(", '')", ")")
        
        print(f"Modifying {filepath}")
        with open(filepath, 'w') as f:
            f.write(content)

# 遍历文件
print(f"Scanning {TARGET_DIR}...")
for root, dirs, files in os.walk(TARGET_DIR):
    for file in files:
        if file.endswith(".py"):
            process_file(os.path.join(root, file))
