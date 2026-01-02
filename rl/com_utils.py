import socket
import contextlib
import time
import random

def find_free_port(max_retries: int = 10, base_port: int = 29500) -> int:
    """
    查找空闲端口，支持重试机制。
    优先使用 base_port 附近的端口，如果都被占用则使用系统分配的临时端口。
    """
    # 添加随机偏移，避免多个进程同时从相同端口开始扫描
    random_offset = random.randint(0, 100)
    
    # 首先尝试 base_port 附近的端口（常用范围）
    for i in range(1000):
        # 使用随机偏移来分散端口扫描
        offset = (i + random_offset) % 1000
        port = base_port + offset
        if _is_port_available(port):
            # 双重检查：再次验证端口可用性，避免竞争条件
            time.sleep(0.01)  # 短暂延迟
            if _is_port_available(port):
                return port
    
    # 如果常用范围都被占用，使用系统分配的临时端口
    for _ in range(max_retries):
        with contextlib.closing(socket.socket(socket.AF_INET, socket.SOCK_STREAM)) as s:
            try:
                s.bind(("", 0))
                s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
                port = s.getsockname()[1]
                # 验证端口确实可用
                if _is_port_available(port):
                    return port
            except Exception:
                continue
    
    # 如果所有方法都失败，抛出异常
    raise RuntimeError(f"无法找到空闲端口（已重试 {max_retries} 次）")


def _is_port_available(port: int) -> bool:
    """检查端口是否可用"""
    try:
        with contextlib.closing(socket.socket(socket.AF_INET, socket.SOCK_STREAM)) as s:
            s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            s.bind(("", port))
            return True
    except (OSError, socket.error):
        return False


def find_free_port_with_retry(max_retries: int = 5, delay: float = 0.1) -> int:
    """
    查找空闲端口，带重试和延迟机制，避免竞争条件。
    """
    for attempt in range(max_retries):
        try:
            port = find_free_port()
            # 再次验证端口可用性，避免竞争
            time.sleep(delay * (attempt + 1))  # 递增延迟
            if _is_port_available(port):
                return port
        except Exception as e:
            if attempt == max_retries - 1:
                raise RuntimeError(f"查找空闲端口失败: {e}")
            time.sleep(delay * (attempt + 1))
            continue
    
    raise RuntimeError(f"查找空闲端口失败（已重试 {max_retries} 次）")