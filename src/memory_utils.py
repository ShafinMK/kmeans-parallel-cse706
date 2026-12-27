import psutil
import os


def get_process_memory_mb():
    """Return current process RSS in MB"""
    proc = psutil.Process(os.getpid())
    return proc.memory_info().rss / (1024 * 1024)


def get_children_memory_mb():
    """Return total RSS of child processes in MB"""
    proc = psutil.Process(os.getpid())
    total = 0.0
    for child in proc.children(recursive=True):
        try:
            total += child.memory_info().rss / (1024 * 1024)
        except psutil.NoSuchProcess:
            pass
    return total


def get_total_tree_memory_mb():
    """Parent + all children RSS in MB"""
    return get_process_memory_mb() + get_children_memory_mb()