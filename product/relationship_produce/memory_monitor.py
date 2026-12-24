import os
import threading
import time

import resource

MEMORY_PEAK = 0.0
MEMORY_MONITOR_ACTIVE = False
MEMORY_MONITOR_INTERVAL = 1.0
memory_monitor_thread = None
memory_lock = threading.Lock()


def monitor_memory_usage():
    try:
        usage = resource.getrusage(resource.RUSAGE_SELF)
        # Linux reports ru_maxrss in KB.
        return usage.ru_maxrss / 1024.0
    except Exception:
        return 0.0


def memory_monitor_function():
    global MEMORY_PEAK, MEMORY_MONITOR_ACTIVE
    while MEMORY_MONITOR_ACTIVE:
        current_memory = monitor_memory_usage()
        with memory_lock:
            if current_memory > MEMORY_PEAK:
                MEMORY_PEAK = current_memory
        time.sleep(MEMORY_MONITOR_INTERVAL)


def set_monitor_interval(interval_seconds):
    global MEMORY_MONITOR_INTERVAL
    MEMORY_MONITOR_INTERVAL = float(interval_seconds)


def start_memory_monitor():
    global MEMORY_MONITOR_ACTIVE, MEMORY_PEAK, memory_monitor_thread
    if memory_monitor_thread is None or not memory_monitor_thread.is_alive():
        with memory_lock:
            MEMORY_PEAK = 0.0
        MEMORY_MONITOR_ACTIVE = True
        memory_monitor_thread = threading.Thread(target=memory_monitor_function, daemon=True)
        memory_monitor_thread.start()
        print(f"内存监控已启动，采样间隔: {MEMORY_MONITOR_INTERVAL}秒")


def stop_memory_monitor():
    global MEMORY_MONITOR_ACTIVE
    MEMORY_MONITOR_ACTIVE = False
    if memory_monitor_thread and memory_monitor_thread.is_alive():
        memory_monitor_thread.join(timeout=2.0)

    with memory_lock:
        peak = MEMORY_PEAK

    print(f"内存监控已停止，峰值内存使用: {peak:.2f} MB")
    return peak


def get_peak_memory():
    with memory_lock:
        return MEMORY_PEAK
