"""Windows load and memory samples; CPU temperature is unavailable."""
import ctypes
from ctypes import wintypes
import json
from pathlib import Path
import re
import time


class MemoryStatus(ctypes.Structure):
    _fields_ = [('length', wintypes.DWORD), ('memory_load', wintypes.DWORD),
                ('total_physical', ctypes.c_ulonglong), ('available_physical', ctypes.c_ulonglong),
                ('total_page_file', ctypes.c_ulonglong), ('available_page_file', ctypes.c_ulonglong),
                ('total_virtual', ctypes.c_ulonglong), ('available_virtual', ctypes.c_ulonglong),
                ('available_extended_virtual', ctypes.c_ulonglong)]


def cpu_times():
    values = [wintypes.FILETIME() for _ in range(3)]
    if not ctypes.windll.kernel32.GetSystemTimes(*(ctypes.byref(value) for value in values)):
        raise ctypes.WinError()
    return [value.dwLowDateTime + (value.dwHighDateTime << 32) for value in values]


def sample_system():
    before = cpu_times()
    time.sleep(1)
    after = cpu_times()
    idle, kernel, user = [b - a for a, b in zip(before, after)]
    total = kernel + user
    memory = MemoryStatus()
    memory.length = ctypes.sizeof(memory)
    if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(memory)):
        raise ctypes.WinError()
    return dict(cpu_usage_percent_1second=100 * (total - idle) / total if total else None,
                cpu_temperature_celsius=None,
                cpu_temperature_source='Unavailable through current system interface',
                physical_memory_used_percent=float(memory.memory_load),
                physical_memory_available_mib=memory.available_physical / 1024 ** 2)


def collect_system(out, stop, gpu_samples, errors, now):
    out = Path(out)
    while not stop.is_set():
        try:
            row = dict(timestamp=now(), **sample_system())
            log_path = out / 'console.log'
            log = log_path.read_text(encoding='utf-8', errors='replace') if log_path.exists() else ''
            matches = re.findall(r'epoch (\d+)/(\d+) step (\d+)/(\d+)', log)
            if matches:
                epoch, epochs, step, steps = map(int, matches[-1])
                row.update(latest_logged_epoch=epoch, latest_logged_step=step,
                           steps_per_epoch=steps, planned_epochs=epochs)
            row['last_gpu_sample'] = gpu_samples[-1] if gpu_samples else None
            with (out / 'system-spot-checks.jsonl').open('a', encoding='utf-8') as stream:
                stream.write(json.dumps(row, ensure_ascii=False) + '\n')
        except Exception as exc:
            errors.append(f'{type(exc).__name__}: {exc}')
        stop.wait(29)
