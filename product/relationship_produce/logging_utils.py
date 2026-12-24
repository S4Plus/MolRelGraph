from __future__ import annotations

import os
import sys
from datetime import datetime


class TeeStream:
    def __init__(self, original_stream, file_stream):
        self.original_stream = original_stream
        self.file_stream = file_stream

    def write(self, data):
        self.original_stream.write(data)
        self.file_stream.write(data)
        self.flush()
        return len(data)

    def flush(self):
        self.original_stream.flush()
        self.file_stream.flush()

    def isatty(self):
        try:
            return self.original_stream.isatty()
        except Exception:
            return False


def configure_run_logging(output_dir, command_name, log_file=None):
    os.makedirs(output_dir, exist_ok=True)
    if not log_file:
        log_file = os.path.join(output_dir, "relationship_produce.log")

    log_path = os.path.abspath(os.path.expanduser(log_file))
    os.makedirs(os.path.dirname(log_path), exist_ok=True)
    file_stream = open(log_path, "a", encoding="utf-8")

    sys.stdout = TeeStream(sys.stdout, file_stream)
    sys.stderr = TeeStream(sys.stderr, file_stream)

    started_at = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    print("=" * 80)
    print(f"[{started_at}] 启动关系构建任务: command={command_name}")
    print(f"日志文件: {log_path}")
    return log_path

