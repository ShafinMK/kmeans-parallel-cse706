import threading
import time
import psutil
import os


class MemoryMonitor:
    """Background thread that samples total process-tree RSS every `interval` seconds."""

    def __init__(self, interval=0.05):
        self.interval = interval
        self.peak_mb = 0.0
        self._stop = threading.Event()
        self._thread = None

    def _sample(self):
        proc = psutil.Process(os.getpid())
        while not self._stop.is_set():
            try:
                total = proc.memory_info().rss
                for child in proc.children(recursive=True):
                    try:
                        total += child.memory_info().rss
                    except psutil.NoSuchProcess:
                        pass
                mb = total / (1024 * 1024)
                if mb > self.peak_mb:
                    self.peak_mb = mb
            except psutil.NoSuchProcess:
                break
            time.sleep(self.interval)

    def start(self):
        self._stop.clear()
        self.peak_mb = 0.0
        self._thread = threading.Thread(target=self._sample, daemon=True)
        self._thread.start()

    def stop(self):
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=1.0)
        return self.peak_mb