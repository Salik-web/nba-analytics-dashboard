import json
import os
import time
import tempfile
from filelock import FileLock
from config import CACHE_DIR


class CacheManager:
    def __init__(self):
        os.makedirs(CACHE_DIR, exist_ok=True)
        self._meta_path = os.path.join(CACHE_DIR, "meta.json")
        self._meta_lock = FileLock(self._meta_path + ".lock")

    def _cache_path(self, key: str) -> str:
        return os.path.join(CACHE_DIR, f"{key}.json")

    def _read_meta(self) -> dict:
        if not os.path.exists(self._meta_path):
            return {}
        with open(self._meta_path, "r") as f:
            return json.load(f)

    def _write_meta(self, meta: dict):
        tmp = self._meta_path + ".tmp"
        with open(tmp, "w") as f:
            json.dump(meta, f)
        os.replace(tmp, self._meta_path)

    def is_stale(self, key: str, ttl: int) -> bool:
        with self._meta_lock:
            meta = self._read_meta()
        ts = meta.get(key, 0)
        return (time.time() - ts) > ttl

    def read(self, key: str):
        path = self._cache_path(key)
        if not os.path.exists(path):
            return None
        with open(path, "r") as f:
            return json.load(f)

    def write(self, key: str, data):
        path = self._cache_path(key)
        tmp = path + ".tmp"
        with open(tmp, "w") as f:
            json.dump(data, f)
        os.replace(tmp, path)

        with self._meta_lock:
            meta = self._read_meta()
            meta[key] = time.time()
            self._write_meta(meta)

    def invalidate(self, key: str):
        with self._meta_lock:
            meta = self._read_meta()
            meta.pop(key, None)
            self._write_meta(meta)
        path = self._cache_path(key)
        if os.path.exists(path):
            os.remove(path)
