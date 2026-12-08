"""Bounded, process-local caches. No validation decision is persisted to the dataset."""
from collections import OrderedDict
from copy import deepcopy
from threading import RLock


class MemoryCache:
    def __init__(self, limit=256):
        self.limit = limit
        self.entries = OrderedDict()
        self.lock = RLock()

    def get(self, key, fingerprint, build, copy=True):
        with self.lock:
            entry = self.entries.get(key)
            if entry is None or entry[0] != fingerprint:
                # Exceptions are never cached; changed/broken assets must keep failing.
                value = build()
                self.entries[key] = (fingerprint, value)
            else:
                value = entry[1]
            self.entries.move_to_end(key)
            while len(self.entries) > self.limit:
                self.entries.popitem(last=False)
            return deepcopy(value) if copy else value


def file_stamp(path):
    st = path.stat()
    return (str(path), st.st_size, st.st_mtime_ns, st.st_ctime_ns, st.st_ino)
