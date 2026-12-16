"""Byte-budgeted LRU cache for streamed weights (MoE experts or dense
layers), plus the
float-GB budget validation shared by the streaming load path.

No torch import here: the cache is generic over the values it holds,
which keeps budget validation usable (and testable) without the heavy
runtime installed.
"""

import math
import threading
from collections import OrderedDict

GB = 1024**3


def validate_gb(name, value):
    """Validate a memory budget given as a float in GB, return bytes.

    ``memory_budget=8.0`` means 8 GB, ``0.5`` means 512 MB, and a plain
    int like ``8`` is accepted as ``8.0``. Strings are never parsed:
    ``"8GB"`` raises TypeError showing the float form.
    """
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(
            f"{name} must be a float in GB, e.g. {name}=8.0 for 8 GB; "
            f"got {value!r}. Strings like '8GB' are not accepted."
        )
    value = float(value)
    if not math.isfinite(value) or value <= 0:
        raise ValueError(f"{name} must be a finite number > 0 (GB); got {value!r}")
    return int(value * GB)


def validate_budgets(memory_budget, expert_cache):
    """Validate the (memory_budget, expert_cache) pair, return bytes.

    Returns ``(budget_bytes, cache_bytes_or_None)``. Raises before any
    download happens when the values are malformed.
    """
    if expert_cache is not None and memory_budget is None:
        raise ValueError(
            "expert_cache only applies with memory_budget; pass both, "
            "e.g. memory_budget=8.0, expert_cache=2.0 (floats, in GB)."
        )
    budget_bytes = validate_gb("memory_budget", memory_budget)
    cache_bytes = None
    if expert_cache is not None:
        cache_bytes = validate_gb("expert_cache", expert_cache)
        if cache_bytes > budget_bytes:
            raise ValueError(
                f"expert_cache={expert_cache} GB exceeds "
                f"memory_budget={memory_budget} GB."
            )
    return budget_bytes, cache_bytes


class ExpertCache:
    """LRU cache bounded by resident bytes, not entry count.

    ``get(key, loader)`` calls ``loader()`` on a miss; the loader
    returns ``(value, resident_bytes, bytes_read)`` where
    ``resident_bytes`` is what the value occupies in the cache's memory
    (system RAM on CPU, device memory on CUDA/MPS/TPU, after any
    dtype conversion) and ``bytes_read`` is what was read from disk.
    An entry larger than the whole budget is returned uncached rather
    than evicting everything and still not fitting.
    """

    def __init__(self, max_bytes):
        if max_bytes <= 0:
            raise ValueError(f"expert cache budget must be > 0 bytes; got {max_bytes}")
        self.max_bytes = int(max_bytes)
        self._entries = OrderedDict()  # key -> (value, resident_bytes)
        self._prefetched = set()  # loaded by prefetch, not yet demanded
        self._inflight = {}  # key -> Event, a load running outside the lock
        self._current_bytes = 0
        self.hits = 0
        self.misses = 0
        self.evictions = 0
        self.bytes_read = 0
        # Prefetch fetches on background threads while the main thread
        # computes; the lock keeps the LRU bookkeeping consistent and
        # loaders run outside it (see get()).
        self._lock = threading.Lock()

    def get(self, key, loader, count=True):
        # count=False is for prefetch. A prefetched entry counts as a
        # miss when it is first demanded (it cost a disk read for that
        # token), not as a hit; only entries already used and still
        # resident count as hits. That keeps hit_rate honest under
        # eviction instead of crediting prefetch loads as hits.
        #
        # Loaders run outside the lock (guarded by an in-flight event
        # per key) so prefetch threads can read several experts/layers
        # from disk and copy them to the device in parallel while the
        # main thread computes; a demand for a key already loading
        # waits for that load instead of starting a second read.
        while True:
            with self._lock:
                entry = self._entries.get(key)
                if entry is not None:
                    if count:
                        if key in self._prefetched:
                            self._prefetched.discard(key)
                            self.misses += 1
                        else:
                            self.hits += 1
                    self._entries.move_to_end(key)
                    return entry[0]
                event = self._inflight.get(key)
                if event is None:
                    event = threading.Event()
                    self._inflight[key] = event
                    break
            event.wait()
        try:
            value, resident_bytes, bytes_read = loader()
        except BaseException:
            with self._lock:
                self._inflight.pop(key, None)
                event.set()
            raise
        with self._lock:
            self._inflight.pop(key, None)
            if count:
                self.misses += 1
            self.bytes_read += bytes_read
            if resident_bytes <= self.max_bytes:
                while self._current_bytes + resident_bytes > self.max_bytes:
                    evicted_key, (_, evicted_bytes) = self._entries.popitem(
                        last=False
                    )
                    self._prefetched.discard(evicted_key)
                    self._current_bytes -= evicted_bytes
                    self.evictions += 1
                self._entries[key] = (value, resident_bytes)
                if not count:
                    self._prefetched.add(key)
                self._current_bytes += resident_bytes
            event.set()
        return value

    def stats(self):
        fetches = self.hits + self.misses
        return {
            "hits": self.hits,
            "misses": self.misses,
            "fetches": fetches,
            "hit_rate": (self.hits / fetches) if fetches else 0.0,
            "evictions": self.evictions,
            "bytes_read": self.bytes_read,
            "current_bytes": self._current_bytes,
            "max_bytes": self.max_bytes,
            "entries": len(self._entries),
        }
