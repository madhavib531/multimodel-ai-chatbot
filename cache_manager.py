
from cachetools import TTLCache
import hashlib
import json
from threading import RLock

# Benchmark cache only; the app deliberately does not cache private chat turns.
response_cache = TTLCache(maxsize=100, ttl=600)
_cache_lock = RLock()


def generate_cache_key(model, messages):
    """Create a unique key for each model and conversation."""
    content = json.dumps(
        {"model": model, "messages": messages},
        sort_keys=True
    )
    return hashlib.sha256(content.encode("utf-8")).hexdigest()


def get_cached_response(model, messages):
    """Return a cached response if available."""
    key = generate_cache_key(model, messages)
    with _cache_lock:
        return response_cache.get(key)


def save_cached_response(model, messages, response):
    """Save a response in the cache."""
    key = generate_cache_key(model, messages)
    with _cache_lock:
        response_cache[key] = response
