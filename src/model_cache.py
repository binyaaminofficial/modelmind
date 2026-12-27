"""
ModelMind Persistent Lightweight Model Cache
Saves extracted model metadata, inspection reports, behavioral reports, code audits,
and adaptive UI specs to `outputs/model_cache.json` keyed by file path + (size, mtime).
Prevents reloading heavy model weights into RAM/CPU once a model has been analyzed.
"""

import json
from pathlib import Path
import time

ROOT = Path(__file__).resolve().parent.parent
CACHE_FILE = ROOT / "outputs" / "model_cache.json"


def _file_signature(path: Path) -> dict:
    if path.is_file():
        st = path.stat()
        return {"size_bytes": int(st.st_size), "mtime_ns": int(st.st_mtime_ns)}
    # Directory (e.g., .mlpackage or SavedModel dir)
    files = [f for f in path.rglob("*") if f.is_file()]
    total_sz = sum(int(f.stat().st_size) for f in files)
    max_mt = max((int(f.stat().st_mtime_ns) for f in files), default=0)
    return {"size_bytes": total_sz, "mtime_ns": max_mt}


def _read_store() -> dict:
    if not CACHE_FILE.exists():
        return {"models": {}}
    try:
        data = json.loads(CACHE_FILE.read_text(encoding="utf-8"))
        if isinstance(data, dict) and isinstance(data.get("models"), dict):
            return data
    except Exception:
        pass
    return {"models": {}}


def _write_store(store: dict) -> None:
    CACHE_FILE.parent.mkdir(parents=True, exist_ok=True)
    CACHE_FILE.write_text(json.dumps(store, indent=2, default=str), encoding="utf-8")


def _make_json_safe(obj):
    """Strip or convert non-JSON-serializable values before caching."""
    return json.loads(json.dumps(obj, default=str))


def get_cached_analysis(path: str | Path) -> dict | None:
    """Return cached lightweight analysis if file exists and (size, mtime) match."""
    p = Path(path).resolve()
    if not p.exists():
        return None
    store = _read_store()
    entry = store["models"].get(p.name)
    if not entry:
        return None
    sig = _file_signature(p)
    if entry.get("path") == str(p) and entry.get("sig") == sig:
        cached = dict(entry["payload"])
        cached["from_cache"] = True
        return cached
    return None


def save_cached_analysis(path: str | Path, payload: dict) -> dict:
    """Persist lightweight analysis metadata (never raw model weights) to disk."""
    p = Path(path).resolve()
    store = _read_store()
    safe_payload = _make_json_safe(payload)
    # Remove large cleaned_script body from disk cache if huge, keep summary/audit
    if safe_payload.get("type") == "ipynb" and isinstance(safe_payload.get("data"), dict):
        safe_payload["data"].pop("cleaned_script", None)

    store["models"][p.name] = {
        "file": p.name,
        "path": str(p),
        "sig": _file_signature(p) if p.exists() else {},
        "cached_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "payload": safe_payload,
    }
    _write_store(store)
    return safe_payload


def list_cached_analyses() -> dict[str, dict]:
    """Return {filename: payload} for all cached models without loading any model files."""
    store = _read_store()
    out = {}
    for fname, entry in store.get("models", {}).items():
        payload = dict(entry.get("payload", {}))
        payload["from_cache"] = True
        payload["cached_at"] = entry.get("cached_at")
        out[fname] = payload
    return out


def remove_cached_analysis(filename_or_key: str) -> bool:
    """Remove a single model entry from the persistent cache by filename."""
    store = _read_store()
    models = store.get("models", {})
    if filename_or_key in models:
        del models[filename_or_key]
        _write_store(store)
        return True
    # Case-insensitive fallback
    for k in list(models.keys()):
        if k.lower() == filename_or_key.lower():
            del models[k]
            _write_store(store)
            return True
    return False


def clear_all_cached_analyses() -> int:
    store = _read_store()
    n = len(store.get("models", {}))
    _write_store({"models": {}})
    return n
