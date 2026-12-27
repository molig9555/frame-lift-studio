"""fl_graph —— 子图封装 + 节点依赖缓存。

2026-12-12 删除事故后按 ui_server.py 的调用契约重建，接口与原版一致：

    chain_key(src, params, stages=None) -> str        依赖链缓存键（20 位 hex）
    lookup(base, key) -> Path | None                  整链缓存查表
    store(base, key, path) -> bool                    整链缓存登记
    cache_stats(base) -> dict                         {"entries","mb","hits","keys"}
    cache_clear(base) -> int                          清空整链缓存，返回移除条数
    subgraph_save(base, name, cfg, note="") -> dict   存工艺（子图）
    subgraph_load(base, name) -> dict                 读工艺，不存在抛异常
    subgraph_list(base) -> list[{"name","note"}]
    subgraph_delete(base, name) -> bool

磁盘布局与旧版保持一致：
    <base>/cache/index.json              整链缓存键 -> 产物路径
    <base>/cache/dag/                    节点级缓存（由 fl_dag 使用）
    <base>/cache/interp/                 帧级缓存
    <base>/subgraphs/<名称>.json         工艺子图，含 name / note / created / cfg
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import threading
import time
from collections import deque
from pathlib import Path

PK = Path(__file__).resolve().parent

_HITS = {"n": 0}
_INDEX_LOCK = threading.RLock()


# --------------------------------------------------------------------------
# 基础工具
# --------------------------------------------------------------------------

def _cache_dir(base) -> Path:
    d = Path(base) / "cache"
    d.mkdir(parents=True, exist_ok=True)
    return d


def _sub_dir(base) -> Path:
    d = Path(base) / "subgraphs"
    d.mkdir(parents=True, exist_ok=True)
    return d


def _index_path(base) -> Path:
    return _cache_dir(base) / "index.json"


def _load_index(base) -> dict:
    p = _index_path(base)
    try:
        with open(p, "r", encoding="utf-8") as f:
            v = json.load(f)
        return v if isinstance(v, dict) else {}
    except Exception:
        return {}


def _save_index(base, idx) -> None:
    p = _index_path(base)
    tmp = p.with_suffix(".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(idx, f, ensure_ascii=False)
    os.replace(tmp, p)


def _src_fingerprint(src) -> dict:
    """素材指纹：路径、大小和纳秒级修改时间，不读取长视频内容。"""
    p = Path(src)
    try:
        st = p.stat()
    except OSError:
        return {"k": "none", "p": str(p.resolve())}
    path_key = str(p.resolve())
    if p.is_dir():
        n = 0
        total = 0
        newest_ns = 0
        for f in p.rglob("*"):
            try:
                s = f.stat()
            except OSError:
                continue
            if f.is_file():
                n += 1
                total += s.st_size
                newest_ns = max(newest_ns, s.st_mtime_ns)
        return {"k": "dir", "p": path_key, "n": n, "b": total,
                "t_ns": newest_ns}
    return {"k": "file", "p": path_key, "n": 1, "b": st.st_size,
            "t_ns": st.st_mtime_ns}


# --------------------------------------------------------------------------
# 依赖链缓存键
# --------------------------------------------------------------------------

def chain_key(src, params=None, stages=None) -> str:
    """把素材指纹 + 参数 + 已走过的阶段压成一个稳定键。

    参数里出现集合、路径之类不可直接序列化的值时一律转成字符串，
    保证同一份配置永远得到同一个键。
    """
    payload = {
        "src": _src_fingerprint(src),
        "p": params or {},
        "s": list(stages or []),
    }
    raw = json.dumps(payload, sort_keys=True, ensure_ascii=False,
                     default=str).encode("utf-8")
    return hashlib.sha1(raw).hexdigest()[:20]


# --------------------------------------------------------------------------
# 整链缓存
# --------------------------------------------------------------------------

def lookup(base, key):
    """命中就返回上次的产物路径，否则 None。产物被手工删掉时自动摘除记录。"""
    if not key:
        return None
    with _INDEX_LOCK:
        idx = _load_index(base)
        rec = idx.get(str(key))
        if not isinstance(rec, dict):
            return None
        raw = rec.get("path")
        if not raw:
            return None
        p = Path(raw)
        if p.exists():
            _HITS["n"] += 1
            return p
        idx.pop(str(key), None)
        try:
            _save_index(base, idx)
        except Exception:
            pass
        return None


def store(base, key, path) -> bool:
    """登记一次成功产出，供下次 lookup 命中。"""
    if not key:
        return False
    p = Path(path)
    if not p.exists():
        return False
    try:
        size = p.stat().st_size
    except OSError:
        size = 0
    with _INDEX_LOCK:
        idx = _load_index(base)
        idx[str(key)] = {
            "path": str(p),
            "bytes": int(size),
            "at": time.strftime("%Y-%m-%d %H:%M:%S"),
        }
        _save_index(base, idx)
    return True


def cache_stats(base) -> dict:
    idx = _load_index(base)
    live = 0
    total = 0
    for rec in idx.values():
        if not isinstance(rec, dict):
            continue
        try:
            p = Path(rec.get("path") or "")
            if p.exists():
                live += 1
                total += p.stat().st_size
        except OSError:
            continue
    return {
        "entries": live,
        "mb": round(total / 1048576.0, 1),
        "hits": _HITS["n"],
        "keys": len(idx),
    }


def cache_clear(base) -> int:
    """清空整链缓存与节点/帧缓存目录，返回被移除的整链条数。"""
    with _INDEX_LOCK:
        idx = _load_index(base)
        n = len(idx)
        try:
            _save_index(base, {})
        except Exception:
            pass
        d = _cache_dir(base)
        for sub in ("dag", "interp"):
            t = d / sub
            if t.exists():
                shutil.rmtree(t, ignore_errors=True)
        _HITS["n"] = 0
    return n


# --------------------------------------------------------------------------
# 工艺子图
# --------------------------------------------------------------------------

_BAD_CHARS = '\\/:*?"<>|\r\n\t'


def _safe_name(name) -> str:
    s = "".join(ch for ch in str(name or "") if ch not in _BAD_CHARS).strip()
    return s[:60]


def subgraph_save(base, name, cfg, note="") -> dict:
    nm = _safe_name(name)
    if not nm:
        raise ValueError("子图名称不能为空")
    rec = {
        "name": nm,
        "note": str(note or ""),
        "created": time.strftime("%Y-%m-%d %H:%M:%S"),
        "cfg": dict(cfg or {}),
    }
    p = _sub_dir(base) / (nm + ".json")
    tmp = p.with_suffix(".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(rec, f, ensure_ascii=False, indent=1)
    os.replace(tmp, p)
    return rec


def subgraph_load(base, name) -> dict:
    nm = _safe_name(name)
    p = _sub_dir(base) / (nm + ".json")
    if not p.exists():
        raise FileNotFoundError("没有这个子图：" + str(name))
    with open(p, "r", encoding="utf-8") as f:
        rec = json.load(f)
    rec.setdefault("name", nm)
    rec.setdefault("cfg", {})
    rec.setdefault("note", "")
    return rec


def subgraph_list(base) -> list:
    out = []
    d = _sub_dir(base)
    for p in sorted(d.glob("*.json")):
        try:
            with open(p, "r", encoding="utf-8") as f:
                rec = json.load(f)
            out.append({"name": rec.get("name") or p.stem,
                        "note": rec.get("note") or ""})
        except Exception:
            out.append({"name": p.stem, "note": ""})
    return out


def subgraph_delete(base, name) -> bool:
    nm = _safe_name(name)
    p = _sub_dir(base) / (nm + ".json")
    if not p.exists():
        return False
    try:
        p.unlink()
        return True
    except OSError:
        return False
