# -*- coding: utf-8 -*-
"""超分权重按需补齐：权重不进增量清单，缺了就从 release 附件下载。

为什么要单独一套：OpenI 的 raw 接口会把二进制当文本重编码（非法 UTF-8 字节
变成 &#65533;），所以 .pth / .bin 这类权重不能走增量更新，只能打整包，或者
像这里一样单独分发。整包 11GB 每加一个模型就要重打一次，这条路走不下去。

三条硬规矩（都是踩过的坑）：
1. 失败必须静默——没网、被墙、附件被删，都不能影响启动和已有档位；
2. 只补缺，不覆盖——本地已有且 sha256 一致就跳过，别每次启动重下 5MB；
3. 先写 .part、校验通过再改名——断电不会留下半个权重骗过界面自检。

清单 `weights_manifest.txt` 是纯文本，带 Ed25519 签名（与 update_manifest
同一把钥匙），验签失败一律不下载。
"""
from __future__ import annotations

import hashlib
import json
import os
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

APP_NAME = "FrameLift Studio"
DEFAULT_MANIFEST_URL = (
    "https://openi.pcl.ac.cn/api/v1/repos/dzx20081214/ai-superres-cloud"
    "/raw/weights_manifest.txt?ref=master"
)
MAX_MANIFEST_BYTES = 512 * 1024
MAX_FILE_BYTES = 128 * 1024 * 1024

_STATE = {"phase": "idle", "downloaded": [], "missing": [], "skipped": [],
          "error": "", "checked_at": 0.0}
_LOCK = threading.Lock()
_RUNNING = threading.Lock()


def status() -> dict:
    with _LOCK:
        return dict(_STATE)


def _set(**kw):
    with _LOCK:
        _STATE.update(kw)


def _sha256(path: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for b in iter(lambda: f.read(chunk), b""):
            h.update(b)
    return h.hexdigest()


def _safe_rel(rel: str) -> str:
    rel = str(rel or "").replace("\\", "/").strip().lstrip("/")
    parts = [p for p in rel.split("/") if p not in ("", ".")]
    if not rel or ":" in parts[0] or any(p == ".." for p in parts):
        raise ValueError("非法权重路径：%r" % (rel,))
    return "/".join(parts)


def _load_update_mod(app_dir: Path):
    """复用 update_sync.py 里的 Ed25519 验签与规范字节串，不重复实现密码学。"""
    import importlib.util
    p = Path(app_dir) / "update_sync.py"
    if not p.is_file():
        raise RuntimeError("缺少 update_sync.py，无法验签")
    spec = importlib.util.spec_from_file_location("fl_update_sync_for_weights", str(p))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)          # type: ignore[union-attr]
    return mod


def _get(url: str, timeout: int = 20, limit: int = MAX_MANIFEST_BYTES) -> bytes:
    u = urllib.parse.urlparse(url)
    if u.scheme not in ("https", "http"):
        raise ValueError("权重地址必须是 http/https")
    path = urllib.parse.quote(u.path, safe="/%:@!$&'()*+,;=-._~")
    url = urllib.parse.urlunsplit((u.scheme, u.netloc, path, u.query, u.fragment))
    req = urllib.request.Request(url, headers={
        "User-Agent": APP_NAME + "-Weights/1",
        "Accept": "*/*",
    })
    with urllib.request.urlopen(req, timeout=timeout) as r:
        data = r.read(limit + 1)
    if len(data) > limit:
        raise ValueError("响应体过大：%s" % url)
    return data


def fetch_manifest(app_dir: Path, url: str = "") -> dict:
    """拉清单并验签，返回已规范化的文件列表。任何异常都向上抛，由调用方吞掉。"""
    upd = _load_update_mod(app_dir)
    raw = _get(url or DEFAULT_MANIFEST_URL)
    data = json.loads(raw.decode("utf-8-sig", "replace"))
    if not isinstance(data, dict):
        raise ValueError("权重清单根节点必须是对象")
    sig_hex = str(data.get("signature") or "").strip()
    if not sig_hex:
        raise ValueError("权重清单缺少签名，拒绝下载")
    pub_hex = upd._effective_update_pubkey()
    if not pub_hex:
        raise ValueError("客户端未启用验签，拒绝下载权重")
    sig = bytes.fromhex(sig_hex)
    pub = bytes.fromhex(pub_hex)
    if not upd.ed25519_verify(pub, upd.canonical_manifest_bytes(data), sig):
        raise ValueError("权重清单签名无效：内容被改过或不是作者签发的")
    files = data.get("files") or []
    if not isinstance(files, list) or len(files) > 200:
        raise ValueError("权重清单 files 非法")
    out = []
    for f in files:
        if not isinstance(f, dict):
            raise ValueError("权重清单项必须是对象")
        rel = _safe_rel(str(f.get("path") or ""))
        sha = str(f.get("sha256") or "").lower()
        if len(sha) != 64 or any(c not in "0123456789abcdef" for c in sha):
            raise ValueError("%s 的 sha256 不合法" % rel)
        size = int(f.get("size") or 0)
        url_f = str(f.get("url") or "")
        if not url_f:
            raise ValueError("%s 缺少下载地址" % rel)
        out.append({"path": rel, "sha256": sha, "size": size, "url": url_f,
                    "note": str(f.get("note") or "")})
    return {"version": data.get("version"), "files": out}


def sync(app_dir, manifest_url: str = "", verbose: bool = False) -> dict:
    """比对本地权重并补齐缺失项。返回状态字典，永不抛异常。"""
    app_dir = Path(app_dir)
    if not _RUNNING.acquire(blocking=False):
        return status()
    try:
        _set(phase="checking", error="", downloaded=[], missing=[], skipped=[])
        try:
            man = fetch_manifest(app_dir, manifest_url)
        except Exception as ex:
            _set(phase="error", error=str(ex)[:300], checked_at=time.time())
            return status()
        done, missing, skipped = [], [], []
        for f in man["files"]:
            try:
                target = app_dir / Path(*f["path"].split("/"))
            except Exception:
                continue
            if target.is_file() and target.stat().st_size == f["size"] \
                    and _sha256(target) == f["sha256"]:
                skipped.append(f["path"])
                continue
            part = target.with_name(target.name + ".part")
            try:
                target.parent.mkdir(parents=True, exist_ok=True)
                existing = part.stat().st_size if part.is_file() else 0
                headers = {"User-Agent": APP_NAME + "-Weights/1"}
                if existing:
                    headers["Range"] = "bytes=%d-" % existing
                req = urllib.request.Request(f["url"], headers=headers)
                with urllib.request.urlopen(req, timeout=60) as r, part.open("ab" if existing else "wb") as fh:
                    if existing and getattr(r, "status", 200) != 206:
                        fh.seek(0)
                        fh.truncate()
                    for chunk in iter(lambda: r.read(1 << 20), b""):
                        fh.write(chunk)
                        if part.stat().st_size > MAX_FILE_BYTES:
                            raise ValueError("权重过大")
                if _sha256(part) != f["sha256"]:
                    part.unlink(missing_ok=True)
                    raise ValueError("sha256 校验失败")
                os.replace(part, target)
                done.append(f["path"])
                if verbose:
                    print("[weights] 已补齐", f["path"], flush=True)
            except Exception as ex:
                missing.append(f["path"])
                if verbose:
                    print("[weights] 跳过", f["path"], repr(ex)[:120], flush=True)
                try:
                    part.unlink(missing_ok=True)
                except Exception:
                    pass
        _set(phase="done" if not missing else ("partial" if done else "offline"),
             downloaded=done, missing=missing, skipped=skipped, checked_at=time.time())
        return status()
    finally:
        _RUNNING.release()


def warm_async(app_dir, delay: float = 5.0):
    """启动后延迟跑一次，别和引擎预热抢带宽。失败完全静默。"""
    def _run():
        try:
            st = sync(app_dir)
            if st.get("downloaded"):
                print("[weights] 启动补齐：" + ", ".join(st["downloaded"]), flush=True)
            elif st.get("error"):
                print("[weights] 未检查：%s" % st["error"], flush=True)
        except Exception as ex:                      # noqa: BLE001
            print("[weights] 异常（已忽略）：%r" % (ex,), flush=True)
    t = threading.Timer(max(1.0, float(delay)), _run)
    t.daemon = True
    t.start()
    return t


def main() -> int:
    import argparse
    ap = argparse.ArgumentParser(description="检查/补齐超分权重")
    ap.add_argument("--app", default="", help="包根目录（默认为本文件所在目录）")
    ap.add_argument("--manifest", default="", help="覆盖清单地址")
    ap.add_argument("--check", action="store_true", help="只检查不下载")
    a = ap.parse_args()
    root = Path(a.app).resolve() if a.app else Path(__file__).resolve().parent
    if a.check:
        try:
            man = fetch_manifest(root, a.manifest)
        except Exception as ex:
            print("清单不可用：", ex)
            return 2
        print("清单版本", man.get("version"), "共", len(man["files"]), "个权重")
        for f in man["files"]:
            t = root / Path(*f["path"].split("/"))
            ok = t.is_file() and t.stat().st_size == f["size"]
            print(("  [有] " if ok else "  [缺] ") + f["path"], f["size"], f["note"])
        return 0
    st = sync(root, a.manifest, verbose=True)
    print(json.dumps(st, ensure_ascii=False, indent=2))
    return 0 if not st.get("missing") else 1


if __name__ == "__main__":
    raise SystemExit(main())
