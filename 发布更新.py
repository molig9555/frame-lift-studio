#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""FrameLift Studio 发布端：生成 update_manifest.json，并可上传到 OpenI。

用法（只生成清单）：
    python 发布更新.py --version 3.0.30

用法（生成并上传到 OpenI 仓库）：
    set OPENI_TOKEN=你的令牌
    python 发布更新.py --version 3.0.30 --upload

说明：
  · 默认只把根目录代码、脚本、教程、版本文件和小工具纳入增量清单；
  · 模型、torch_interp、webui_work、用户配置不会进入增量清单；
  · 整包更新请用 --full 指定 zip/7z，或用 --full-url 指向外部下载地址；
  · 发布端只写 update_manifest.json，客户端检查到时才会展示公告并下载。
"""
from __future__ import annotations

import argparse
import base64
import hashlib
import json
import os
import re
import sys
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

OWNER = "dzx20081214"
REPO = "ai-superres-cloud"
BRANCH = "master"
API = "https://openi.pcl.ac.cn/api/v1/repos/%s/%s/contents/%s"

# 不进更新包的目录/文件
EXCLUDE_DIRS = {
    "torch_interp", "rife", "本地开源出图", "ffmpeg", "esrgan",
    "webui_work", ".update", ".git", "__pycache__", "models", "output", "outputs",
    "build", "dist", "node_modules", ".venv", "venv",
}
EXCLUDE_FILES = {
    "update_manifest.json", "update_config.json", "openi_signin.json",
    "ai_gen_config.json", "cloud_tasks.json",
}
INCLUDE_ROOT_SUFFIX = {".py", ".bat", ".md", ".json", ".html", ".txt"}
# OpenI 的 raw 文本接口会把二进制中的非法 UTF-8 字节替换成 &#65533;，
# 直接分发 exe 会损坏文件。7zr.exe 始终由完整包提供，不进入联网增量清单。
INCLUDE_TOOLS = set()
# 个别目录整体不进清单，但里面几个小文件必须随更新下发（抠像服务与点选分割）。
# 以前只能手改清单，容易漏；白名单也挡掉这些目录里的 *_backup* 备份。
INCLUDE_SUBDIRS = {
    "本地开源出图": {"matanyone2_matte.py", "matte_config.json",
                    "matte_server.py", "sam_point.py", "start_services.py",
                    # 权重加载的安全模式修复（torch.load weights_only=True）在这个文件里。
                    # 不列进来的话，这条修复只能等下一次整包才能到用户机器上。
                    "matanyone2_runtime/matanyone2/utils/get_default_model.py"},
    # 通用轻量超分档（torch 通道）：垫片 + 推理脚本都是纯文本，可以走 raw 清单。
    # 权重 realesr-general-x4v3.pth 是二进制，OpenI raw 会按文本重编码搞坏，
    # 所以只随整包走，不进增量清单——界面会自动检测权重在不在，不在就不显示这一档。
    "esrgan": {"torch_sr.cmd"},
    # 时序降噪由服务侧脚本实现；不在白名单中时旧安装无法收到功能依赖。
    "torch_interp": {"engine/torch_sr.py", "engine/temporal_denoise.py"},
}


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for b in iter(lambda: f.read(4 * 1024 * 1024), b""):
            h.update(b)
    return h.hexdigest()


def dist_name(rel: str) -> str:
    """远端分发名：避免 OpenI raw 给 JSON/Markdown 自动加 BOM。

    客户端仍按清单里的 path 保存为 version.json / *.md，但下载地址使用
    同内容的 .txt，SHA256 和大小才能与本地清单完全一致。
    """
    if rel == "version.json":
        return "version.txt"
    if rel.lower().endswith(".md"):
        return rel[:-3] + ".txt"
    return rel


def rel_url(base: str, rel: str) -> str:
    return base.rstrip("/") + "/" + urllib.parse.quote(rel.replace("\\", "/"), safe="/")


def candidate_files(root: Path) -> list[Path]:
    out = []
    for p in root.iterdir():
        if not p.is_file():
            continue
        if p.name in EXCLUDE_FILES:
            continue
        if re.search(r"_backup", p.name, re.I):
            continue
        if p.suffix.lower() in INCLUDE_ROOT_SUFFIX:
            out.append(p)
    tools = root / "tools"
    if tools.is_dir():
        for name in INCLUDE_TOOLS:
            p = tools / name
            if p.is_file():
                out.append(p)
    for dname, names in INCLUDE_SUBDIRS.items():
        d = root / dname
        if not d.is_dir():
            continue
        for name in names:
            p = d / name
            if p.is_file() and not re.search(r"_backup", p.name, re.I):
                out.append(p)
    # 教程目录：只收文本类小文件，避免误带视频/模型
    for dname in ("教程", "docs", "tutorials"):
        d = root / dname
        if not d.is_dir():
            continue
        for p in d.rglob("*"):
            # 与根目录同一套排除规则：这里以前只看后缀，
            # 于是 教程/openi_signin.json 之类的私有配置会被当作教程一起发布。
            if p.is_symlink() or not p.is_file():
                continue
            if p.name in EXCLUDE_FILES:
                continue
            if p.suffix.lower() in (".md", ".txt", ".html", ".json", ".bat", ".py"):
                if p.stat().st_size <= 8 * 1024 * 1024:
                    out.append(p)
    return sorted(set(out), key=lambda x: str(x).lower())


def _under_root(root: Path, value: str, label: str) -> Path:
    """发布端只允许读工具目录内的文件。

    公告/说明文件的全文会被写进公开清单；以前 --notes-file 接受任意路径，
    误填一个凭据文件就等于把它发布出去。
    """
    p = Path(value)
    p = (root / p).resolve() if not p.is_absolute() else p.resolve()
    try:
        p.relative_to(root)
    except ValueError:
        raise SystemExit("%s 必须位于工具目录内：%s" % (label, p))
    return p


def load_prev(root: Path) -> dict:
    # 上次“成功发布”的清单状态，和本地待发布清单分开存放。
    # 这样上传失败时，下一次不会因为 update_manifest 已被改写而误判成“没有变化”。
    state = root / ".update" / "published_manifest.json"
    if state.is_file():
        try:
            return json.loads(state.read_text(encoding="utf-8"))
        except Exception:
            pass
    p = root / "update_manifest.json"
    if p.is_file():
        try:
            return json.loads(p.read_text(encoding="utf-8"))
        except Exception:
            return {}
    return {}


def api_call(method: str, url: str, token: str, body: dict | None = None):
    data = json.dumps(body).encode("utf-8") if body is not None else None
    req = urllib.request.Request(url, data=data, method=method, headers={
        "Authorization": "token " + token,
        "Content-Type": "application/json",
        "Accept": "application/json",
        "User-Agent": "FrameLift-Studio-Publisher",
    })
    with urllib.request.urlopen(req, timeout=180) as r:
        raw = r.read().decode("utf-8", "replace")
    return json.loads(raw or "{}")


def upload_file(token: str, repo_path: str, data: bytes, message: str):
    api = API % (OWNER, REPO, urllib.parse.quote(repo_path, safe="/"))
    sha = ""
    try:
        old = api_call("GET", api, token)
        sha = (old or {}).get("sha") or ""
    except Exception:
        sha = ""
    body = {"content": base64.b64encode(data).decode("ascii"),
            "message": message, "branch": BRANCH}
    if sha:
        body["sha"] = sha
        return api_call("PUT", api, token, body)
    return api_call("POST", api, token, body)


def fetch_bytes(url: str, attempts: int = 3) -> bytes:
    last = None
    for _ in range(attempts):
        try:
            req = urllib.request.Request(url, headers={
                "User-Agent": "FrameLift-Studio-Publisher",
                "Accept": "*/*",
            })
            with urllib.request.urlopen(req, timeout=60) as r:
                return r.read()
        except Exception as e:
            last = e
    raise RuntimeError(str(last))


def verify_remote(url: str, expected: bytes, label: str) -> None:
    got = fetch_bytes(url)
    if len(got) != len(expected):
        raise RuntimeError(f"{label} 大小不符：本地 {len(expected)}，远端 {len(got)}")
    if hashlib.sha256(got).hexdigest() != hashlib.sha256(expected).hexdigest():
        raise RuntimeError(f"{label} SHA256 不一致，远端文件可能被转码或损坏")
    print(f"  [verify] {label} OK")


def _sign_manifest(manifest: dict, key_path: str) -> dict:
    """用 tools/签名更新清单.py 里的实现给清单加 Ed25519 签名。

    私钥只在本机使用；客户端只内置公钥。公钥为空时客户端不验签（旧行为），
    填上之后所有清单都必须签名。
    """
    import importlib.util
    tool = Path(__file__).resolve().parent / "tools" / "签名更新清单.py"
    if not tool.is_file():
        raise SystemExit("找不到签名工具：%s" % tool)
    spec = importlib.util.spec_from_file_location("fl_sign_tool", str(tool))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    key = Path(key_path).expanduser()
    if not key.is_file():
        raise SystemExit("签名私钥不存在：%s" % key)
    try:
        key.resolve().relative_to(Path(__file__).resolve().parent)
    except ValueError:
        pass                      # 在发布目录之外，正常
    else:
        raise SystemExit("签名私钥不能放在发布目录里（会被打包/上传）：%s" % key)
    seed = mod.read_key(key)
    signed = mod.sign_manifest(manifest, seed)
    ok, msg = mod.verify_manifest(signed, mod.public_key(seed))
    if not ok:
        raise SystemExit("签名自检失败（不该发生）：%s" % msg)
    print("清单已签名：Ed25519 · 公钥 %s…" % mod.public_key(seed).hex()[:16])
    return signed


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=str(Path(__file__).resolve().parent))
    ap.add_argument("--version", required=True)
    ap.add_argument("--channel", default="stable")
    ap.add_argument("--title", default="")
    ap.add_argument("--notes", default="")
    ap.add_argument("--notes-file", default="")
    ap.add_argument("--announcement-file", default="更新公告.md")
    ap.add_argument("--base-url", default="")
    ap.add_argument("--upload", action="store_true")
    ap.add_argument("--token", default="")
    ap.add_argument("--full", default="", help="zip/7z 整包路径；用于计算 hash/size")
    ap.add_argument("--full-url", default="", help="整包外部下载地址")
    ap.add_argument("--full-format", default="")
    ap.add_argument("--manifest-only", action="store_true")
    ap.add_argument("--force-all", action="store_true", help="即使文件未变化也全部列入清单")
    ap.add_argument("--upload-all", action="store_true", help="忽略差异，强制上传清单内全部文件")
    ap.add_argument("--no-verify-remote", action="store_true", help="上传后不重新下载校验远端文件")
    ap.add_argument("--sign-key", default="",
                    help="更新清单签名私钥文件（见 tools\\签名更新清单.py）；不给则不签名")
    args = ap.parse_args()

    root = Path(args.root).resolve()
    version = re.sub(r"[^0-9A-Za-z._-]", "", args.version)[:40]
    if not re.match(r"^[0-9]", version):
        print("版本号必须以数字开头")
        return 2
    vp = root / "version.json"
    local_ver = ""
    try:
        local_ver = str(json.loads(vp.read_text(encoding="utf-8")).get("version") or "")
    except Exception:
        pass
    if local_ver and local_ver != version:
        print(f"注意：version.json 是 {local_ver}，清单写 {version}。发布前请保持一致。")

    base = args.base_url.strip()
    if not base:
        base = f"https://openi.pcl.ac.cn/api/v1/repos/{OWNER}/{REPO}/raw/dist/{version}"
    notes = args.notes
    if args.notes_file:
        notes = _under_root(root, args.notes_file, "--notes-file").read_text(encoding="utf-8")
    ann_body = notes
    if args.announcement_file:
        ann_path = _under_root(root, args.announcement_file, "--announcement-file")
        if ann_path.is_file():
            ann_body = ann_path.read_text(encoding="utf-8")
    title = args.title or f"FrameLift Studio {version} 更新公告"

    prev = load_prev(root)
    prev_files = {str(f.get("path")): f for f in (prev.get("files") or []) if isinstance(f, dict)}
    files = []
    changed_files = []
    skipped = 0
    for p in candidate_files(root):
        rel = p.relative_to(root).as_posix()
        digest = sha256(p)
        size = p.stat().st_size
        old = prev_files.get(rel)
        unchanged = bool(old and str(old.get("sha256") or "") == digest
                         and int(old.get("size") or -1) == size)
        if unchanged:
            skipped += 1
        else:
            changed_files.append(rel)
        # 清单始终列全当前版本的代码/教程文件：
        # 客户端会用本地 hash 对比，只下载真正变化的文件；
        # 但 3.0.29 这种跨版本用户也能一次补齐 3.0.30 的全部改动。
        files.append({
            "path": rel,
            # OpenI 的 raw JSON 接口会给 .json 响应加 UTF-8 BOM，旧客户端
            # 用 utf-8 解析 version.json 会失败；用同名内容的 .txt 地址分发，
            # 客户端仍保存为 version.json，所有版本都能正常读取。
            "url": rel_url(base, dist_name(rel)),
            "sha256": digest,
            "size": size,
            "mode": "replace",
        })

    full = None
    if args.full or args.full_url:
        full_path = Path(args.full).resolve() if args.full else None
        if full_path and not full_path.is_file():
            print(f"整包不存在：{full_path}")
            return 2
        fname = full_path.name if full_path else Path(urllib.parse.urlparse(args.full_url).path).name
        fmt = (args.full_format or Path(fname).suffix.lstrip(".")).lower()
        full = {
            "url": args.full_url.strip() or rel_url(base, fname),
            "sha256": sha256(full_path) if full_path else str(prev.get("full", {}).get("sha256") or ""),
            "size": full_path.stat().st_size if full_path else int(prev.get("full", {}).get("size") or 0),
            "format": fmt,
        }
        if not full["sha256"]:
            print("整包缺少 sha256：请用 --full 计算，或在上一版清单中保留")
            return 2

    manifest = {
        "schema": 1,
        "app": "FrameLift Studio",
        "version": version,
        "channel": args.channel,
        "published_at": __import__("datetime").datetime.now().strftime("%Y-%m-%d"),
        "title": title,
        "notes": notes,
        "announcement": {
            "id": f"v{version}",
            "title": title,
            "level": "info",
            "body": ann_body,
        },
        "files": files,
        "full": full,
    }
    out = root / "update_manifest.json"
    if args.sign_key:
        manifest = _sign_manifest(manifest, args.sign_key)
    text = json.dumps(manifest, ensure_ascii=False, indent=2) + "\n"
    out.write_text(text, encoding="utf-8")
    print(f"清单已写入：{out}")
    print(f"版本：{version}  文件：{len(files)} 个（未变化 {skipped} 个）"
          + (f"  整包：{full['format']} {full['size']} 字节" if full else "  无整包"))
    if args.manifest_only:
        return 0

    if args.upload:
        token = args.token.strip() or os.environ.get("OPENI_TOKEN", "").strip()
        if not token:
            print("未提供 OPENI_TOKEN / --token，清单未上传。")
            return 3
        version_changed = str(prev.get("version") or "") != version
        target = files if (args.upload_all or version_changed) else [f for f in files if f["path"] in changed_files]
        if version_changed:
            print(f"版本从 {prev.get('version') or '无'} 变为 {version}，新目录需上传全部文件")
        print(f"待上传 {len(target)} 个文件"
              + ("（--upload-all 强制全量）" if args.upload_all else
                 "；未变化文件跳过" if not version_changed else ""))
        uploaded = []
        for i, f in enumerate(target, 1):
            src = root / Path(*f["path"].split("/"))
            repo_path = f"dist/{version}/{dist_name(f['path'])}"
            print(f"[{i}/{len(target)}] {f['path']} ({f['size']} 字节)")
            payload = src.read_bytes()
            upload_file(token, repo_path, payload, f"update {version}: {f['path']}")
            uploaded.append((f, payload))
        if uploaded and not args.no_verify_remote:
            print("回读校验远端文件 …")
            try:
                for f, payload in uploaded:
                    verify_remote(f["url"], payload, f["path"])
            except Exception as e:
                print(f"远端校验失败：{e}")
                print("清单未更新；请检查 OpenI raw 是否把文件转码，或改用 --no-verify-remote 跳过。")
                return 4
        if full and args.full and Path(args.full).is_file():
            size = Path(args.full).stat().st_size
            if size > 120 * 1024 * 1024:
                print(f"整包 {size} 字节超过 120MB，已跳过上传；请用 --full-url 指向外部下载地址。")
            else:
                fname = Path(args.full).name
                print(f"上传整包 {fname} …")
                upload_file(token, f"dist/{version}/{fname}", Path(args.full).read_bytes(),
                            f"update {version}: full package")
        print("上传 update_manifest.json …")
        upload_file(token, "update_manifest.json", text.encode("utf-8"),
                    f"release {version}")
        state = root / ".update" / "published_manifest.json"
        try:
            state.parent.mkdir(parents=True, exist_ok=True)
            state.write_text(text, encoding="utf-8")
        except Exception as e:
            print(f"发布状态写入失败（不影响本次发布）：{e}")
        print("发布完成。")
    else:
        print("未加 --upload：只生成本地清单，未上传。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
