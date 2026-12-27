#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""FrameLift Studio 联网更新/同步模块（仅标准库）。

设计目标：
  · 客户端只认一个 update_manifest.json；
  · 公告和版本检查不依赖更新包大小，先展示公告，再由用户决定更新；
  · 支持两种更新方式：
      1) files 增量更新：只下载有变化的文件（代码、教程、脚本、exe 等）；
      2) full 整包更新：下载 zip/7z 后解压到暂存目录。
  · 下载/校验/解压阶段不覆盖正在运行的文件；点“立即重启更新”后由批处理
    等主进程退出，再用 robocopy 覆盖并重启启动器。
  · 更新配置、用户数据、运行产物不会被更新包覆盖。

清单示例见同目录 update_manifest.example.json。
"""
from __future__ import annotations

import base64
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import zipfile
from pathlib import Path
from typing import Any, Callable

APP_NAME = "FrameLift Studio"
DEFAULT_MANIFEST_URL = (
    "https://openi.pcl.ac.cn/api/v1/repos/dzx20081214/ai-superres-cloud/"
    "raw/update_manifest.json?ref=master"
)

# --------------------------------------------------------------------------- #
# 更新清单签名公钥（Ed25519，64 位十六进制）。
#
# 留空 = 暂不启用验签（保持旧行为）。填上后，所有清单都必须带合法 signature，
# 否则一律拒绝——这样即使更新仓库被攻破，也无法给客户端推送任意代码。
#
# 生成方法见 tools\签名更新清单.py --gen-key；把生成的公钥贴到这里即可。
# 私钥只保存在作者侧，永不进包。
# --------------------------------------------------------------------------- #
UPDATE_PUBKEY_HEX = "20b120573e7f889030bde6a69d3665cfec0d3dce0af98edbf6b6575d7e6711ab"


def _effective_update_pubkey() -> str:
    """优先用环境变量注入公钥，便于在不改源码/不重新打包的情况下启用验签。"""
    env = str(os.environ.get("UPDATE_PUBKEY_HEX") or "").strip()
    return env or str(UPDATE_PUBKEY_HEX or "").strip()


MAX_MANIFEST_BYTES = 2 * 1024 * 1024
DOWNLOAD_RETRIES = 3
DOWNLOAD_TIMEOUT = 75
PROTECTED_TOP = {
    "webui_work", ".update", "update_backups", "update_config.json",
    "openi_signin.json", "ai_gen_config.json",
}
PROTECTED_DIR_NAMES = {"webui_work", ".update", "update_backups", ".git"}

# --------------------------------------------------------------------------- #
# 已从本版本剥离的 AI 助手 / 本地出图 / 词库 / 反推模块。
# 远端清单若仍列着这些路径，本地一律不下载、不回填，避免增量更新把已经删掉
# 的功能拉回来；核心超分补帧 / 抠图 / 媒体工具 / 云端渲染不受影响。
# --------------------------------------------------------------------------- #
STRIPPED_FILES = {
    "ai-assistant.html",
    "FrameLift云端生图配置教程.html",
    "本地开源出图/bridge_server.py",
    "本地开源出图/prompt_lib/chars_app.json",
    "本地开源出图/prompt_lib/chars_extra.json",
    "本地开源出图/prompt_lib/index.html",
    "本地开源出图/prompt_lib/styles.json",
    "本地开源出图/prompt_lib/tags_cn.json",
    "本地开源出图/下载反推模型.bat",
    "本地开源出图/使用说明.md",
}
STRIPPED_PREFIXES = (
    "本地开源出图/prompt_lib/",
    "本地开源出图/_复杂提示词出图/",
    "本地开源出图/models/wd14/",
    "ComfyUI_stable/",
)


def _is_stripped(rel: str) -> bool:
    rel = (rel or "").replace("\\", "/").strip("/")
    if rel in STRIPPED_FILES:
        return True
    return any(rel.startswith(p) for p in STRIPPED_PREFIXES)

INSTALLER_SOURCE = r'''
import json
import os
import shutil
import subprocess
import sys
import time
import traceback
from pathlib import Path


def append(log_path: Path, text: str):
    try:
        log_path.parent.mkdir(parents=True, exist_ok=True)
        with log_path.open("a", encoding="utf-8") as f:
            f.write(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {text}\n")
    except Exception:
        pass


def wait_pid(pid: int):
    if not pid:
        return
    try:
        import ctypes
        k32 = ctypes.windll.kernel32
        h = k32.OpenProcess(0x00100000, False, int(pid))
        if h:
            k32.WaitForSingleObject(h, 5000)
            k32.CloseHandle(h)
            return
    except Exception:
        pass
    time.sleep(6)


def copy_file(src: Path, dst: Path):
    last = None
    for i in range(8):
        try:
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dst)
            return
        except Exception as e:
            last = e
            time.sleep(1)
    raise last or RuntimeError(f"copy failed: {src}")


def move_file(src: Path, dst: Path):
    """优先同卷原子移动；失败时退化为复制后删除源文件。

    安装阶段移动旧文件到备份、移动新文件到程序目录，避免“备份一份 +
    暂存一份 + 新文件一份”的三份峰值。
    """
    last = None
    for i in range(8):
        try:
            dst.parent.mkdir(parents=True, exist_ok=True)
            os.replace(src, dst)
            return
        except Exception as e:
            last = e
            time.sleep(1)
    try:
        copy_file(src, dst)
        src.unlink(missing_ok=True)
    except Exception:
        raise last or RuntimeError(f"move failed: {src}")


def install_delta(app: Path, src: Path, bak: Path, changed, log_path: Path):
    """逐文件安装：旧文件移到备份，新文件移入程序目录。

    下载阶段已经直接写 staging，安装时不再复制整份 staging，因此大文件
    更新时峰值约为一份变化文件，而不是两份。
    """
    moved = []
    installed = []
    try:
        for rel in changed:
            rel = str(rel).replace("\\", "/").strip().lstrip("/")
            sp = src / Path(*rel.split("/"))
            ap = app / Path(*rel.split("/"))
            bp = bak / Path(*rel.split("/"))
            if not sp.is_file():
                raise RuntimeError(f"staged file missing: {rel}")
            if ap.is_file():
                move_file(ap, bp)
                moved.append(rel)
            move_file(sp, ap)
            installed.append(rel)
        append(log_path, f"delta install ok: {len(installed)} files")
    except Exception:
        append(log_path, "delta install failed, rollback")
        # 先撤销已经落盘的新文件，再把旧文件移回原位。
        for rel in reversed(installed):
            ap = app / Path(*rel.split("/"))
            bp = bak / Path(*rel.split("/"))
            try:
                if ap.is_file():
                    ap.unlink()
            except Exception:
                pass
            try:
                if bp.is_file():
                    move_file(bp, ap)
            except Exception:
                pass
        for rel in reversed(moved):
            if rel in installed:
                continue
            ap = app / Path(*rel.split("/"))
            bp = bak / Path(*rel.split("/"))
            try:
                if bp.is_file():
                    move_file(bp, ap)
            except Exception:
                pass
        raise


def robocopy(src: Path, dst: Path, log_path: Path):
    exe = Path(os.environ.get("SystemRoot", r"C:\Windows")) / "System32" / "robocopy.exe"
    args = [str(exe), str(src), str(dst), "/E", "/R:2", "/W:2", "/MT:8",
            "/NFL", "/NDL", "/NJH", "/NJS"]
    for d in ("webui_work", ".update", "update_backups"):
        args += ["/XD", str(dst / d)]
    # 已剥离的 AI 助手 / 本地出图 / 词库 / 反推模块：整包落地也不回填
    for d in ("ComfyUI_stable",
              r"本地开源出图\prompt_lib",
              r"本地开源出图\_复杂提示词出图",
              r"本地开源出图\models\wd14"):
        args += ["/XD", str(dst / d)]
    for f in ("update_config.json", "openi_signin.json", "ai_gen_config.json",
              "ai-assistant.html", "FrameLift云端生图配置教程.html",
              "bridge_server.py", "下载反推模型.bat"):
        args += ["/XF", str(dst / f)]
    r = subprocess.run(args, capture_output=True, text=True, encoding="utf-8",
                       errors="replace")
    append(log_path, f"robocopy rc={r.returncode}\n{(r.stdout or '')[-1200:]}\n{(r.stderr or '')[-1200:]}")
    if r.returncode >= 8:
        raise RuntimeError(f"robocopy failed: {r.returncode}")


def full_package_files(src: Path):
    """List files robocopy may install, preserving its protected path exclusions."""
    excluded_dirs = {
        "webui_work", ".update", "update_backups", "comfyui_stable",
        "prompt_lib", "_复杂提示词出图", "wd14",
    }
    excluded_files = {
        "update_config.json", "openi_signin.json", "ai_gen_config.json",
        "ai-assistant.html", "framelift云端生图配置教程.html",
        "bridge_server.py", "下载反推模型.bat",
    }
    nested_excluded = (
        ("本地开源出图", "prompt_lib"),
        ("本地开源出图", "_复杂提示词出图"),
        ("本地开源出图", "models", "wd14"),
    )
    for path in src.rglob("*"):
        if not path.is_file():
            continue
        if path.is_symlink():
            raise RuntimeError(f"symlink in full update package: {path}")
        rel = path.relative_to(src).as_posix()
        parts = tuple(p.lower() for p in rel.split("/"))
        if not parts or parts[0] in excluded_dirs:
            continue
        if parts[-1] in excluded_files:
            continue
        if any(parts[:len(prefix)] == tuple(p.lower() for p in prefix)
               for prefix in nested_excluded):
            continue
        yield rel


def backup_full_targets(src: Path, app: Path, bak: Path, log_path: Path):
    """Back up overwritten files and record newly created paths for rollback.

    A full package usually has an empty manifest `changed` list, so backing up
    only that list left robocopy unable to roll back a partial full install.
    """
    files = list(full_package_files(src))
    new_files = []
    backup_bytes = 0
    for rel in files:
        target = app / Path(*rel.split("/"))
        if target.is_file():
            backup_bytes += target.stat().st_size
        elif target.exists():
            raise RuntimeError(f"update file conflicts with directory: {rel}")
        else:
            new_files.append(rel)
    free = shutil.disk_usage(app).free
    reserve = 64 * 1024 * 1024
    if free < backup_bytes + reserve:
        raise RuntimeError(
            f"not enough disk space for rollback backup: need about "
            f"{(backup_bytes + reserve) / 1024 ** 2:.0f} MB, "
            f"available {(free) / 1024 ** 2:.0f} MB")
    for rel in files:
        target = app / Path(*rel.split("/"))
        if target.is_file():
            copy_file(target, bak / Path(*rel.split("/")))
    append(log_path, f"full rollback backup ready: {len(files) - len(new_files)} existing files")
    return new_files


def launch(plan: dict, log_path: Path):
    launcher = str(plan.get("launcher") or "")
    if not launcher:
        append(log_path, "no launcher found")
        return
    try:
        # startfile 走 Windows Shell，能正确处理中文路径和 .bat
        os.startfile(launcher)
        append(log_path, f"launcher started: {launcher}")
    except Exception as e:
        append(log_path, f"launcher start failed: {e}")
        try:
            subprocess.Popen([launcher], cwd=str(plan.get("app") or None),
                             creationflags=0x00000008 | 0x00000200)
        except Exception:
            pass


def main() -> int:
    plan_path = Path(sys.argv[1])
    plan = json.loads(plan_path.read_text(encoding="utf-8"))
    app = Path(plan["app"])
    src = Path(plan["src"])
    bak = Path(plan["backup"])
    log_path = Path(plan["log"])
    append(log_path, "installer start")
    mode = str(plan.get("mode") or "full")
    full_new_files = []
    try:
        wait_pid(int(plan.get("pid") or 0))
        if mode == "delta":
            append(log_path, "delta install (move)")
            install_delta(app, src, bak, plan.get("changed") or [], log_path)
        else:
            append(log_path, "backup full-package targets")
            full_new_files = backup_full_targets(src, app, bak, log_path)
            append(log_path, "copy update files")
            robocopy(src, app, log_path)
        vpath = app / "version.json"
        if not vpath.is_file():
            raise RuntimeError("version.json missing after copy")
        actual = str(json.loads(vpath.read_text(encoding="utf-8")).get("version") or "")
        if actual != str(plan.get("version") or ""):
            raise RuntimeError(f"version mismatch: {actual} != {plan.get('version')}")
        append(log_path, "update ok")
        try:
            if plan.get("stage"):
                shutil.rmtree(Path(plan["stage"]), ignore_errors=True)
            if plan.get("archive"):
                Path(plan["archive"]).unlink(missing_ok=True)
        except Exception:
            pass
        launch(plan, log_path)
        return 0
    except Exception:
        append(log_path, "update failed, rollback:\n" + traceback.format_exc())
        try:
            for rel in reversed(full_new_files):
                try:
                    path = app / Path(*str(rel).replace("\\", "/").split("/"))
                    if path.is_file():
                        path.unlink()
                except Exception:
                    pass
            for f in bak.rglob("*"):
                if f.is_file():
                    copy_file(f, app / f.relative_to(bak))
            append(log_path, "rollback done")
        except Exception:
            append(log_path, "rollback failed:\n" + traceback.format_exc())
        launch(plan, log_path)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
'''


class UpdateError(Exception):
    pass


class _GuardedRedirect(urllib.request.HTTPRedirectHandler):
    """只跟随「跳转目标仍然合法」的重定向。

    默认 urllib 会无条件跟随 3xx：https 清单可以被跳转到 http（降级），
    也可以被跳转到 http://127.0.0.1:xxxx 或内网地址（SSRF）——而 allow_http
    与 https 校验只作用于最初那个 URL。这里对每一跳都重新跑一遍 _url_ok。
    """

    max_redirections = 5

    def __init__(self, validate):
        super().__init__()
        self._validate = validate

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        self._validate(newurl)      # 非法目标直接抛 UpdateError，中止请求
        return super().redirect_request(req, fp, code, msg, headers, newurl)


# --------------------------------------------------------------------------- #
# Ed25519 验签（只验签；签发实现在作者侧的 tools\签名更新清单.py，私钥不进包）
# RFC 8032 参考实现的精简版，只用标准库。两边用官方测试向量 + 往返测试对齐。
# --------------------------------------------------------------------------- #
_ED_P = 2 ** 255 - 19
_ED_L = 2 ** 252 + 27742317777372353535851937790883648493
_ED_D = (-121665 * pow(121666, _ED_P - 2, _ED_P)) % _ED_P
_ED_I = pow(2, (_ED_P - 1) // 4, _ED_P)


def _ed_recover_x(y, sign_bit):
    if y >= _ED_P:
        return None
    x2 = (y * y - 1) * pow(_ED_D * y * y + 1, _ED_P - 2, _ED_P) % _ED_P
    x = pow(x2, (_ED_P + 3) // 8, _ED_P)
    if (x * x - x2) % _ED_P:
        x = (x * _ED_I) % _ED_P
    if (x * x - x2) % _ED_P:
        return None
    if (x & 1) != sign_bit:
        x = _ED_P - x
    return x


_ED_BY = (4 * pow(5, _ED_P - 2, _ED_P)) % _ED_P
_ED_BX = _ed_recover_x(_ED_BY, 0)
_ED_B = (_ED_BX % _ED_P, _ED_BY % _ED_P, 1, (_ED_BX * _ED_BY) % _ED_P)


def _ed_add(P, Q):
    a = (P[1] - P[0]) * (Q[1] - Q[0]) % _ED_P
    b = (P[1] + P[0]) * (Q[1] + Q[0]) % _ED_P
    c = 2 * P[3] * Q[3] * _ED_D % _ED_P
    d = 2 * P[2] * Q[2] % _ED_P
    e, f, g, h = b - a, d - c, d + c, b + a
    return (e * f % _ED_P, g * h % _ED_P, f * g % _ED_P, e * h % _ED_P)


def _ed_mul(s, P):
    Q = (0, 1, 1, 0)
    while s > 0:
        if s & 1:
            Q = _ed_add(Q, P)
        P = _ed_add(P, P)
        s >>= 1
    return Q


def _ed_decode(s):
    if len(s) != 32:
        return None
    y = int.from_bytes(s, "little") & ((1 << 255) - 1)
    x = _ed_recover_x(y, (s[31] >> 7) & 1)
    if x is None:
        return None
    return (x, y, 1, x * y % _ED_P)


def ed25519_verify(pubkey: bytes, msg: bytes, sig: bytes) -> bool:
    if len(pubkey) != 32 or len(sig) != 64:
        return False
    A = _ed_decode(pubkey)
    R = _ed_decode(sig[:32])
    if A is None or R is None:
        return False
    S = int.from_bytes(sig[32:], "little")
    if S >= _ED_L:
        return False
    h = int.from_bytes(hashlib.sha512(sig[:32] + pubkey + msg).digest(),
                       "little") % _ED_L
    lhs = _ed_mul(S, _ED_B)
    rhs = _ed_add(R, _ed_mul(h, A))
    return ((lhs[0] * rhs[2] - rhs[0] * lhs[2]) % _ED_P == 0
            and (lhs[1] * rhs[2] - rhs[1] * lhs[2]) % _ED_P == 0)


def canonical_manifest_bytes(manifest: dict) -> bytes:
    """清单的规范字节串（去掉 signature 字段）。

    必须与 tools\\签名更新清单.py 的 canonical_bytes 完全一致：
    sort_keys + 紧凑分隔符 + UTF-8。JSON 的缩进/换行因此不影响签名。
    """
    body = {k: v for k, v in manifest.items() if k != "signature"}
    return json.dumps(body, ensure_ascii=False, sort_keys=True,
                      separators=(",", ":")).encode("utf-8")


def _sha256(path: Path, chunk: int = 4 * 1024 * 1024) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for b in iter(lambda: f.read(chunk), b""):
            h.update(b)
    return h.hexdigest()


def _ver_key(v: str) -> tuple:
    nums = [int(x) for x in re.findall(r"\d+", str(v))[:4]]
    nums += [0] * (4 - len(nums))
    # 有预发布后缀的版本排在正式版之前
    pre = 0 if re.search(r"(?:alpha|beta|rc|pre)", str(v), re.I) else 1
    return tuple(nums) + (pre,)


def is_newer(remote: str, local: str) -> bool:
    return _ver_key(remote) > _ver_key(local)


class UpdateManager:
    def __init__(self, tool_dir: Path, local_version: str):
        self.tool_dir = Path(tool_dir).resolve()
        self.local_version = str(local_version)
        self.work = self.tool_dir / ".update"
        self.downloads = self.work / "downloads"
        self.staging = self.work / "staging"
        self.backups = self.work / "backups"
        self.partials = self.work / "partials"
        for d in (self.downloads, self.staging, self.backups, self.partials):
            d.mkdir(parents=True, exist_ok=True)
        self.config_path = self.tool_dir / "update_config.json"
        self.state_path = self.work / "state.json"
        self.manifest_cache = self.work / "manifest.json"
        self.lock = threading.RLock()
        # 所有网络请求都走这个 opener：重定向逐跳重新校验（见 _GuardedRedirect）
        self._opener = urllib.request.build_opener(_GuardedRedirect(self._url_ok))
        self._progress = {
            "active": False, "phase": "idle", "percent": 0.0,
            "message": "", "error": "", "updated": [],
            "started": 0.0, "finished": 0.0,
            "speed": 0.0, "eta": 0, "current": "",
            "bytes_done": 0, "bytes_total": 0,
            "file_index": 0, "file_total": 0,
            "attempt": 0, "resumed": False, "mode": "",
            "cancel_requested": False,
        }
        self.config = self._load_config()
        self.state = self._load_state()
        self.manifest = self._load_manifest_cache()
        self._reconcile_state()
        self._cleanup_work()

    def _reconcile_state(self):
        """重启后清理已经完成的 pending，避免 UI 继续显示“可更新/请重启”。

        安装成功后本地版本会等于 pending.version，但旧 state 仍可能保留
        pending 和 last_changed；下次启动必须在这里回收。
        """
        st = self.state
        pending = st.get("pending") if isinstance(st.get("pending"), dict) else None
        if pending:
            pver = str(pending.get("version") or "")
            src = Path(str(pending.get("source") or ""))
            if pver and not is_newer(pver, self.local_version):
                st["pending"] = None
                st["last_changed"] = []
            elif src and not src.is_dir():
                st["pending"] = None
                st["last_changed"] = []
                st["last_error"] = "更新暂存目录已丢失，请重新检查更新"
        # 没有待安装更新时，缓存清单不高于本地版本，就不该再保留旧的 changed 列表。
        if not st.get("pending"):
            mver = str((self.manifest or {}).get("version") or "")
            if mver and not is_newer(mver, self.local_version):
                st["last_changed"] = []
        try:
            self._store_state()
        except Exception:
            pass


    def _cleanup_work(self):
        """只保留最近几份暂存/备份，避免长期更新把磁盘吃满。
        正在等待安装的暂存目录永不删除。"""
        try:
            pending_src = str((self.state.get("pending") or {}).get("source") or "")
            keep_stage = max(0, min(10, int(self.config.get("keep_staging", 2) or 0)))
            keep_backup = max(0, min(20, int(self.config.get("keep_backups", 3) or 0)))
            for parent, keep in ((self.staging, keep_stage), (self.backups, keep_backup)):
                if not parent.is_dir():
                    continue
                dirs = sorted([d for d in parent.iterdir() if d.is_dir()],
                              key=lambda x: x.stat().st_mtime, reverse=True)
                for d in dirs[keep:]:
                    if pending_src and pending_src.startswith(str(d)):
                        continue
                    shutil.rmtree(d, ignore_errors=True)
            files = sorted([f for f in self.downloads.iterdir() if f.is_file()],
                           key=lambda x: x.stat().st_mtime, reverse=True)
            keep_archives = max(0, min(5, int(self.config.get("keep_archives", 0) or 0)))
            for f in files[keep_archives:]:
                try:
                    f.unlink()
                except OSError:
                    pass
            keep_partials = max(0, min(50, int(self.config.get("keep_partials", 8) or 0)))
            parts = sorted([f for f in self.partials.iterdir() if f.is_file()],
                           key=lambda x: x.stat().st_mtime, reverse=True)
            for f in parts[keep_partials:]:
                try:
                    f.unlink()
                except OSError:
                    pass
        except Exception:
            pass

    # ------------------------------------------------------------------ #
    # 配置 / 状态
    # ------------------------------------------------------------------ #
    def _default_config(self) -> dict:
        return {
            "enabled": True,
            "manifest_url": DEFAULT_MANIFEST_URL,
            "channel": "stable",
            "auto_check": True,
            "check_interval_hours": 6,
            "allow_http": False,
            "max_download_gb": 20,
            "max_extract_gb": 40,
            "keep_staging": 1,
            "keep_backups": 3,
            "keep_archives": 0,
            "keep_partials": 8,
        }

    def _load_config(self) -> dict:
        cfg = self._default_config()
        try:
            if self.config_path.is_file():
                data = json.loads(self.config_path.read_text(encoding="utf-8"))
                if isinstance(data, dict):
                    for k in cfg:
                        if k in data:
                            cfg[k] = data[k]
        except Exception:
            pass
        # 首次运行时把默认配置落盘，方便用户改更新源
        if not self.config_path.is_file():
            try:
                self.config_path.write_text(
                    json.dumps(cfg, ensure_ascii=False, indent=2) + "\n",
                    encoding="utf-8")
            except Exception:
                pass
        return cfg

    def _load_state(self) -> dict:
        st = {"last_check": 0.0, "last_error": "", "seen_announcements": [],
              "pending": None, "last_apply": None}
        try:
            if self.state_path.is_file():
                data = json.loads(self.state_path.read_text(encoding="utf-8"))
                if isinstance(data, dict):
                    st.update(data)
        except Exception:
            pass
        if not isinstance(st.get("seen_announcements"), list):
            st["seen_announcements"] = []
        return st

    def _store_state(self):
        self._write_json(self.state_path, self.state)

    def _write_json(self, path: Path, data: Any):
        """先写临时文件再替换，避免断电/崩溃留下半个 JSON。"""
        try:
            tmp = path.with_name(path.name + ".tmp")
            tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n",
                           encoding="utf-8")
            os.replace(tmp, path)
        except Exception:
            pass

    def _load_manifest_cache(self) -> dict:
        try:
            if self.manifest_cache.is_file():
                data = json.loads(self.manifest_cache.read_text(encoding="utf-8"))
                if (isinstance(data, dict)
                        and data.get("cache_format") == 1
                        and isinstance(data.get("manifest"), dict)
                        and str(data.get("manifest_url") or "")
                            == str(self.config.get("manifest_url") or "")
                        and str(data.get("channel") or "stable")
                            == str(self.config.get("channel") or "stable")
                        and str(self.state.get("manifest_cache_url") or "")
                            == str(self.config.get("manifest_url") or "")
                        and str(self.state.get("manifest_cache_channel") or "")
                            == str(self.config.get("channel") or "stable")):
                    manifest = data["manifest"]
                    if str(manifest.get("channel") or "stable") == str(
                            self.config.get("channel") or "stable"):
                        return manifest
        except Exception:
            pass
        return {}

    def _store_manifest_cache(self, m: dict):
        self._write_json(self.manifest_cache, {
            "cache_format": 1,
            "manifest_url": str(self.config.get("manifest_url") or ""),
            "channel": str(self.config.get("channel") or "stable"),
            "manifest": m,
        })

    # ------------------------------------------------------------------ #
    # 网络与清单
    # ------------------------------------------------------------------ #
    def _url_ok(self, url: str) -> str:
        u = urllib.parse.urlparse(str(url).strip())
        if u.scheme not in ("https", "http"):
            raise UpdateError("更新地址必须是 http/https")
        if u.scheme == "http" and not bool(self.config.get("allow_http")):
            if (u.hostname or "").lower() not in ("127.0.0.1", "localhost", "::1"):
                raise UpdateError("为安全起见更新地址必须是 https（本机地址除外）")
        # 中文路径必须转义，否则 urllib 会因 ascii 编码失败
        path = urllib.parse.quote(u.path, safe="/%:@!$&'()*+,;=-._~")
        return urllib.parse.urlunsplit((u.scheme, u.netloc, path, u.query, u.fragment))

    def _fetch_json(self, url: str) -> dict | None:
        """拉取清单。命中 ETag 时返回 None，调用方复用本地缓存。"""
        url = self._url_ok(url)
        headers = {
            "User-Agent": f"{APP_NAME}-Updater/{self.local_version}",
            "Accept": "application/json",
        }
        etag = str(self.state.get("manifest_etag") or "")
        if etag:
            headers["If-None-Match"] = etag
        req = urllib.request.Request(url, headers=headers)
        try:
            with self._opener.open(req, timeout=35) as r:
                if getattr(r, "status", 200) == 304:
                    return None
                raw = r.read(MAX_MANIFEST_BYTES + 1)
                self.state["manifest_etag"] = str(r.headers.get("ETag") or "")
                self.state["manifest_last_modified"] = str(r.headers.get("Last-Modified") or "")
        except urllib.error.HTTPError as e:
            if e.code == 304:
                return None
            raise UpdateError(f"更新服务器返回 HTTP {e.code}") from e
        except Exception as e:
            raise UpdateError(f"连接更新服务器失败：{e}") from e
        if len(raw) > MAX_MANIFEST_BYTES:
            raise UpdateError("更新清单过大")
        try:
            data = json.loads(raw.decode("utf-8-sig", "replace"))
        except Exception as e:
            raise UpdateError("更新清单不是有效 JSON") from e
        return self._validate_manifest(data, url)

    def _safe_rel(self, rel: str) -> str:
        rel = str(rel or "").replace("\\", "/").strip().lstrip("/")
        if not rel or re.match(r"^[A-Za-z]:", rel):
            raise UpdateError(f"非法更新路径：{rel!r}")
        parts = [p for p in rel.split("/") if p not in ("", ".")]
        if any(p == ".." for p in parts):
            raise UpdateError(f"非法更新路径：{rel!r}")
        if parts and parts[0].lower() in PROTECTED_TOP:
            raise UpdateError(f"受保护路径不可被更新：{rel}")
        if any(p.lower() in PROTECTED_DIR_NAMES for p in parts[:-1]):
            raise UpdateError(f"受保护目录不可被更新：{rel}")
        return "/".join(parts)

    def _target(self, rel: str) -> Path:
        rel = self._safe_rel(rel)
        p = (self.tool_dir / Path(*rel.split("/"))).resolve()
        root = str(self.tool_dir)
        if not str(p).startswith(root + os.sep):
            raise UpdateError(f"路径越界：{rel}")
        return p

    def _verify_manifest_signature(self, data: dict) -> tuple[bool, str]:
        """校验清单签名。返回 (ok, 说明)。

        UPDATE_PUBKEY_HEX 为空表示「签名尚未启用」，此时保持旧行为并在状态里
        明确告知；一旦填入公钥，所有清单都必须带合法 signature，否则拒绝更新。
        """
        if not _effective_update_pubkey():
            return True, "signing-disabled"
        sig_hex = data.get("signature")
        if not isinstance(sig_hex, str) or not sig_hex.strip():
            return False, "更新清单缺少签名，已拒绝（本客户端已开启强制验签）"
        try:
            sig = bytes.fromhex(sig_hex.strip())
        except ValueError:
            return False, "更新清单签名格式不正确，已拒绝"
        try:
            pub = bytes.fromhex(_effective_update_pubkey())
        except ValueError:
            return False, "客户端内置更新公钥不合法（构建异常）"
        if not ed25519_verify(pub, canonical_manifest_bytes(data), sig):
            return False, "更新清单签名无效：内容被改过或不是作者签发的，已拒绝"
        return True, "ok"

    def _validate_manifest(self, data: Any, base_url: str) -> dict:
        if not isinstance(data, dict):
            raise UpdateError("更新清单根节点必须是对象")
        # 先验签、再解析字段：签名覆盖整份清单，任何字段的增删改都会让它失效。
        ok_sig, why_sig = self._verify_manifest_signature(data)
        if not ok_sig:
            raise UpdateError(why_sig)
        ver = str(data.get("version") or "").strip()
        if not re.match(r"^[0-9][0-9A-Za-z._-]{0,40}$", ver):
            raise UpdateError("更新清单缺少合法 version")
        channel = str(data.get("channel") or "stable")
        ann = data.get("announcement")
        if ann is not None and not isinstance(ann, dict):
            raise UpdateError("announcement 必须是对象")
        files = data.get("files") or []
        if not isinstance(files, list) or len(files) > 500:
            raise UpdateError("files 必须是最多 500 项的数组")
        clean_files = []
        seen_paths = set()
        for f in files:
            if not isinstance(f, dict):
                raise UpdateError("files 项必须是对象")
            rel = self._safe_rel(str(f.get("path") or ""))
            if _is_stripped(rel):
                continue
            if rel.lower() in seen_paths:
                raise UpdateError(f"更新清单包含重复路径：{rel}")
            seen_paths.add(rel.lower())
            sha = str(f.get("sha256") or "").lower()
            if not re.fullmatch(r"[0-9a-f]{64}", sha):
                raise UpdateError(f"{rel} 缺少合法 sha256")
            size = int(f.get("size") or 0)
            if size < 0:
                raise UpdateError(f"{rel} size 非法")
            url = urllib.parse.urljoin(base_url, str(f.get("url") or ""))
            if not url:
                raise UpdateError(f"{rel} 缺少下载地址")
            self._url_ok(url)
            clean_files.append({"path": rel, "url": url, "sha256": sha,
                                "size": size, "mode": str(f.get("mode") or "replace")})
        full = data.get("full")
        if full is not None:
            if not isinstance(full, dict):
                raise UpdateError("full 必须是对象")
            url = urllib.parse.urljoin(base_url, str(full.get("url") or ""))
            if not url:
                raise UpdateError("full 缺少 url")
            self._url_ok(url)
            sha = str(full.get("sha256") or "").lower()
            if not re.fullmatch(r"[0-9a-f]{64}", sha):
                raise UpdateError("full 缺少合法 sha256")
            full = {"url": url, "sha256": sha,
                    "size": int(full.get("size") or 0),
                    "format": str(full.get("format") or "").lower()}
        clean = {
            "schema": int(data.get("schema") or 1),
            "app": str(data.get("app") or APP_NAME),
            "channel": channel,
            "version": ver,
            "published_at": str(data.get("published_at") or ""),
            "title": str(data.get("title") or ""),
            "notes": str(data.get("notes") or ""),
            "announcement": ann,
            "files": clean_files,
            "full": full,
        }
        return clean

    def _announcement(self, m: dict) -> dict:
        ann = m.get("announcement") if isinstance(m, dict) else None
        if not isinstance(ann, dict):
            ann = {}
        return {
            "id": str(ann.get("id") or (m.get("version") if m else "") or ""),
            "title": str(ann.get("title") or m.get("title") or "更新公告"),
            "level": str(ann.get("level") or "info"),
            "body": str(ann.get("body") or m.get("notes") or ""),
            "url": str(ann.get("url") or ""),
            "published_at": str(m.get("published_at") or ""),
        }

    def _changed_files(self, files: list) -> list:
        changed = []
        for f in files:
            if _is_stripped(str(f.get("path") or "")):
                continue
            try:
                p = self._target(f["path"])
            except UpdateError:
                continue
            if not p.is_file():
                changed.append(f)
                continue
            try:
                if p.stat().st_size != int(f.get("size") or 0) and int(f.get("size") or 0) > 0:
                    changed.append(f)
                    continue
                if _sha256(p) != f["sha256"]:
                    changed.append(f)
            except Exception:
                changed.append(f)
        return changed

    # ------------------------------------------------------------------ #
    # 检查更新 / 状态
    # ------------------------------------------------------------------ #
    def status(self) -> dict:
        with self.lock:
            m = self.manifest or {}
            ann = self._announcement(m) if m else {}
            seen = set(self.state.get("seen_announcements") or [])
            latest = str(m.get("version") or self.local_version)
            newer = bool(m) and is_newer(latest, self.local_version)
            changed = self.state.get("last_changed") or []
            pending = self.state.get("pending")
            full = m.get("full") if isinstance(m, dict) else None
            file_bytes = 0
            for f in changed:
                try:
                    file_bytes += max(0, int(f.get("size") or 0))
                except Exception:
                    pass
            full_bytes = max(0, int((full or {}).get("size") or 0))
            # 给 UI 一个更接近实际下载量的估算
            download_bytes = file_bytes
            if full_bytes and not changed:
                download_bytes = full_bytes
            due = False
            try:
                interval = float(self.config.get("check_interval_hours") or 6) * 3600
                due = (time.time() - float(self.state.get("last_check") or 0)) >= interval
            except Exception:
                due = True
            return {
                "ok": True,
                "app": APP_NAME,
                "current": self.local_version,
                "latest": latest,
                "channel": str(m.get("channel") or self.config.get("channel") or "stable"),
                "has_update": bool(newer),
                "version_newer": newer,
                "changed_count": len(changed),
                "changed_files": [x.get("path") for x in changed[:30]],
                "file_count": len(changed),
                "file_bytes": file_bytes,
                "download_bytes": download_bytes,
                "has_archive": bool(full),
                "delete_count": 0,
                "pending_restart": bool(pending),
                "pending": pending,
                "notes": str(m.get("notes") or ""),
                "title": str(m.get("title") or ""),
                "published_at": str(m.get("published_at") or ""),
                "manifest": {k: m.get(k) for k in ("version", "title", "notes",
                                                   "published_at", "channel",
                                                   "full")} if m else {},
                "announcement": ann,
                "announcement_unseen": bool(ann and ann.get("id") not in seen
                                            and (ann.get("title") or ann.get("body"))),
                "config": dict(self.config),
                "last_check": self.state.get("last_check") or 0,
                "last_error": self.state.get("last_error") or "",
                "error": self.state.get("last_error") or "",
                "due": due,
                # 清单验签是否已启用（UI 可据此提示"未启用签名"）
                "signature_enabled": bool(_effective_update_pubkey()),
                "progress": dict(self._progress),
                "last_apply": self.state.get("last_apply"),
            }

    def public_status(self) -> dict:
        """供 Web UI 使用的稳定状态结构。"""
        return self.status()

    def check(self, force: bool = False) -> dict:
        with self.lock:
            if not bool(self.config.get("enabled")):
                out = self.status()
                out.update({"ok": False, "error": "更新功能已关闭"})
                return out
            url = str(self.config.get("manifest_url") or "").strip()
            if not url:
                out = self.status()
                out.update({"ok": False, "error": "未配置更新清单地址"})
                return out
            # 非强制时，6 小时内直接复用缓存，避免每次启动都联网
            age = time.time() - float(self.state.get("last_check") or 0)
            if (not force) and self.manifest and age < max(600, int(self.config.get("check_interval_hours") or 6) * 3600):
                return self.status()
            try:
                m = self._fetch_json(url)
                if m is None:
                    # 服务器确认未修改
                    if self.manifest:
                        m = self.manifest
                    else:
                        raise UpdateError("更新服务器返回 304，但本地没有清单缓存")
                if str(m.get("channel") or "stable") != str(self.config.get("channel") or "stable"):
                    raise UpdateError(f"频道不匹配：服务器为 {m.get('channel')}，本地为 {self.config.get('channel')}")
                changed = self._changed_files(m.get("files") or [])
                self.manifest = m
                self._store_manifest_cache(m)
                self.state["manifest_cache_url"] = str(
                    self.config.get("manifest_url") or "")
                self.state["manifest_cache_channel"] = str(
                    self.config.get("channel") or "stable")
                self.state["last_check"] = time.time()
                self.state["last_error"] = ""
                self.state["last_changed"] = changed
                self.state["last_latest"] = m.get("version")
                self._store_state()
                out = self.status()
                out["ok"] = True
                if out["has_update"]:
                    out["message"] = "发现新版本 %s" % out["latest"]
                elif out.get("changed_count"):
                    out["message"] = ("本地版本 %s 不低于清单版本 %s，已跳过自动覆盖"
                                      % (out["current"], out["latest"]))
                else:
                    out["message"] = "当前已是最新版本"
                return out
            except Exception as e:
                self.state["last_error"] = str(e)
                self._store_state()
                out = self.status()
                out.update({"ok": False, "error": str(e)})
                return out

    def save_config(self, payload: dict) -> dict:
        # 与检查/下载共享同一把锁。更新线程从 start_apply 开始一直以
        # _progress.active 标记占用配置；避免下载过程中切换频道或清缓存。
        with self.lock:
            if self._progress.get("active"):
                return {"ok": False, "error": "更新任务进行中，暂时不能修改更新设置"}
            return self._save_config_locked(payload)

    def _save_config_locked(self, payload: dict) -> dict:
        if not isinstance(payload, dict):
            raise UpdateError("配置必须是对象")
        allowed = {"enabled", "manifest_url", "channel", "auto_check",
                   "check_interval_hours", "allow_http", "max_download_gb",
                   "max_extract_gb", "keep_staging", "keep_backups", "keep_archives",
                   "keep_partials"}
        cfg = dict(self.config)
        for k in allowed:
            if k not in payload:
                continue
            v = payload[k]
            if k in ("enabled", "auto_check", "allow_http"):
                cfg[k] = bool(v)
            elif k in ("check_interval_hours", "max_download_gb", "max_extract_gb",
                       "keep_staging", "keep_backups", "keep_partials"):
                cfg[k] = max(1, min(168 if k == "check_interval_hours" else 64, int(v)))
            elif k == "keep_archives":
                cfg[k] = max(0, min(5, int(v)))
            elif k == "channel":
                cfg[k] = str(v or "stable")[:24]
            elif k == "manifest_url":
                cfg[k] = str(v or "").strip()[:1000]
                if cfg[k]:
                    self._url_ok(cfg[k])
        old_url = str(self.config.get("manifest_url") or "")
        old_channel = str(self.config.get("channel") or "stable")
        self.config = cfg
        self._write_json(self.config_path, cfg)
        new_url = str(cfg.get("manifest_url") or "")
        new_channel = str(cfg.get("channel") or "stable")
        if old_url != new_url or old_channel != new_channel:
            self.manifest = {}
            self.state["last_check"] = 0
            self.state["last_changed"] = []
            self.state["manifest_etag"] = ""
            self.state["manifest_last_modified"] = ""
            self.state["manifest_cache_url"] = ""
            self.state["manifest_cache_channel"] = ""
            try:
                self.manifest_cache.unlink(missing_ok=True)
            except OSError:
                pass
            self._store_state()
        return self.status()

    def mark_announcement_seen(self, ann_id: str) -> dict:
        ann_id = str(ann_id or "").strip()
        with self.lock:
            seen = list(self.state.get("seen_announcements") or [])
            if ann_id and ann_id not in seen:
                seen.append(ann_id)
            self.state["seen_announcements"] = seen[-50:]
            self._store_state()
        return self.status()

    # ------------------------------------------------------------------ #
    # 下载 / 暂存 / 安装
    # ------------------------------------------------------------------ #
    def _set_progress(self, **kw):
        with self.lock:
            self._progress.update(kw)

    def _download(self, url: str, dest: Path, sha: str, expected: int,
                  label: str, done_base: int, total: int) -> int:
        """断点续传 + 自动重试 + 实时速度/剩余时间。

        失败时保留 .part 文件，下次更新会从断点继续；只有服务器明确不支持
        Range 或分片校验不一致时才从头下载。
        """
        url = self._url_ok(url)
        dest.parent.mkdir(parents=True, exist_ok=True)
        # 分片文件放在全局 partials，而不是本次暂存目录里：
        # 即使程序重启、暂存目录被清理，下一次更新仍能接着下。
        key = hashlib.sha1(f"{sha}:{expected}".encode("utf-8")).hexdigest()[:24]
        part = self.partials / (key + ".part")
        self.partials.mkdir(parents=True, exist_ok=True)
        expected = max(0, int(expected or 0))
        last_err = ""
        for attempt in range(1, DOWNLOAD_RETRIES + 1):
            if self._progress.get("cancel_requested"):
                raise UpdateError("更新已取消")
            got = part.stat().st_size if part.exists() else 0
            if expected and got > expected:
                try:
                    part.unlink()
                except OSError:
                    pass
                got = 0
            h = hashlib.sha256()
            if got:
                with part.open("rb") as f:
                    for b in iter(lambda: f.read(4 * 1024 * 1024), b""):
                        h.update(b)
            headers = {"User-Agent": f"{APP_NAME}-Updater/{self.local_version}"}
            if got:
                headers["Range"] = f"bytes={got}-"
            req = urllib.request.Request(url, headers=headers)
            resumed = bool(got)
            downloaded = 0
            t0 = time.monotonic()
            try:
                with self._opener.open(req, timeout=DOWNLOAD_TIMEOUT) as r:
                    status = int(getattr(r, "status", 200) or 200)
                    mode = "wb"
                    total_hint = expected
                    if status == 206 and got:
                        cr = str(r.headers.get("Content-Range") or "")
                        m = re.match(r"bytes\s+(\d+)-(\d+)/(\d+|\*)", cr)
                        if m and int(m.group(1)) == got:
                            mode = "ab"
                            total_hint = (int(m.group(3)) if m.group(3) != "*"
                                          else max(got + int(r.headers.get("Content-Length") or 0), 1))
                        else:
                            # 分片起点不对，退化为整文件重下
                            got = 0
                            h = hashlib.sha256()
                            resumed = False
                    else:
                        got = 0
                        h = hashlib.sha256()
                        resumed = False
                        total_hint = expected or int(r.headers.get("Content-Length") or 0)
                    with part.open(mode) as f:
                        while True:
                            if self._progress.get("cancel_requested"):
                                raise UpdateError("更新已取消")
                            b = r.read(1024 * 1024)
                            if not b:
                                break
                            f.write(b)
                            h.update(b)
                            got += len(b)
                            downloaded += len(b)
                            elapsed = max(0.25, time.monotonic() - t0)
                            speed = downloaded / elapsed if downloaded else 0.0
                            done = done_base + got
                            if total > 0:
                                pct = min(99.0, done * 100.0 / total)
                                eta = int(max(0, total - done) / speed) if speed > 0 else 0
                            elif total_hint:
                                pct = min(99.0, got * 100.0 / total_hint)
                                eta = int(max(0, total_hint - got) / speed) if speed > 0 else 0
                            else:
                                pct = 0.0
                                eta = 0
                            note = f"下载 {label}  {got / 1048576:.1f} MB"
                            if resumed:
                                note += "（断点续传）"
                            if attempt > 1:
                                note += f"（重试 {attempt}/{DOWNLOAD_RETRIES}）"
                            self._set_progress(
                                percent=round(pct, 1), message=note,
                                speed=round(speed, 1), eta=eta,
                                bytes_done=done, bytes_total=total or total_hint,
                                current=label, attempt=attempt, resumed=resumed,
                            )
            except urllib.error.HTTPError as e:
                if e.code == 416:
                    try:
                        part.unlink()
                    except OSError:
                        pass
                    last_err = "服务器分片范围无效，已从头重试"
                else:
                    last_err = f"HTTP {e.code}"
                if attempt < DOWNLOAD_RETRIES:
                    time.sleep(min(8, 2 ** attempt))
                continue
            except Exception as e:
                last_err = str(e)
                if attempt < DOWNLOAD_RETRIES:
                    time.sleep(min(8, 2 ** attempt))
                continue

            try:
                got = part.stat().st_size if part.exists() else 0
            except OSError:
                got = 0
            if expected and got != expected:
                last_err = f"文件大小不符：期望 {expected}，实际 {got}"
                if got > expected:
                    try:
                        part.unlink()
                    except OSError:
                        pass
                continue
            if h.hexdigest().lower() != sha.lower():
                last_err = "SHA256 校验失败"
                # 已下载完整但哈希不对，通常是服务端缓存/传输损坏，必须整文件重下
                try:
                    part.unlink()
                except OSError:
                    pass
                continue
            os.replace(part, dest)
            return got
        raise UpdateError(f"下载失败：{label}：{last_err or '未知错误'}（已重试 {DOWNLOAD_RETRIES} 次）")

    def _extract_zip(self, archive: Path, stage: Path):
        stage.mkdir(parents=True, exist_ok=True)
        root = stage.resolve()
        limit = max(1, int(self.config.get("max_extract_gb") or 40)) * 1024 ** 3
        with zipfile.ZipFile(archive) as z:
            infos = z.infolist()
            total = sum(max(0, int(i.file_size or 0)) for i in infos)
            if total > limit:
                raise UpdateError(f"整包解压后约 {total / 1024 ** 3:.1f} GB，超过配置上限")
            for info in infos:
                if self._progress.get("cancel_requested"):
                    raise UpdateError("更新已取消")
                name = info.filename.replace("\\", "/")
                if name.startswith("/") or ".." in name.split("/"):
                    raise UpdateError(f"压缩包内路径非法：{name}")
                target = (root / name).resolve()
                if not str(target).startswith(str(root) + os.sep):
                    raise UpdateError(f"压缩包内路径越界：{name}")
                if info.is_dir():
                    target.mkdir(parents=True, exist_ok=True)
                    continue
                target.parent.mkdir(parents=True, exist_ok=True)
                with z.open(info) as src, target.open("wb") as dst:
                    while True:
                        if self._progress.get("cancel_requested"):
                            raise UpdateError("更新已取消")
                        block = src.read(4 * 1024 * 1024)
                        if not block:
                            break
                        dst.write(block)

    def _seven_zip(self) -> str:
        for p in (self.tool_dir / "tools" / "7zr.exe",
                  self.tool_dir / "7zr.exe",
                  Path(shutil.which("7zr") or ""),
                  Path(shutil.which("7z") or "")):
            try:
                if p and Path(p).is_file():
                    return str(p)
            except Exception:
                pass
        return ""

    def _python_exe(self) -> str:
        candidates = [
            self.tool_dir / "torch_interp" / "python" / "python.exe",
            Path(sys.executable),
        ]
        for p in candidates:
            try:
                if p and p.is_file() and p.name.lower().startswith("python"):
                    return str(p)
            except Exception:
                pass
        return ""

    def _extract_7z(self, archive: Path, stage: Path):
        seven = self._seven_zip()
        if not seven:
            raise UpdateError("整包为 .7z，但包内缺少 tools/7zr.exe")
        stage.mkdir(parents=True, exist_ok=True)
        try:
            proc = subprocess.Popen(
                [seven, "x", str(archive), f"-o{stage}", "-y"],
                stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                creationflags=0x08000000 if os.name == "nt" else 0)
        except Exception as e:
            raise UpdateError(f"解压 7z 失败：{e}") from e
        tail = bytearray()

        def _drain_output():
            if proc.stdout is None:
                return
            while True:
                block = proc.stdout.read(4096)
                if not block:
                    return
                tail.extend(block)
                if len(tail) > 4096:
                    del tail[:-4096]

        reader = threading.Thread(target=_drain_output, daemon=True)
        reader.start()
        deadline = time.monotonic() + 6 * 3600
        try:
            while proc.poll() is None:
                if self._progress.get("cancel_requested"):
                    proc.terminate()
                    try:
                        proc.wait(timeout=5)
                    except subprocess.TimeoutExpired:
                        proc.kill()
                        proc.wait()
                    reader.join(timeout=2)
                    raise UpdateError("更新已取消")
                if time.monotonic() >= deadline:
                    proc.terminate()
                    try:
                        proc.wait(timeout=5)
                    except subprocess.TimeoutExpired:
                        proc.kill()
                        proc.wait()
                    reader.join(timeout=2)
                    raise UpdateError("解压 7z 超时（6 小时）")
                time.sleep(0.25)
            reader.join(timeout=2)
        finally:
            if proc.stdout is not None:
                proc.stdout.close()
        if proc.returncode != 0:
            detail = bytes(tail).decode("utf-8", "replace")[-500:]
            raise UpdateError(f"解压 7z 失败（退出码 {proc.returncode}）：{detail}")

    def _find_root(self, stage: Path) -> Path:
        if (stage / "start_all.py").is_file() or (stage / "ui_server.py").is_file():
            return stage
        dirs = [d for d in stage.iterdir() if d.is_dir()]
        if len(dirs) == 1 and ((dirs[0] / "start_all.py").is_file()
                              or (dirs[0] / "ui_server.py").is_file()):
            return dirs[0]
        raise UpdateError("更新包内找不到 start_all.py / ui_server.py")

    def start_apply(self) -> dict:
        with self.lock:
            if not bool(self.config.get("enabled")):
                return {"ok": False, "error": "更新功能已关闭"}
            if self._progress.get("active"):
                return {"ok": False, "error": "已有更新任务在进行"}
            self._progress = {
                "active": True, "phase": "checking", "percent": 0.0,
                "message": "检查更新中…", "error": "", "updated": [],
                "started": time.time(), "finished": 0.0,
                "speed": 0.0, "eta": 0, "current": "",
                "bytes_done": 0, "bytes_total": 0,
                "file_index": 0, "file_total": 0,
                "attempt": 0, "resumed": False, "mode": "",
                "cancel_requested": False,
            }
        t = threading.Thread(target=self._apply_worker, name="frame-update", daemon=True)
        t.start()
        with self.lock:
            progress = dict(self._progress)
        return {"ok": True, "task": "update", "progress": progress}

    def cancel_apply(self) -> dict:
        with self.lock:
            if not self._progress.get("active"):
                return {"ok": False, "error": "当前没有正在进行的更新"}
            self._progress["cancel_requested"] = True
            self._progress["message"] = "正在取消更新…"
            progress = dict(self._progress)
        return {"ok": True, "progress": progress}

    def _apply_worker(self):
        try:
            out = self._apply()
            if not out.get("updated"):
                self._set_progress(active=False, phase="skipped", percent=100.0,
                                   finished=time.time(),
                                   message=str(out.get("message") or "更新已跳过"),
                                   error="", speed=0.0, eta=0, current="")
                return
            self._set_progress(active=False, phase="done",
                               percent=100.0, finished=time.time(),
                               message="更新已下载并暂存，重启后安装",
                               error="")
        except Exception as e:
            with self.lock:
                if self._progress.get("cancel_requested"):
                    self._progress.update(
                        active=False, phase="idle", finished=time.time(),
                        message="更新已取消", error="", speed=0.0, eta=0)
                else:
                    self._progress.update(
                        active=False, phase="error", finished=time.time(),
                        error=str(e), message="更新失败：" + str(e),
                        speed=0.0, eta=0)
        finally:
            with self.lock:
                self._store_state()

    def _apply(self) -> dict:
        if not bool(self.config.get("enabled")):
            raise UpdateError("更新功能已关闭")
        m = self.manifest or {}
        configured_url = str(self.config.get("manifest_url") or "")
        configured_channel = str(self.config.get("channel") or "stable")
        cache_matches_config = bool(m) and (
            str(self.state.get("manifest_cache_url") or "") == configured_url
            and str(self.state.get("manifest_cache_channel") or "") == configured_channel
            and str(m.get("channel") or "stable") == configured_channel)
        if not cache_matches_config:
            res = self.check(force=True)
            if not res.get("ok"):
                raise UpdateError(res.get("error") or "检查更新失败")
            m = self.manifest
        changed = self._changed_files(m.get("files") or [])
        newer = is_newer(str(m.get("version") or ""), self.local_version)
        full = m.get("full") or {}
        # 只认「清单版本比我新」。同版本但文件哈希不同，说明本地这份是打过补丁/
        # 手工改过的构建 —— 以前会照样下载覆盖，等于把本地修复静默改回官方版。
        # 真要做同版本热修，应该把版本号往上抬，而不是靠哈希差异覆盖。
        if not newer:
            message = ("当前已是最新版本" if not changed else
                       "本地文件与清单不一致，但版本号相同；已跳过覆盖")
            self._set_progress(percent=100, phase="skipped",
                               message=message)
            return {"updated": False, "skipped": "same-version",
                    "message": message}

        delta_bytes = sum(max(0, int(f.get("size") or 0)) for f in changed)
        full_bytes = max(0, int(full.get("size") or 0))
        # 代码/教程类小改动永远走逐文件增量：只下载变化的完整文件，
        # 不再因为版本号变化或差异比例高而下载整个发布包。
        use_full = bool(full) and newer and not changed
        selected_bytes = full_bytes if use_full else delta_bytes
        max_bytes = max(1, int(self.config.get("max_download_gb") or 20)) * 1024 ** 3
        if selected_bytes > max_bytes:
            raise UpdateError(
                f"更新体积 {selected_bytes / 1024 ** 3:.1f} GB 超过配置上限 "
                f"{max_bytes / 1024 ** 3:.0f} GB")
        free = shutil.disk_usage(self.tool_dir).free
        # 增量只需要暂存变化文件；整包才需要解压用的双倍空间。
        need = (int(selected_bytes * 2.05) + 64 * 1024 ** 2 if use_full
                else selected_bytes + 16 * 1024 ** 2)
        if selected_bytes and free < need:
            raise UpdateError(
                f"磁盘空间不足：需要约 {need / 1024 ** 2:.0f} MB，"
                f"当前剩余 {free / 1024 ** 2:.0f} MB")

        ts = time.strftime("%Y%m%d_%H%M%S")
        stage = self.staging / ts
        if stage.exists():
            shutil.rmtree(stage, ignore_errors=True)
        stage.mkdir(parents=True, exist_ok=True)
        self._set_progress(phase="download", percent=0, message="准备下载…",
                           mode="full" if use_full else "delta",
                           bytes_total=selected_bytes, bytes_done=0,
                           speed=0.0, eta=0, current="", file_index=0,
                           file_total=(0 if use_full else len(changed)),
                           attempt=0, resumed=False)

        archive: Path | None = None
        if use_full:
            mode = "full"
            url = full["url"]
            name = (Path(urllib.parse.urlparse(url).path).name
                    or ("update" + (".7z" if "7z" in str(full.get("format", "")).lower() else ".zip")))
            archive = self.downloads / f"{ts}_{name}"
            total = full_bytes
            self._set_progress(message="下载整包更新…", current="整包",
                               file_total=1, file_index=1,
                               bytes_total=total, bytes_done=0)
            self._download(url, archive, full["sha256"], total, "整包", 0, total)
            self._set_progress(phase="extract", percent=96,
                               message="解压整包更新…", current="整包",
                               bytes_total=total, bytes_done=total)
            fmt = (full.get("format") or archive.suffix.lstrip(".")).lower()
            if fmt == "zip" or archive.suffix.lower() == ".zip":
                self._extract_zip(archive, stage)
            elif fmt in ("7z", "7zip") or archive.suffix.lower() == ".7z":
                self._extract_7z(archive, stage)
            else:
                raise UpdateError(f"不支持的整包格式：{fmt}")
        elif changed:
            mode = "delta"
            total = delta_bytes
            done = 0
            for i, f in enumerate(changed, 1):
                rel = f["path"]
                dest = stage / Path(*rel.split("/"))
                self._set_progress(message=f"下载 {rel}", current=rel,
                                   file_index=i, file_total=len(changed),
                                   bytes_done=done, bytes_total=total)
                got = self._download(f["url"], dest, f["sha256"],
                                     int(f.get("size") or 0), rel, done, total)
                done += got
                self._set_progress(percent=round(min(99, done * 100 / max(1, total)), 1),
                                   bytes_done=done, bytes_total=total)
        else:
            # 版本更新但清单只给了 files 为空，视为发布方未打包
            raise UpdateError("新版本清单没有可下载文件（files/full 均为空）")

        if self._progress.get("cancel_requested"):
            raise UpdateError("更新已取消")

        root = stage if mode == "delta" else self._find_root(stage)
        pending = {
            "version": str(m.get("version") or ""),
            "mode": mode,
            "source": str(root),
            "stage": str(stage),
            "archive": str(archive) if archive else "",
            "created": time.time(),
            "changed": [f["path"] for f in changed],
            "manifest": str(self.config.get("manifest_url") or ""),
        }
        with self.lock:
            self.state["pending"] = pending
            self._store_state()
        self._set_progress(phase="done", percent=100,
                           message="更新已下载并暂存，点“立即重启更新”安装",
                           updated=[f["path"] for f in changed],
                           bytes_done=selected_bytes, bytes_total=selected_bytes,
                           current="", speed=0.0, eta=0)
        self._cleanup_work()
        return {"updated": True, "pending": pending, "mode": mode,
                "bytes": selected_bytes}

    def _launcher(self) -> str:
        # 更新后重启本地桌面壳，不再启动旧授权 EXE。
        for name in ("FrameLift Studio.exe", "启动 FrameLift Studio.vbs"):
            candidate = self.tool_dir / name
            if candidate.is_file():
                return str(candidate)
        bat = self.tool_dir / "一键启动全部服务.bat"
        if bat.is_file():
            return str(bat)
        return ""
    def request_install(self) -> dict:
        with self.lock:
            pending = self.state.get("pending")
            if not pending:
                return {"ok": False, "error": "没有已暂存的更新"}
            src = Path(pending.get("source") or "")
            if not src.is_dir():
                return {"ok": False, "error": "更新暂存目录不存在，请重新下载"}
            py = self._python_exe()
            if not py:
                return {"ok": False, "error": "包内缺少 torch_interp\\python\\python.exe，无法安全安装"}
            launcher = self._launcher()
            app = str(self.tool_dir)
            work = self.work
            log = work / "apply.log"
            stamp = time.strftime("%Y%m%d_%H%M%S")
            backup = work / "backups" / stamp
            installer = work / "apply_update.py"
            plan_path = work / "install_plan.json"
            changed = [str(x).replace("\\", "/").lstrip("/")
                       for x in (pending.get("changed") or [])]
            if not changed:
                changed = ["version.json", "ui_server.py", "update_sync.py",
                           "start_all.py", "webui_entry.py", "更新公告.md",
                           "update_manifest.json"]
            changed = sorted(set(changed))
            try:
                installer.write_text(INSTALLER_SOURCE, encoding="utf-8")
            except Exception as e:
                return {"ok": False, "error": f"写入安装器失败：{e}"}
            plan = {
                "app": app,
                "src": str(src),
                "backup": str(backup),
                "log": str(log),
                "stage": str(pending.get("stage") or src),
                "archive": str(pending.get("archive") or ""),
                "version": str(pending.get("version") or ""),
                "mode": str(pending.get("mode") or "full"),
                "changed": changed,
                "launcher": launcher,
                "pid": os.getpid(),
            }
            plan_tmp = plan_path.with_name(
                f"{plan_path.name}.{os.getpid()}.{time.time_ns()}.tmp")
            try:
                encoded_plan = json.dumps(plan, ensure_ascii=False, indent=2) + "\n"
                with plan_tmp.open("w", encoding="utf-8", newline="\n") as f:
                    f.write(encoded_plan)
                    f.flush()
                    os.fsync(f.fileno())
                os.replace(plan_tmp, plan_path)
                written_plan = json.loads(plan_path.read_text(encoding="utf-8"))
                if written_plan != plan:
                    raise UpdateError("安装计划写入后校验不一致")
            except Exception as e:
                try:
                    plan_tmp.unlink(missing_ok=True)
                except OSError:
                    pass
                return {"ok": False, "error": f"写入安装计划失败：{e}"}
            try:
                subprocess.Popen(
                    [py, str(installer), str(plan_path)],
                    cwd=str(self.tool_dir), stdin=subprocess.DEVNULL,
                    stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                    close_fds=True,
                    creationflags=(0x00000008 | 0x00000200) if os.name == "nt" else 0)
            except Exception as e:
                return {"ok": False, "error": f"启动安装器失败：{e}"}
            return {"ok": True, "restarting": True, "installer": str(installer),
                    "backup": str(backup), "version": str(pending.get("version") or "")}

    def clear_pending(self) -> dict:
        with self.lock:
            self.state["pending"] = None
            self._store_state()
        return self.status()

    def clean_cache(self) -> dict:
        """清理更新下载缓存；暂存目录和备份不受影响。"""
        with self.lock:
            if self._progress.get("active"):
                return {"ok": False, "error": "更新进行中，不能清理缓存"}
            freed = 0
            for sub in (self.downloads, self.partials):
                if not sub.is_dir():
                    continue
                for f in sub.iterdir():
                    if not f.is_file():
                        continue
                    try:
                        size = f.stat().st_size
                        f.unlink()
                        freed += max(0, int(size))
                    except OSError:
                        pass
            self._cleanup_work()
            out = self.status()
            out.update({"ok": True, "freed": freed,
                        "message": f"已释放 {freed / 1048576:.1f} MB"})
            return out

