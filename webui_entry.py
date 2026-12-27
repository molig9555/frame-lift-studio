#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""FrameLift Studio —— 网页工作台入口（打包成 FrameLift Studio.exe 的主入口）

职责：
  · 窗口版 exe 没有控制台，先把 stdout/stderr 指向 devnull，避免 print 崩溃
  · 启动本地服务并打开工作台
  · 启动内置网页工作台（ui_server，界面 HTML 已内置于其中）
  · 自动打开浏览器；端口已有实例在跑则直接打开浏览器连它
  · AIUP_NO_BROWSER=1 可跳过打开浏览器（被启动器拉起 / 自动化测试时用）
"""
from __future__ import annotations

import importlib.util
import os
import socket
import sys
import threading
import time
import urllib.request
import webbrowser
from pathlib import Path

DEFAULT_PORT = 7860


def _app_root() -> Path:
    """exe 所在目录（不是 PyInstaller 的 _MEIPASS 临时目录）。"""
    if getattr(sys, "frozen", False):
        return Path(sys.executable).resolve().parent
    return Path(__file__).resolve().parent


def load_ui_server():
    """优先加载磁盘上的 ui_server.py。

    这样 exe 只当启动壳，后续联网更新只改 ui_server.py / update_sync.py 等
    外部源码，不必替换正在运行的 exe；新 exe 一次分发后即可长期在线更新。
    """
    root = _app_root()
    # exe 是 PyInstaller onefile，打包清单里漏了 Pillow：高速管线（run_gmfss 读写帧）
    # 一 import PIL 就 ModuleNotFoundError，然后整条链回退到 .pyc。这里把外置的
    # _vendor（由 torch_interp 的 site-packages 复制而来）挂到 sys.path 前面，
    # 让冻结环境也能拿到 PIL —— 不用重新打包整套 exe。
    vendor = root / "_vendor"
    if vendor.is_dir():
        vs = str(vendor)
        if vs not in sys.path:
            sys.path.insert(0, vs)
    disk = root / "ui_server.py"
    if disk.is_file():
        root_s = str(root)
        if root_s not in sys.path:
            sys.path.insert(0, root_s)
        spec = importlib.util.spec_from_file_location("ui_server", str(disk))
        if spec and spec.loader:
            mod = importlib.util.module_from_spec(spec)
            sys.modules["ui_server"] = mod
            spec.loader.exec_module(mod)
            return mod
    import ui_server  # 回退：源码不在时用 exe 内置的版本
    return ui_server


def _ensure_streams() -> None:
    """窗口模式（--noconsole）下 sys.stdout / stderr 为 None，写日志会炸。"""
    if sys.stdout is None:
        sys.stdout = open(os.devnull, "w", encoding="utf-8")
    if sys.stderr is None:
        sys.stderr = open(os.devnull, "w", encoding="utf-8")


def parse_port(argv: list[str]) -> int:
    port = DEFAULT_PORT
    for i, a in enumerate(argv):
        if a == "--port" and i + 1 < len(argv):
            try:
                port = int(argv[i + 1])
            except ValueError:
                pass
        elif a.startswith("--port="):
            try:
                port = int(a.split("=", 1)[1])
            except ValueError:
                pass
    # 端口越界会在 socket.connect_ex / bind 抛 OverflowError，直接崩在启动路上
    if not (1 <= port <= 65535):
        return DEFAULT_PORT
    return port


def _listening(port: int) -> bool:
    s = socket.socket()
    s.settimeout(0.4)
    try:
        return s.connect_ex(("127.0.0.1", port)) == 0
    finally:
        s.close()


def _http_ready(port: int, timeout: float = 0.6) -> bool:
    """A bound socket may still be starting; require the UI to answer HTTP."""
    try:
        with urllib.request.urlopen(
                "http://127.0.0.1:%d/" % port, timeout=timeout) as response:
            if not 200 <= int(response.status) < 400:
                return False
            return "framelift studio" in response.read(8192).decode(
                "utf-8", "ignore").casefold()
    except Exception:
        return False


def open_browser_later(url: str, delay: float = 1.1, port: int | None = None) -> None:
    def run() -> None:
        # 固定 1.1s 是猜的：慢机器或首次启动（要探引擎、建目录）时会赶在端口
        # bind 之前打开浏览器，用户看到的是「无法访问此网站」。
        # 改成等主界面能应答 HTTP（最多 10s）再打开；等不到也照样打开，
        # 方便用户查看错误提示或手动刷新。
        if port:
            deadline = time.time() + 10.0
            while time.time() < deadline:
                if _listening(port) and _http_ready(port):
                    break
                time.sleep(0.15)
        else:
            time.sleep(delay)
        try:
            webbrowser.open(url)
        except Exception:
            pass
    threading.Thread(target=run, daemon=True).start()


def main() -> int:
    _ensure_streams()
    # 内网端点放行规则由 ui_server 内置维护；不要在这里全局打开
    # AIUP_ALLOW_PRIVATE_ENDPOINT——那会让 SSRF 防护对所有内网地址失效。
    port = parse_port(sys.argv[1:])
    url = f"http://127.0.0.1:{port}/"
    quiet = os.environ.get("AIUP_NO_BROWSER") == "1"

    if _http_ready(port):
        if not quiet:
            webbrowser.open(url)
        return 0

    ui_server = load_ui_server()
    if not quiet:
        open_browser_later(url, port=port)
    ui_server.main()
    return 0


if __name__ == "__main__":
    sys.exit(main())
