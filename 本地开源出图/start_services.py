#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""本地抠图服务（MatAnyone2 / rembg）一键启动 / 自检。

    抠图服务  127.0.0.1:8191

用法（在「本地开源出图」目录里）：
    python start_services.py            启动缺失的服务并等待就绪（表格形式输出状态）
    python start_services.py --status   只检查，不启动
    python start_services.py --restart  先结束旧进程再启动

特点：已在监听的服务会自动跳过；子进程脱离当前窗口独立运行，
      日志写入 logs/ 目录，关掉这个窗口也不影响服务。
"""
from __future__ import annotations

import csv
import json
import socket
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
APP_DIR = HERE.parent
LOGS = HERE / "logs"
LOGS.mkdir(parents=True, exist_ok=True)

CREATE_NEW_PROCESS_GROUP = 0x00000200
DETACHED_PROCESS = 0x00000008
FLAGS = DETACHED_PROCESS | CREATE_NEW_PROCESS_GROUP
STABLE_SAMPLES = 2   # 端口连续 2 次（间隔 0.25s）可连即视为就绪，避免白等 3 秒


def _python() -> str:
    """优先用便携版 Python（带 CUDA 版 torch）。"""
    cand = APP_DIR / "torch_interp" / "python" / "python.exe"
    if cand.is_file():
        return str(cand)
    return sys.executable


def _matte_cfg() -> dict:
    cfg = {"port": 8191}
    p = HERE / "matte_config.json"
    if p.is_file():
        try:
            saved = json.loads(p.read_text(encoding="utf-8"))
            if isinstance(saved, dict):
                cfg.update({k: v for k, v in saved.items() if v is not None})
        except Exception:
            pass
    return cfg


def _port(value, default: int) -> int:
    try:
        port = int(value)
        return port if 1 <= port <= 65535 else default
    except (TypeError, ValueError):
        return default


def _listening(port: int, host: str = "127.0.0.1", timeout: float = 0.4) -> bool:
    s = socket.socket()
    s.settimeout(timeout)
    try:
        return s.connect_ex((host, port)) == 0
    finally:
        s.close()


def _http_ok(port: int, path: str, timeout: float = 3.0) -> bool:
    """真正能应答 HTTP 才算就绪。"""
    try:
        with urllib.request.urlopen("http://127.0.0.1:%d%s" % (port, path), timeout=timeout) as r:
            return 200 <= int(getattr(r, "status", r.getcode())) < 400
    except Exception:
        return False


def _spawn(name: str, args: list, cwd: Path) -> bool:
    # 启动前先确认脚本/入口存在，否则子进程只会留下一条难懂的 Python 报错。
    if len(args) > 1:
        target = Path(str(args[1]))
        if not target.is_file():
            print("  [x] %s 入口不存在：%s" % (name, target))
            return False
    log = LOGS / (name + ".log")
    try:
        with log.open("ab") as fp:
            fp.write(("\n==== %s start %s ====\n"
                      % (time.strftime("%Y-%m-%d %H:%M:%S"), " ".join(args))).encode("utf-8"))
            fp.flush()
            subprocess.Popen(args, cwd=str(cwd), stdin=subprocess.DEVNULL,
                             stdout=fp, stderr=subprocess.STDOUT,
                             creationflags=FLAGS, close_fds=True)
        return True
    except Exception as e:  # noqa: BLE001
        print("  [x] %s 启动失败：%s" % (name, e))
        return False


def _wait_closed(port: int, timeout: float = 8.0) -> bool:
    end = time.time() + timeout
    while time.time() < end:
        if not _listening(port):
            return True
        time.sleep(0.2)
    return not _listening(port)


def _pid_name(pid: str) -> str:
    try:
        r = subprocess.run(
            ["tasklist", "/FI", "PID eq %s" % pid, "/FO", "CSV", "/NH"],
            capture_output=True, text=True, encoding="utf-8", errors="replace",
            timeout=10)
        for row in csv.reader(r.stdout.splitlines()):
            if len(row) >= 2 and row[1].strip().isdigit() and row[1].strip() == pid:
                return row[0].strip()
    except Exception:
        pass
    return ""


def _kill_listener(port: int, name: str) -> None:
    """--restart 用：结束占用该端口的进程（仅限本项目会用到的 Python 进程）。"""
    try:
        out = subprocess.run(["netstat", "-ano"], capture_output=True, text=True,
                             encoding="utf-8", errors="replace", timeout=20).stdout
    except Exception:
        return
    pids = set()
    for line in out.splitlines():
        if "LISTENING" in line and (":%d " % port) in line:
            pid = line.split()[-1]
            if pid.isdigit() and pid != "0":
                pids.add(pid)
    allowed = ("python.exe", "pythonw.exe")
    for pid in pids:
        image = _pid_name(pid)
        if image.lower() not in allowed:
            print("  [!] 端口 %d 被 %s（PID %s）占用，未自动结束；请手动确认" %
                  (port, image or "未知进程", pid))
            continue
        if _pid_name(pid).lower() != image.lower():
            print("  [!] PID %s 已变化，跳过（避免误杀）" % pid)
            continue
        subprocess.run(["taskkill", "/PID", pid, "/F"], capture_output=True, timeout=15)
        print("  已结束 %s（PID %s）" % (name, pid))


def _wait(port: int, timeout: float, name: str = "") -> bool:
    """等待服务真正可用：连续 2 次（间隔 0.25s）都能连上即视为就绪。

    matte_server 在模型/依赖全部加载完之后才 bind 端口，所以端口能连就是
    真的就绪；0.25s 采样比原来 1s×3 次快约 2.5 秒。
    """
    end = time.time() + timeout
    stable = 0
    while time.time() < end:
        if _listening(port):
            stable += 1
            if stable >= STABLE_SAMPLES:
                return True
        else:
            stable = 0
        time.sleep(0.25)
    return False


def main(argv: list) -> int:
    only_status = "--status" in argv
    restart = "--restart" in argv
    py = _python()
    matte_cfg = _matte_cfg()
    matte_port = _port(matte_cfg.get("port"), 8191)

    if restart:
        if _listening(matte_port):
            _kill_listener(matte_port, "抠图服务")
            _wait_closed(matte_port, 8)
        time.sleep(1.0)

    plan = []
    if not _listening(matte_port):
        plan.append(("抠图服务", matte_port,
                     [py, str(HERE / "matte_server.py")], HERE, 90))

    if only_status:
        up = _listening(matte_port)
        print("%-10s %-6s %s" % ("抠图服务", matte_port, "运行中" if up else "未启动"))
        return 0 if up else 1

    for nm, port, args, cwd, _to in plan:
        if _spawn(nm, args, cwd):
            print("  启动 %s（端口 %d）…" % (nm, port))

    ok = True
    for nm, port, _args, _cwd, timeout in plan:
        ready = _wait(port, timeout, nm)
        print("  %s %s（端口 %d）" % ("[ok]" if ready else "[x]", nm, port))
        ok = ok and ready

    if ok:
        print("\n抠图服务已就绪。")
        print("日志：%s" % LOGS)
        return 0
    print("\n有服务没起来，请看 %s 里的日志。" % LOGS)
    return 1


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
