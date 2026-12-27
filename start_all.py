#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""一键启动 FrameLift 的本地端口。

会依次检查/启动：
    7860 主程序（ui_server.py 本地服务）
    8191 AI 抠图服务

用法：
    python start_all.py                # 启动缺失的服务，等待就绪并打开页面
    python start_all.py --status       # 只检查，不启动
    python start_all.py --restart      # 先重启 8191，再检查 7860
    python start_all.py --no-browser   # 不自动打开浏览器

新机环境：
    · 把整个发布包放到任意路径即可，脚本按自身目录找 torch_interp / ffmpeg / 模型。
    · 依赖/模型/ffmpeg 缺失会在启动前给出明确提示，详见 AI抠图_错误排查.md。
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import socket
import subprocess
import sys
import threading
import time
import urllib.request
import webbrowser
from pathlib import Path

APP_DIR = Path(__file__).resolve().parent
SERVICES_DIR = APP_DIR / "本地开源出图"
START_SERVICES = SERVICES_DIR / "start_services.py"
PY = APP_DIR / "torch_interp" / "python" / "python.exe"
CREATE_FLAGS = (0x00000008 | 0x00000200) if os.name == "nt" else 0

def _read_json(path: Path) -> dict:
    try:
        if path.is_file():
            data = json.loads(path.read_text(encoding="utf-8"))
            return data if isinstance(data, dict) else {}
    except Exception:
        pass
    return {}


def _int_port(value, default: int) -> int:
    try:
        port = int(value)
        return port if 1 <= port <= 65535 else default
    except (TypeError, ValueError):
        return default


def service_config() -> dict:
    """端口以各服务自己的配置为准，用户改过端口也不会检查错。"""
    matte = _read_json(SERVICES_DIR / "matte_config.json")
    return {
        "matte": _int_port(matte.get("port"), 8191),
    }


def service_rows(include_main: bool = True) -> list[tuple[str, int, str, str]]:
    cfg = service_config()
    rows = [
        ("%d AI 抠图" % cfg["matte"], cfg["matte"], "/health", "local-matte"),
    ]
    if include_main:
        rows.insert(0, ("7860 主程序", 7860, "/", "FrameLift Studio"))
    return rows


def port_open(port: int, host: str = "127.0.0.1", timeout: float = 0.4) -> bool:
    s = socket.socket()
    s.settimeout(timeout)
    try:
        return s.connect_ex((host, port)) == 0
    finally:
        s.close()


def http_ok(port: int, path: str, timeout: float = 3.0, marker: str = "") -> bool:
    """能应答 HTTP 才算真就绪。本地服务启动时会先 bind 端口做占用检测再释放，
    只测 TCP 会在那个缝隙里误报「已就绪」，实际连上去仍然被拒绝。"""
    try:
        with urllib.request.urlopen("http://127.0.0.1:%d%s" % (port, path), timeout=timeout) as r:
            if not 200 <= int(getattr(r, "status", r.getcode())) < 400:
                return False
            if marker:
                body = r.read(8192).decode("utf-8", "ignore").casefold()
                return marker.casefold() in body
            return True
    except Exception:
        return False


def wait_port(port: int, timeout: float, http_path: str = "", marker: str = "") -> bool:
    end = time.time() + timeout
    while time.time() < end:
        if http_path:
            if port_open(port) and http_ok(port, http_path, marker=marker):
                return True
        elif port_open(port):
            return True
        time.sleep(0.25)
    return False


def wait_ports(targets: list[tuple[int, float, str, str]]) -> None:
    """并行等待多个端口就绪。

    这些端口互不相关，串行等最坏要 60 + 20×3 = 120 秒；并行后只花最慢的那一个。
    """
    threads = []
    for port, timeout, http_path, marker in targets:
        th = threading.Thread(target=wait_port,
                              args=(port, timeout, http_path, marker), daemon=True)
        th.start()
        threads.append(th)
    for th in threads:
        th.join()


def preflight() -> int:
    print("=" * 64)
    print("  FrameLift 一键启动本地端口")
    print("=" * 64)
    print("发布包：%s" % APP_DIR)
    print("Python：%s" % PY)
    if not PY.is_file():
        print("[x] 找不到便携 Python：%s" % PY)
        return 1
    ffmpeg = APP_DIR / "ffmpeg" / "ffmpeg.exe"
    if not ffmpeg.is_file():
        print("[!] 缺少 ffmpeg：%s（视频抠像会失败，图片抠图不受影响）" % ffmpeg)
    for name in ("u2net.onnx", "rvm_resnet50_fp32.onnx"):
        p = SERVICES_DIR / "models" / name
        if not p.is_file():
            print("[!] 缺少抠图模型：%s" % p)
    print("端口：", ", ".join("%s" % p for _, p, _path, _marker in service_rows()))
    print("=" * 64)
    return 0


def check_runtime_deps(say=print) -> None:
    """诊断用：只在有服务没就绪时调用，发布包内已带依赖，不自动联网安装。"""
    if not PY.is_file():
        return
    code = "import pydantic_settings; import onnxruntime; import rembg; import PIL; print('deps ok')"
    try:
        r = subprocess.run([str(PY), "-c", code], capture_output=True, text=True,
                           encoding="utf-8", errors="replace", timeout=60)
        if r.returncode == 0:
            say("[ok] Python 运行依赖检查通过")
        else:
            say("[!] Python 运行依赖检查失败（退出码 %s）：" % r.returncode)
            detail = ((r.stderr or "") + (r.stdout or "")).strip()[-800:]
            if detail:
                say(detail)
            say("    可在发布包目录执行：")
            say("    torch_interp\\python\\python.exe -m pip install pydantic-settings onnxruntime rembg pillow numpy")
    except subprocess.TimeoutExpired:
        say("[!] Python 运行依赖检查超时（60s，首次冷启动导入 rembg 可能较慢，可重试）")
    except Exception as e:
        say("[!] 依赖检查异常：%s" % e)
    try:
        r = subprocess.run(
            [str(PY), "-c", "import torch; print('CUDA=' + str(torch.cuda.is_available()))"],
            capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=60)
        line = ((r.stdout or "") + (r.stderr or "")).strip()
        if "CUDA=True" in line:
            say("[ok] PyTorch CUDA 可用")
        else:
            say("[!] PyTorch 未检测到 CUDA；抠图会退回 CPU，速度会明显变慢")
            if line:
                say("    " + line.splitlines()[-1][:300])
    except Exception as e:
        say("[!] CUDA 检查异常：%s" % e)


def start_services(restart: bool) -> bool:
    if not START_SERVICES.is_file():
        print("[x] 找不到 %s" % START_SERVICES)
        return False
    matte_port = service_config()["matte"]
    # 已在运行且健康就直接跳过，不再白起一个 Python 子进程跑 start_services.py
    if not restart and http_ok(matte_port, "/health", timeout=0.5):
        print("\n[ok] %d 抠图服务已在运行，跳过启动" % matte_port)
        return True
    cmd = [str(PY), str(START_SERVICES)]
    if restart:
        cmd.append("--restart")
    print("\n启动/检查 %d 抠图服务 …" % matte_port)
    try:
        proc = subprocess.Popen(cmd, cwd=str(SERVICES_DIR), text=True,
                                encoding="utf-8", errors="replace",
                                stdin=subprocess.DEVNULL,
                                stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    except Exception as e:
        print("[x] 无法启动 %s：%s" % (START_SERVICES.name, e))
        return False

    # 逐行转发子进程输出：原来 capture_output 要等全部结束才打印，服务启动的
    # 十几到几十秒里屏幕一片空白，用户会以为卡死并重复双击。
    timed_out = [False]

    def _kill() -> None:
        timed_out[0] = True
        try:
            proc.kill()
        except Exception:
            pass

    killer = threading.Timer(600, _kill)
    killer.daemon = True
    killer.start()
    try:
        for line in proc.stdout:
            line = line.rstrip()
            if line:
                print("  " + line)
    except Exception:
        pass
    finally:
        killer.cancel()
    try:
        rc = proc.wait(timeout=30)
    except Exception:
        rc = -1
    if timed_out[0]:
        print("[x] 服务启动超时（600s）；请查看 %s\\logs" % SERVICES_DIR)
        return False
    if rc != 0:
        # 输出已经逐行转发过了，这里只补一句结论，不再重复贴日志
        print("[x] 启动脚本退出码 %s（上面就是它的输出）" % rc)
    return rc == 0


def start_main(say=print) -> str:
    if http_ok(7860, "/", timeout=0.5, marker="FrameLift Studio"):
        return "already"
    # 源码模式：改完 ui_server.py / ui.html 想立刻生效、又不想重新打包 exe 时用
    #   一键启动全部服务.bat --source
    #   或  set AIUP_UI_SOURCE=1
    if True:  # 主程序统一走本地源码
        src = APP_DIR / "ui_server.py"
        py = APP_DIR / "torch_interp" / "python" / "python.exe"
        if src.is_file() and py.is_file():
            env = os.environ.copy()
            env["AIUP_NO_BROWSER"] = "1"
            log = APP_DIR / "webui_work" / "ui_source.log"
            try:
                log.parent.mkdir(parents=True, exist_ok=True)
                fh = open(log, "w", encoding="utf-8", errors="ignore")
            except OSError:
                fh = subprocess.DEVNULL
            try:
                proc = subprocess.Popen([str(py), str(src), "--port", "7860"],
                                        cwd=str(APP_DIR), env=env,
                                        stdin=subprocess.DEVNULL, stdout=fh, stderr=subprocess.STDOUT,
                                        creationflags=CREATE_FLAGS if os.name == "nt" else 0)
            except Exception as e:
                say("[x] 源码模式启动失败：%s" % e)
                return "error"
            say("启动 7860：ui_server.py（源码模式，日志 webui_work\\ui_source.log）")
            # 0.25s 轮询，就绪立刻返回，不再白等 1s 的固定 sleep
            for _ in range(120):
                if http_ok(7860, "/", timeout=0.5, marker="FrameLift Studio"):
                    return "launched"
                rc = proc.poll()
                if rc is not None:
                    say("[x] 源码模式启动后退出，退出码 %s（看 ui_source.log）" % rc)
                    return "exit"
                time.sleep(0.25)
            return "launched"
        say("[x] 找不到 ui_server.py 或内置 Python，无法启动本地服务")
        return "missing"
def edge_executable() -> str | None:
    """Locate Microsoft Edge for the local desktop window shell."""
    candidates = [
        shutil.which("msedge.exe"),
        os.path.join(os.environ.get("ProgramFiles", ""),
                     "Microsoft", "Edge", "Application", "msedge.exe"),
        os.path.join(os.environ.get("ProgramFiles(x86)", ""),
                     "Microsoft", "Edge", "Application", "msedge.exe"),
        os.path.join(os.environ.get("LOCALAPPDATA", ""),
                     "Microsoft", "Edge", "Application", "msedge.exe"),
    ]
    for item in candidates:
        if item and os.path.isfile(item):
            return item
    return None


def open_desktop_window(url: str) -> bool:
    """Open the local UI as a standalone app window, falling back to a browser."""
    edge = edge_executable()
    if not edge:
        return False
    local_appdata = os.environ.get("LOCALAPPDATA") or str(APP_DIR / "webui_work")
    profile = os.path.join(local_appdata, "FrameLiftStudio", "EdgeProfile")
    try:
        os.makedirs(profile, exist_ok=True)
        subprocess.Popen(
            [edge, "--app=" + url, "--new-window", "--no-first-run",
             "--no-default-browser-check", "--user-data-dir=" + profile],
            cwd=str(APP_DIR), stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
            creationflags=CREATE_FLAGS if os.name == "nt" else 0,
            close_fds=True,
        )
        print("已打开 FrameLift Studio 桌面窗口（Edge 应用模式）")
        return True
    except Exception as e:
        print("[!] 桌面窗口启动失败，回退浏览器：%s" % e)
        return False


def print_status(require_main: bool = True) -> bool:
    rows = service_rows(include_main=require_main)

    # HTTP 就绪并行探测：串行时等待时间会累加，并行后只花最慢的那一个。
    # 结果按下标存（不用端口做键：端口被用户改重复时不会互相覆盖）。
    results: dict[int, tuple[str, bool]] = {}

    def _probe(idx: int, port: int, http_path: str, marker: str) -> None:
        ok = http_ok(port, http_path, timeout=1.0, marker=marker)
        results[idx] = ("已就绪" if ok else "未就绪", ok)

    threads = [threading.Thread(target=_probe,
                                args=(i, port, http_path, marker), daemon=True)
               for i, (_name, port, http_path, marker) in enumerate(rows)]
    for th in threads:
        th.start()
    for th in threads:
        th.join()

    print("\n端口状态")
    print("-" * 46)
    all_ok = True
    for i, (name, port, _http_path, _marker) in enumerate(rows):
        state, ok = results.get(i, ("未知", False))
        all_ok = all_ok and ok
        print("  %-16s %-6s %s" % (name, port, state))
    print("-" * 46)
    return all_ok


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--status", action="store_true", help="只检查，不启动")
    ap.add_argument("--restart", action="store_true", help="重启 8191 抠图服务")
    ap.add_argument("--no-browser", action="store_true", help="不打开界面窗口")
    ap.add_argument("--browser", action="store_true", help="使用普通浏览器打开，而不是桌面窗口")
    ap.add_argument("--desktop", action="store_true", help="使用独立桌面窗口（默认）")
    ap.add_argument("--no-main", action="store_true", help="只启动 8191 抠图服务")
    ap.add_argument("--source", action="store_true", help="7860 用 ui_server.py 源码启动（start_main 里读取）")
    args = ap.parse_args()

    if preflight() != 0:
        return 1
    if args.status:
        ok = print_status(require_main=not args.no_main)
        return 0 if ok else 1

    # 7860 与 8191 互不依赖：并行启动，总耗时取较慢的那个，而不是两者相加。
    # 7860 的提示先缓存，等 8191 的启动日志打完再统一输出，避免两路文字交错。
    main_lines: list[str] = []
    main_result: dict[str, str] = {}

    def _run_main() -> None:
        main_result["state"] = start_main(say=main_lines.append)

    if args.no_main:
        print("跳过 7860 主程序（--no-main）")
        services_ok = start_services(args.restart)
        main_state = "skipped"
    else:
        main_th = threading.Thread(target=_run_main, daemon=True)
        main_th.start()
        services_ok = start_services(args.restart)
        main_th.join(timeout=90)
        main_state = main_result.get("state", "error")
        for _line in main_lines:
            print(_line)

    # 主程序可能比服务慢，单独再等一次，避免误报（多个端口并行等，不叠加超时）
    waits = []
    if not args.no_main and not http_ok(7860, "/", timeout=0.5,
                                        marker="FrameLift Studio"):
        waits.append((7860, 60.0, "/", "FrameLift Studio"))
    for _name, port, http_path, marker in service_rows(include_main=False):
        waits.append((port, 20.0, http_path, marker))
    wait_ports(waits)

    ok = print_status(require_main=not args.no_main) and services_ok
    if not ok:
        # 只有真的没就绪时才跑依赖自检（首次导入 rembg/torch 要十几秒）。
        # 服务都在线时跳过：既避免启动被无谓拖慢，也不会再出现「服务正常却报依赖失败」。
        print("\n依赖自检（诊断）：")
        check_runtime_deps(print)
    if ok:
        if not args.no_browser and not args.no_main:
            url = "http://127.0.0.1:7860/"
            if args.browser:
                try:
                    webbrowser.open(url)
                except Exception:
                    pass
            elif not open_desktop_window(url):
                try:
                    webbrowser.open(url)
                except Exception:
                    pass
        if args.no_main:
            print("\n本地抠图服务已就绪；7860 主程序按 --no-main 跳过。")
        else:
            print("\n全部本地服务已就绪：http://127.0.0.1:7860")
        print("服务日志：%s\\logs" % SERVICES_DIR)
        return 0
    print("\n有端口或本地服务没有完全就绪。")
    if not services_ok:
        print("先看 %s\\logs 下的日志；如果端口都开着，重点查依赖和 CUDA。" % SERVICES_DIR)
        print("抠图报错对照 AI抠图_错误排查.md。")
    if main_state == "exit":
        print("7860 主程序启动后立即退出，请查看 webui_work\\logs 中的错误日志。")
    elif main_state == "missing":
        print("找不到本地源码入口：请确认发布包完整。")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())


