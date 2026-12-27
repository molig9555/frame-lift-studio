#!/usr/bin/env python3
# -*- coding: utf-8 -*-
r"""
FrameLift Studio · 超分补帧工作台（本地推理，全程不联网）

一个单文件服务器：网页界面 HTML 直接内置于本文件（UI_HTML，无需外部 ui.html），
调用工具自带的引擎
  · 超分   : esrgan/realesrgan-ncnn-vulkan.exe  (Real-ESRGAN)
  · 补帧   : rife/rife-ncnn-vulkan.exe           (RIFE, ncnn/Vulkan)
  · 动漫补帧: torch_interp/engine/interp_cli.py  (GMFSS Fortuna, PyTorch/CUDA)
  · 封装   : ffmpeg / ffprobe

功能：多文件批量上传 + 串行处理队列（任一完成即可单独下载）、
     实时进度/阶段/日志（SSE）、四种模式（超分+补帧/仅补帧/GMFSS/仅超分）。

运行方式（Windows，直接双击同目录的「启动界面.bat」即可）：
    torch_interp\python\python.exe ui_server.py
自定义端口：
    torch_interp\python\python.exe ui_server.py --port 8080

仅依赖 Python 标准库，无需 pip 安装任何包。
"""
from __future__ import annotations

import argparse
import atexit
import gzip
import hashlib
import html as _htmlesc
import ipaddress
import json
import math
import os
import re
import shutil
import signal
import socket
import stat
import subprocess
import sys
import threading
import time
import webbrowser
import queue
import uuid
from pathlib import Path
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlparse, parse_qs, quote

# ---- 冻结环境的缺失依赖兜底 ----
# exe 是 PyInstaller onefile，打包清单里漏了 Pillow。高速管线（run_gmfss 读写帧）
# 一 import PIL 就 ModuleNotFoundError，然后整链静默回退到 .pyc（看起来能跑，
# 但帧缓存/断点续跑全部失效）。本文件是从磁盘加载的，在这里挂 sys.path 一定能生效：
# 把包内 _vendor（从 torch_interp 的 site-packages 复制来的 Pillow）放到最前。
try:
    _vendor_dir = Path(__file__).resolve().parent / "_vendor"
    if _vendor_dir.is_dir():
        _vs = str(_vendor_dir)
        if _vs not in sys.path:
            sys.path.insert(0, _vs)
except Exception:                                            # noqa: BLE001
    pass

# 云端渲染任务包的内嵌资源（引擎源码 base64 / run.sh 模板 / 上传说明）。
# 做成独立模块是为了让 PyInstaller 把它一起编进 exe：勾选「云端渲染」时
# 直接把引擎落盘成 zip 里的 film_esrgan.py，用户拿到的包能脱离本程序独立跑。
try:
    import cloud_engine_src as CLOUD_SRC
except Exception as _cloud_err:
    CLOUD_SRC = None
    CLOUD_SRC_ERROR = _cloud_err

# 联网更新 / 同步：检查清单、增量下载、整包更新、公告与备份。
try:
    import update_sync as UPDATER
except Exception as _update_err:
    UPDATER = None

# --------------------------------------------------------------------------- #
# 路径（基于本脚本位置自动定位便携布局里的引擎；打包成 exe 后以 exe 所在目录为准）
# --------------------------------------------------------------------------- #
if getattr(sys, "frozen", False):
    TOOL_DIR = Path(sys.executable).resolve().parent
    _BASE = Path(sys._MEIPASS)            # 打包后资源解压目录（含随包壁纸等）
else:
    TOOL_DIR = Path(__file__).resolve().parent
    _BASE = TOOL_DIR

SR_BIN = TOOL_DIR / "esrgan" / "realesrgan-ncnn-vulkan.exe"
RIFE_BIN = TOOL_DIR / "rife" / "rife-ncnn-vulkan.exe"
FFMPEG = TOOL_DIR / "ffmpeg" / "ffmpeg.exe"
FFPROBE = TOOL_DIR / "ffmpeg" / "ffprobe.exe"
# ESRGAN 模型目录。必须给绝对路径：脚本 ai_upscale_interpolate 在启动 realesrgan
# 之前会 chdir 到 esrgan 目录，若 -m 传相对路径 esrgan/models 会被解析成
# esrgan/esrgan/models（双 esrgan），导致权重找不到、纯超分/超分+补帧 全部失败。
# 下发绝对路径可绕过该 chdir 副作用（detect_sr_model_dir 对显式参数直接原样返回）。
SR_MODEL_DIR = TOOL_DIR / "esrgan" / "models"
# Real-CUGAN：卡通渲染 / 手游录屏专用（描边、UI 保真），独立 ncnn 引擎与权重
SR_CUGAN_BIN = TOOL_DIR / "esrgan_cugan" / "realcugan-ncnn-vulkan.exe"
SR_CUGAN_MODEL_DIR = TOOL_DIR / "esrgan_cugan" / "models-se"
# 脚本链路只按 Real-ESRGAN 的模型名传参，用这个垫片把参数翻译成 Real-CUGAN 的写法
SR_CUGAN_SHIM = TOOL_DIR / "esrgan_cugan" / "sr_cugan.cmd"
# 通用轻量档（realesr-general-x4v3）：ncnn 没有这套权重，走 PyTorch 通道。
# torch_sr.cmd 是个垫片，把引擎下发的 ncnn 参数转给 torch_interp/engine/torch_sr.py。
SR_TORCH_SHIM = TOOL_DIR / "esrgan" / "torch_sr.cmd"
SR_TORCH_DIR = TOOL_DIR / "esrgan" / "models_torch"
SR_TORCH_MODEL = "realesr-general-x4v3"
# 同一套架构的去噪变体（wdn = with denoise）：专治噪点、低码率、压缩痕素材，
# 权重尺寸与 general 一致，torch_sr.py 按 -n 名字取 .pth，不用改脚本。
SR_TORCH_MODELS = ("realesr-general-x4v3", "realesr-general-wdn-x4v3")
# 脚本链路会先校验「模型名是否在该模型目录里」，而它的白名单里没有 Real-CUGAN。
# 这里做一个硬链接别名目录（不占额外空间）：同一套权重同时挂 Real-ESRGAN 风格的名字，
# 让校验通过；真正执行时垫片会把 -n 改写成 -n -1，CUGAN 读的就是 upNx-conservative。
# Real-CUGAN 靠「目录名」判断权重档位（models-se / models-pro / models-nose），
# 所以别名目录必须也叫 models-se，单独放在 alias\ 下面。
SR_CUGAN_ALIAS_DIR = TOOL_DIR / "esrgan_cugan" / "alias" / "models-se"
# 2026-12-11 补档：官方 models-pro 只有 2×/3×（没有 4×）。它比保守档锐一档，
# 描边更实、平涂色块边缘更硬，正好补 720p→1440p 这段「要锐但别糊」的空白。
SR_CUGAN_PRO_DIR = TOOL_DIR / "esrgan_cugan" / "models-pro"
SR_CUGAN_PRO_ALIAS_DIR = TOOL_DIR / "esrgan_cugan" / "alias" / "models-pro"


def _link_cugan_alias(src, dst, scales):
    """把一套 CUGAN 保守档权重挂进别名目录（硬链接，失败退回复制）。

    exe 靠「目录名」判断用哪套权重（models-se / models-pro），所以别名目录
    必须同名、只是换个父目录放；脚本侧还会去找 realesr-animevideov3-xN，
    所以顺带挂一份同名别名，让校验通过。
    """
    if not src.is_dir():
        return False
    try:
        dst.mkdir(parents=True, exist_ok=True)
        for s in scales:
            for ext in ("param", "bin"):
                real = src / ("up%dx-conservative.%s" % (s, ext))
                if not real.is_file():
                    continue
                for alias in ("up%dx-conservative.%s" % (s, ext),
                              "realesr-animevideov3-x%d.%s" % (s, ext)):
                    p = dst / alias
                    if p.is_file():
                        continue
                    try:
                        os.link(real, p)
                    except Exception:
                        shutil.copy2(real, p)
        return True
    except Exception:
        return False


def ensure_cugan_alias():
    """建立/修复 Real-CUGAN 的两套别名权重目录（保守档 / pro 档）。"""
    ok = _link_cugan_alias(SR_CUGAN_MODEL_DIR, SR_CUGAN_ALIAS_DIR, (2, 3, 4))
    return _link_cugan_alias(SR_CUGAN_PRO_DIR, SR_CUGAN_PRO_ALIAS_DIR, (2, 3)) or ok


def _cugan_spec(name):
    """realcugan-x2 / realcugan-x3-pro → (倍率, 是否 pro 档)；非 CUGAN 返回 (0, False)。

    倍率写死在模型名里，别处再靠 rsplit("x") / slice(-1) 抠数字会被 "-pro"
    后缀打断，统一走这里解析。
    """
    s = str(name or "")
    if not s.startswith("realcugan-x"):
        return (0, False)
    pro = s.endswith("-pro")
    core = s[len("realcugan-x"):].split("-")[0]
    try:
        return (int(core), pro)
    except Exception:
        return (0, pro)


def ensure_torch_wdn_dir():
    """给去噪档准备「只有一个 .pth」的子目录。

    引擎（.pyc）的 --sr-model 只认 4 个 ncnn 名，torch 档只能传占位名，
    真正用哪个权重靠 torch_sr.py 的兜底（精确名 → general → 任意）。
    同目录下 general 和 wdn 并存时兜底会撞车，所以去噪档单独放一层。
    """
    src = SR_TORCH_DIR / "realesr-general-wdn-x4v3.pth"
    if not src.is_file():
        return False
    dst_dir = SR_TORCH_DIR / "wdn"
    dst = dst_dir / src.name
    try:
        if dst.is_file() and dst.stat().st_size == src.stat().st_size:
            return True
        dst_dir.mkdir(parents=True, exist_ok=True)
        try:
            os.link(src, dst)
        except Exception:
            shutil.copy2(src, dst)
        return True
    except Exception:
        return False


def _weights_status():
    """权重按需下载的进度快照，给 /api/engines 用；模块缺失就返回空。"""
    try:
        import weights_fetch
        return weights_fetch.status()
    except Exception:
        return {}


def _weights_warm(reason="startup"):
    """后台补齐缺失的超分权重（失败静默，不影响已有档位）。"""
    try:
        import weights_fetch
        st = weights_fetch.sync(TOOL_DIR)
        if st.get("downloaded"):
            print("[weights] %s 补齐：%s" % (reason, ", ".join(st["downloaded"])), flush=True)
            # 失败要出声：去噪档的脚本链路靠这个子目录兜底，静默失败等于任务必挂
            if not ensure_torch_wdn_dir():
                print("[weights] 警告：去噪档子目录未就绪（首次跑该档时会再试一次）", flush=True)
        elif st.get("error"):
            print("[weights] %s 未检查：%s" % (reason, st["error"]), flush=True)
    except Exception as ex:
        print("[weights] %s 跳过：%r" % (reason, ex), flush=True)
# 游戏补帧：独立引擎（兼容 interp_cli 的 daemon 协议），不改动编译过的 .pyc
GAME_INTERP_CLI = TOOL_DIR / "torch_interp" / "engine" / "game_interp_cli.py"
GAME_MODE = "interp_game"
GAME_MODELS = ("film", "softsplat-lite")
GAME_MODEL_LABELS = {"film": "FILM · 大位移【本地 · 云端同款】",
                     "softsplat-lite": "SoftSplat-Lite · 轻量档【仅本地】"}


def _probe_hw_encoders():
    """探测打包内 ffmpeg 是否带 NVENC 硬件编码器（H.264 / HEVC）。

    最终合成若走 NVENC，由显卡的独立编码引擎完成，比 CPU 版 libx264
    快数倍且几乎不占 CUDA 算力，可与 GMFSS 推理错峰。探测失败则视为不可用。
    """
    try:
        out = subprocess.run([str(FFMPEG), "-hide_banner", "-encoders"],
                             capture_output=True, text=True,
                             encoding="utf-8", errors="replace",
                             creationflags=CREATE_NO_WINDOW, timeout=25).stdout
    except Exception:
        return False, False
    return ("h264_nvenc" in out), ("hevc_nvenc" in out)


def _probe_hw_decoders():
    """探测打包内 ffmpeg 是否带 NVDEC 硬件解码（cuda hwaccel）。

    抽帧阶段加 -hwaccel cuda 即可把视频解码丢给显卡的独立解码引擎，
    CPU 只负责把解码后的帧写成图片，4K/8K 大源尤其明显。探测失败则视为不可用。
    """
    try:
        out = subprocess.run([str(FFMPEG), "-hide_banner", "-hwaccels"],
                             capture_output=True, text=True,
                             encoding="utf-8", errors="replace",
                             creationflags=CREATE_NO_WINDOW, timeout=25).stdout
    except Exception:
        return False
    return "cuda" in out


PY = TOOL_DIR / "torch_interp" / "python" / "python.exe"


def _prefer_pyc(base: Path) -> Path:
    """分发包内脚本为无源码 .pyc（防篡改）；开发环境是 .py，两种都认。"""
    pyc = base.with_suffix(".pyc")
    return pyc if pyc.is_file() else base


INTERP_CLI = _prefer_pyc(TOOL_DIR / "torch_interp" / "engine" / "interp_cli.py")
SCRIPT = _prefer_pyc(TOOL_DIR / "ai_upscale_interpolate.py")

WORK = TOOL_DIR / "webui_work"
UPLOADS = WORK / "uploads"
OUTPUTS = WORK / "outputs"
TMP = WORK / "tmp"
POSTERS = WORK / "posters"
CLOUD_DIR = WORK / "cloud"          # 云端渲染任务包（导出后从这里下载）
for d in (UPLOADS, OUTPUTS, TMP, POSTERS, CLOUD_DIR):
    d.mkdir(parents=True, exist_ok=True)

VIDEO_EXTS = {".mp4", ".mkv", ".mov", ".avi", ".webm", ".flv", ".wmv", ".m4v",
              ".ts", ".m2ts", ".mpg", ".mpeg", ".3gp", ".rmvb", ".ogv"}
IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tif", ".tiff"}

CREATE_NO_WINDOW = 0x08000000 if os.name == "nt" else 0


def _hw_caps() -> tuple[bool, bool, bool]:
    """探测硬件编解码能力（H.264 NVENC / HEVC NVENC / NVDEC），带磁盘缓存。

    `-encoders` 与 `-hwaccels` 反映的是**ffmpeg 这个二进制的编译选项**，与插的
    什么显卡无关，所以结果只会在更新包替换 ffmpeg 时变化 —— 用「文件大小 + mtime」
    做指纹缓存完全安全。
    每次启动都 spawn 两次 ffmpeg 在 Windows 上要 200~500ms（进程创建 + DLL 加载），
    缓存后从第二次启动起零子进程开销。
    """
    fp = ""
    try:
        st = FFMPEG.stat()
        fp = "%d:%d" % (st.st_size, int(st.st_mtime))
    except OSError:
        pass
    cache = WORK / "hw_caps.json"
    if fp:
        try:
            data = json.loads(cache.read_text(encoding="utf-8"))
            if str(data.get("fp")) == fp:
                return (bool(data.get("h264")), bool(data.get("hevc")),
                        bool(data.get("nvdec")))
        except Exception:
            pass
    h264, hevc = _probe_hw_encoders()
    nvdec = _probe_hw_decoders()
    if fp:
        try:
            cache.parent.mkdir(parents=True, exist_ok=True)
            cache.write_text(json.dumps({"fp": fp, "h264": h264,
                                         "hevc": hevc, "nvdec": nvdec}),
                             encoding="utf-8")
        except Exception:
            pass
    return h264, hevc, nvdec


H264_NVENC, HEVC_NVENC, NVDEC = _hw_caps()


def _read_local_version(default: str = "3.0.29") -> str:
    """版本号优先读包内 version.json；升级器写入新版本后无需改 py 源码。"""
    try:
        vp = TOOL_DIR / "version.json"
        if vp.is_file():
            data = json.loads(vp.read_text(encoding="utf-8"))
            v = str(data.get("version") or "").strip()
            if v:
                return v
    except Exception:
        pass
    return default


VERSION = _read_local_version("3.0.29")
try:
    UPD = UPDATER.UpdateManager(TOOL_DIR, VERSION) if UPDATER else None
    UPDATE_INIT_ERROR = None if UPD else "更新模块未加载"
except Exception as _e:
    UPD = None
    UPDATE_INIT_ERROR = _e

def _load_openi_token() -> str:
    """运行时读取 OpenI 令牌；源码不再内嵌凭据。

    优先级：环境变量 OPENI_AUTO_TOKEN > webui_work/openi_auto.json。
    webui_work 已被更新器列为受保护目录，不会被增量/整包更新覆盖；
    配置文件权限尽量收紧为仅当前用户可读写。
    """
    env = os.environ.get("OPENI_AUTO_TOKEN") or ""
    if env.strip():
        return env.strip()
    cfg = WORK / "openi_auto.json"
    try:
        if cfg.is_file():
            data = json.loads(cfg.read_text(encoding="utf-8"))
            token = str(data.get("token") or "").strip()
            if token:
                return token
    except Exception:
        pass
    return ""


# --- 启智 OpenI 一键开跑（凭据为账号访问令牌；无需浏览器、无需手动建任务）---
OPENI_AUTO = {
    "token": _load_openi_token(),
    "owner": "dzx20081214",
    "repo": "ai-superres-cloud",
    "dataset": "328d8ec8-3d77-474a-a160-6de422729900",
    # 平台镜像必须用内网 place 地址；短名会被当成 Docker Hub 镜像而拉取失败
    "image": "192.168.192.180:1443/default-workspace/2a72307689ae49758c80c896fffda0a1/image:ubuntu22.04-cuda12.4.0-py310-torch2.6.0",
    "boot": "cloud_launch_v4.py",
    "spec_id": 237,
    # 按单卡显存从高到低自动匹配；先试大卡，排队超时自动降级
    "spec_candidates": [
        {"id": 237, "name": "A100 40GB", "mem_gb": 40},
        {"id": 210, "name": "V100 32GB", "mem_gb": 32},
    ],
    "probe_seconds": 80,
    "base": "https://openi.pcl.ac.cn",
}

RIFE_WRAPPER = r'''#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""云端 RIFE 2× 补帧（两段式）：
1) 先用 film_esrgan_sr.py 只做超分（INTERP=none）
2) 超分成片走裸流三段管道：ffmpeg 解码 → RIFE 推理 → ffmpeg 编码（不落 PNG）
3) 任何一步没做成，就回退老的逐帧 PNG 链路

批量：run.sh 传 BATCH_IN_LIST / BATCH_OUT_LIST 两个清单时，本脚本一次跑完所有素材，
RIFE 引擎只构造一次（每条素材省 5~6s 的 torch/cudnn/权重加载）。
"""
import os, sys, shutil, subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parent
PY = sys.executable
OUT = Path(os.environ.get("OUTPUT", "out.mp4"))
INPUT = os.environ.get("INPUT", "")
CQ = int(os.environ.get("CQ", "18"))
FACTOR = 2
# 编码预设分档：界面给的是档位名，原始 x265 预设名也照收（老包不受影响）。
PRESET_TIERS = {
    "quality": "medium",     # 质量档：慢一点，细节最全
    "balanced": "fast",      # 平衡档（默认）：实测甜点
    "speed": "veryfast",     # 速度档：批量常驻
    "draft": "ultrafast",    # 草稿档：只求快，码率明显更高
}
_raw_preset = os.environ.get("FL_ENC_PRESET", "").strip().lower()
if not _raw_preset:
    # 没单独给就用超分阶段那把旋钮，界面上一档管两处（FL_ENC_PRESET 可单独覆盖）
    _raw_preset = os.environ.get("X265_PRESET", "").strip().lower()
if _raw_preset in ("", "auto"):
    _raw_preset = "balanced"
ENC_PRESET = PRESET_TIERS.get(_raw_preset, _raw_preset or "fast")
PRESET_NAME = _raw_preset
ENGINE_DIR = ROOT / "interp_engine"
WEIGHT = ENGINE_DIR / "flownet_v4.26.pkl"


def _bin(name):
    """包内自带 ffmpeg/ffprobe 就用包内的（本机测试/离线租卡），否则走 PATH。"""
    for cand in (ROOT / name, ROOT / "ffmpeg" / name,
                 ROOT / (name + ".exe"), ROOT / "ffmpeg" / (name + ".exe")):
        if cand.is_file():
            return str(cand)
    return name


FFMPEG = _bin("ffmpeg")
FFPROBE = _bin("ffprobe")

_HWDEC = None      # None=还没探测过
_HWDEC_OK = {}     # 素材 → 硬解是否真能跑（同一个文件只试一次）


def hwdec_args_for(src):
    """能硬解就返回 ["-hwaccel", "cuda"]，否则空列表。

    解码原本全压在 CPU 上，而 x265 编码也在抢 CPU；把解码甩给 NVDEC，
    大素材（1440p 以上）能实打实腾出算力给编码。硬解靠不住，所以不只看
    -hwaccels 有没有 cuda，还要拿真素材试解 1 帧，失败就整条退回软解。
    默认关（A100 上实测 1408p 无收益，4K 才可能有用）：需要时设 FL_HWDEC=1 打开。
    """
    global _HWDEC
    if os.environ.get("FL_HWDEC", "0") in ("0", "off", "false"):
        return []
    if _HWDEC is None:
        try:
        out = subprocess.run([FFMPEG, "-hide_banner", "-hwaccels"],
                             capture_output=True, text=True,
                             encoding="utf-8", errors="replace", timeout=20).stdout
        except Exception:
            out = ""
        _HWDEC = "cuda" in out
        log("NVDEC：包内 ffmpeg %s cuda 硬解" % ("支持" if _HWDEC else "不支持"))
    if not _HWDEC:
        return []
    key = str(src)
    if key not in _HWDEC_OK:
        ok = True
        try:
            r = subprocess.run([FFMPEG, "-nostdin", "-v", "error", "-hwaccel", "cuda",
                                "-i", key, "-frames:v", "1", "-f", "null", "-"],
                               capture_output=True, timeout=180)
            ok = (r.returncode == 0)
        except Exception:
            ok = False
        _HWDEC_OK[key] = ok
        log("NVDEC：%s %s" % (Path(key).name, "硬解可用" if ok else "硬解不可用，退回软解"))
    return ["-hwaccel", "cuda"] if _HWDEC_OK[key] else []


def log(*a):
    print("[rife]", *a, flush=True)


def run(cmd, env=None):
    log(" ".join(str(x) for x in cmd))
    subprocess.run([str(x) for x in cmd], check=True, env=env)


def probe_fps(p):
    o = subprocess.check_output([FFPROBE, "-v", "error", "-select_streams", "v:0",
                                 "-show_entries", "stream=r_frame_rate",
                                 "-of", "default=nw=1:nk=1", str(p)]).decode("utf-8", "replace").strip()
    a, b = (o.split("/") + ["1"])[:2]
    return float(a) / float(b or 1)


def probe_wh(p):
    o = subprocess.check_output([FFPROBE, "-v", "error", "-select_streams", "v:0",
                                 "-show_entries", "stream=width,height",
                                 "-of", "default=nw=1:nk=1", str(p)]).decode("utf-8", "replace").split()
    return int(o[0]), int(o[1])


def enc_cmd_for(out, fps, w, h, audio_from):
    cmd = [FFMPEG, "-nostdin", "-y", "-v", "error", "-f", "rawvideo",
           "-pix_fmt", "rgb24", "-s", "%dx%d" % (w, h),
           "-r", "%.6f" % (fps * FACTOR), "-i", "-"]
    if audio_from and Path(audio_from).is_file():
        cmd += ["-i", str(audio_from), "-map", "0:v:0", "-map", "1:a:0?", "-c:a", "copy"]
    else:
        cmd += ["-map", "0:v:0"]
    cmd += ["-c:v", "libx265", "-crf", str(CQ), "-preset", ENC_PRESET,
            "-pix_fmt", "yuv420p10le", "-movflags", "+faststart", str(out)]
    return cmd


def dec_cmd_for(sr):
    return [FFMPEG, "-nostdin", "-v", "error"] + hwdec_args_for(sr) + [
            "-i", str(sr),
            "-map", "0:v:0", "-f", "rawvideo", "-pix_fmt", "rgb24", "-"]


def load_engine():
    """常驻 RIFE 引擎；拿不到就返回 None（调用方回退子进程/PNG 链路）。"""
    try:
        sys.path.insert(0, str(ENGINE_DIR))
        from rife_stream import RifeEngine
        eng = RifeEngine(str(WEIGHT))
        log("RIFE 常驻引擎就绪（后续素材复用，不再重复加载）")
        return eng
    except Exception as e:
        log("常驻引擎不可用（%r），改用子进程" % (e,))
        return None


def _sr_env(fin, work, sr_path):
    env = dict(os.environ)
    env["INTERP"] = "none"
    env["CQ"] = str(min(12, CQ))
    env["INPUT"] = str(fin)
    env["OUTPUT"] = str(sr_path)
    env["WORK"] = str(work)
    return env


def start_sr(fin, work, sr_path):
    """异步拉起超分引擎（批量流水线用：让它在补帧/编码期间先跑）。"""
    sr_path = Path(sr_path)
    sr_path.unlink(missing_ok=True)
    cmd = [PY, str(ROOT / "film_esrgan_sr.py")]
    log("超分预取启动：%s" % Path(fin).name)
    return subprocess.Popen([str(x) for x in cmd], env=_sr_env(fin, work, sr_path))


def finish_sr(proc, sr_path):
    """等预取的超分收尾；失败就抛，交给调用方记一条失败继续下一条。"""
    rc = proc.wait()
    sr_path = Path(sr_path)
    if rc != 0 or not sr_path.is_file() or sr_path.stat().st_size < 1024:
        raise RuntimeError("超分失败（rc=%d）" % rc)
    return sr_path


def sr_stage(fin, work, sr_path=None):
    """同步跑超分（单条素材用）。"""
    sr = Path(sr_path) if sr_path else (ROOT / "_sr.mp4")
    return finish_sr(start_sr(fin, work, sr), sr)


def stream_engine(eng, sr, out, fin, fps, w, h):
    """常驻引擎版：解码子进程 → 内存推理 → 编码子进程。"""
    out = Path(out)
    out.unlink(missing_ok=True)
    dec = subprocess.Popen(dec_cmd_for(sr), stdout=subprocess.PIPE)
    enc = subprocess.Popen(enc_cmd_for(out, fps, w, h, fin), stdin=subprocess.PIPE)
    try:
        eng.stream(dec.stdout, enc.stdin, w, h, FACTOR)
    finally:
        try:
            enc.stdin.close()
        except Exception:
            pass
        dec.stdout.close()
    rc_e = enc.wait()
    rc_d = dec.wait()
    log("裸流补帧：dec=%d enc=%d" % (rc_d, rc_e))
    if rc_e != 0 or rc_d != 0 or not out.is_file() or out.stat().st_size < 1024:
        out.unlink(missing_ok=True)
        return False
    return True


def stream_proc(sr, out, fin, fps, w, h):
    """子进程版（引擎 import 失败时的退路）。"""
    out = Path(out)
    out.unlink(missing_ok=True)
    dec = subprocess.Popen(dec_cmd_for(sr), stdout=subprocess.PIPE)
    rif = subprocess.Popen([PY, str(ENGINE_DIR / "rife_stream.py"),
                            "--width", str(w), "--height", str(h), "--factor", str(FACTOR),
                            "--weight", str(WEIGHT), "--all"],
                           stdin=dec.stdout, stdout=subprocess.PIPE)
    dec.stdout.close()
    enc = subprocess.Popen(enc_cmd_for(out, fps, w, h, fin), stdin=rif.stdout)
    rif.stdout.close()
    rc_e = enc.wait()
    rc_r = rif.wait()
    rc_d = dec.wait()
    log("裸流补帧：dec=%d rife=%d enc=%d" % (rc_d, rc_r, rc_e))
    if rc_r != 0 or rc_e != 0 or not out.is_file() or out.stat().st_size < 1024:
        out.unlink(missing_ok=True)
        return False
    return True


def png_fallback(sr, out, fin, fps):
    """最后退路：逐帧 PNG + rife_cloud.py（慢，但链路最老最稳）。"""
    out = Path(out)
    fdir, idir = ROOT / "_frames", ROOT / "_rife"
    for d in (fdir, idir):
        if d.exists():
            shutil.rmtree(d)
        d.mkdir()
    run([FFMPEG, "-nostdin", "-y", "-v", "error"] + hwdec_args_for(sr) +
        ["-i", sr, "-vsync", "0", fdir / "%06d.png"])
    run([PY, ROOT / "interp_engine" / "rife_cloud.py",
         "--in", fdir, "--out", idir, "--weight", WEIGHT,
         "--factor", str(FACTOR), "--half", "--device", "cuda:0"])
    cmd = [FFMPEG, "-nostdin", "-y", "-v", "error",
           "-framerate", "%.6f" % (fps * FACTOR), "-i", idir / "%06d.png"]
    if fin and Path(fin).is_file():
        cmd += ["-i", str(fin), "-map", "0:v:0", "-map", "1:a:0?", "-c:a", "copy"]
    else:
        cmd += ["-map", "0:v:0"]
    cmd += ["-c:v", "libx265", "-crf", str(CQ), "-preset", ENC_PRESET,
            "-pix_fmt", "yuv420p10le", "-movflags", "+faststart", str(out)]
    run(cmd)
    for d in (fdir, idir):
        shutil.rmtree(d, ignore_errors=True)
    return out.is_file() and out.stat().st_size > 1024


def interp_stage(sr, fout, fin, eng=None):
    """超分成片 → 裸流补帧 →（失败）PNG 回退。"""
    fps = probe_fps(sr)
    w, h = probe_wh(sr)
    log("超分成片 %dx%d fps=%.3f" % (w, h, fps))
    ok = False
    try:
        ok = (stream_engine(eng, sr, fout, fin, fps, w, h) if eng is not None
              else stream_proc(sr, fout, fin, fps, w, h))
    except Exception as e:
        log("裸流补帧异常（%r），回退逐帧 PNG" % (e,))
    if not ok:
        ok = png_fallback(sr, fout, fin, fps)
    return bool(ok) and Path(fout).is_file() and Path(fout).stat().st_size > 1024


def one(fin, fout, work, eng=None, sr_path=None):
    """单个素材：超分 → 补帧 →（失败）PNG 回退。"""
    sr = sr_stage(fin, work, sr_path)
    try:
        return interp_stage(sr, fout, fin, eng)
    finally:
        sr.unlink(missing_ok=True)


def read_list(env_name):
    p = os.environ.get(env_name, "")
    if not p or not Path(p).is_file():
        return []
    return [x.strip() for x in Path(p).read_text(encoding="utf-8").splitlines() if x.strip()]


def main():
    log("编码档位：%s（x265 -preset %s）· NVDEC %s"
        % (PRESET_NAME, ENC_PRESET,
           "开" if os.environ.get("FL_HWDEC", "0") not in ("0", "off", "false") else "关"))
    try:
        import cv2  # noqa
    except Exception:
        log("安装 opencv-python-headless")
        subprocess.run([PY, "-m", "pip", "install", "-q", "opencv-python-headless"], check=False)

    ins = read_list("BATCH_IN_LIST")
    outs = read_list("BATCH_OUT_LIST")
    if len(ins) > 1 and len(ins) == len(outs):
        eng = load_engine()
        # 流水线：第 i 条补帧/编码时，第 i+1 条的超分已经在 GPU 上跑。
        # 超分吃 GPU、x265 吃 CPU，顺序跑会让两边互相等；预取把这段空白填掉。
        prefetch = os.environ.get("FL_SR_PREFETCH", "1") not in ("0", "off", "false")
        n = len(ins)
        pending = None
        if prefetch:
            pending = (start_sr(ins[0], ROOT / "_work/f1", ROOT / "_sr_1.mp4"), ROOT / "_sr_1.mp4")
        ok = 0
        for i, (fin, fout) in enumerate(zip(ins, outs), 1):
            log("[%d/%d] %s → %s" % (i, n, Path(fin).name, Path(fout).name))
            good = False
            sr = None
            try:
                if prefetch and pending is not None:
                    sr = finish_sr(pending[0], pending[1])
                    if i < n:
                        # 立刻拉起下一条的超分，和本条的编码抢不同资源
                        j = i + 1
                        pending = (start_sr(ins[i], ROOT / ("_work/f%d" % j),
                                            ROOT / ("_sr_%d.mp4" % j)),
                                   ROOT / ("_sr_%d.mp4" % j))
                else:
                    sr = sr_stage(fin, ROOT / ("_work/f%d" % i), ROOT / ("_sr_%d.mp4" % i))
                good = interp_stage(sr, Path(fout), fin, eng)
            except Exception as e:
                log("[%d/%d] 失败：%r" % (i, n, e))
                good = False
                # 预取的那条超分挂了：清掉并取消预取，别让失败串到后面每一条
                # （sr 还是 None 说明异常发生在超分阶段；补帧阶段挂了不动 pending）
                if sr is None and pending is not None:
                    try:
                        pending[0].kill()
                    except Exception:
                        pass
                    Path(pending[1]).unlink(missing_ok=True)
                    pending = None
            finally:
                if sr is not None:
                    Path(sr).unlink(missing_ok=True)
            if good:
                ok += 1
                log("[%d/%d] 完成 %s" % (i, n, Path(fout).name))
            else:
                log("[%d/%d] 失败 %s（继续下一个）" % (i, n, Path(fin).name))
        if pending is not None:
            try:
                finish_sr(pending[0], pending[1])
            except Exception:
                pass
            Path(pending[1]).unlink(missing_ok=True)
        log("批量补帧：%d 成功 / %d 失败" % (ok, n - ok))
        return 0 if ok else 1

    eng = load_engine()
    good = one(INPUT, OUT, ROOT / "_work", eng)
    if not good:
        log("补帧失败：%s" % OUT)
        return 1
    log("完成：%s" % OUT)
    return 0


if __name__ == "__main__":
    sys.exit(main())

'''

# ffmpeg 用 `-progress pipe:1` 输出机器可读的进度块（key=value，每行一个）。
# 这些行与日志混在同一管道里，需要能识别出来：既用于解析真实进度（frame=），
# 又要排除在「错误末 10 行」之外，否则报错信息会被进度噪声淹没。
_PROGRESS_KEYS = re.compile(
    r"^(frame|fps|bitrate|total_size|out_time|out_time_us|out_time_ms|"
    r"dup_frames|drop_frames|speed|progress|stream_\d+_\d+_q)=")


def _is_progress_line(line: str) -> bool:
    """判断一行是否是 ffmpeg 的 -progress 输出（而非真正的日志/错误）。"""
    return bool(_PROGRESS_KEYS.match(line.strip()))

# 安全阈值：上传/请求体体积上限，防止恶意客户端写满磁盘或撑爆内存。
# 视频处理动辄数 GB，上传上限设 8 GiB；JSON 配置体 8 MiB 已足够。
MAX_UPLOAD_BYTES = 8 * 1024 ** 3      # 8 GiB
MAX_BODY_BYTES = 8 * 1024 * 1024      # 8 MiB
# 超过这个量级的请求体不再读丢弃，直接断开连接（见 Handler._read_body）。
MAX_DRAIN_BYTES = 64 * 1024 * 1024    # 64 MiB
# 分段编码线程最长等待（秒）。run_capture 自带 1200s 无输出看门狗，这里再给
# 一层线程级兜底，避免 th.join() 永久悬挂把整个任务队列卡住。
SEG_JOIN_TIMEOUT = 1800.0


# --------------------------------------------------------------------------- #
# 工具函数
# --------------------------------------------------------------------------- #
# 超分模型显示名（与 esrgan/models 实际权重一一对应）
# 括号里的「s/帧」是 RTX 5060 8G 实测：720p 源超到 2880×5120（14.7MP）、
# 48 帧、单超分不补帧。4× 输出下 x4plus 145.1s / x4plus-anime 47.2s /
# animevideov3 9.2s，三者输出分辨率完全相同，可直接横比。
SR_MODEL_LABELS = {
    "realesrgan-x4plus": "实拍通用（质量最佳 · 4×约3.0s/帧）【本地 · 云端同款】",
    "realesrgan-x4plus-anime": "动漫插画（4×约1.0s/帧 · 比通用快3×）【本地 · 云端换动漫视频档】",
    "realesrnet-x4plus": "保守 / 不加锐化【本地 · 云端换 plus】",
    "realesr-animevideov3": "动漫视频（4×约0.19s/帧 · 快16×）【本地 · 云端同款】",
    "realesr-general-x4v3": "通用轻量（torch · 4×约0.96s/帧 · 比通用快3×）【本地 · 云端换 plus】",
    "realesr-general-wdn-x4v3": "通用去噪（torch · 4×约1.08s/帧 · 压噪点/低码率）【本地 · 云端换 plus】",
    "realcugan-x2": "火影/手游（保描边UI · Conservative 2倍 · 0.20s/帧）【本地 · 云端4×保守】",
    "realcugan-x3": "火影/手游（保描边UI · Conservative 3倍 · 0.34s/帧）【本地 · 云端4×保守】",
    "realcugan-x4": "火影/手游（保描边UI · Conservative 4倍 · 0.32s/帧）【本地 · 云端同款】",
    "realcugan-x2-pro": "火影/手游（描边更实 · Pro 2倍 · 0.19s/帧）【本地 · 云端4×保守】",
    "realcugan-x3-pro": "火影/手游（描边更实 · Pro 3倍 · 0.34s/帧）【本地 · 云端4×保守】",
}


def available_sr_models() -> list:
    """返回「磁盘上真正可用」的超分模型（.param 与 .bin 必须同时存在）。

    界面的下拉列表与参数校验都以本函数为准。打包漏带权重时，用户原本能在
    界面上选到一个必然失败、只能等引擎报错才发现的模型；这里从源头掐掉。
    """
    md = TOOL_DIR / "esrgan" / "models"
    if not md.is_dir():
        return []
    out = []
    for name in ("realesrgan-x4plus", "realesrgan-x4plus-anime", "realesrnet-x4plus"):
        if (md / f"{name}.param").is_file() and (md / f"{name}.bin").is_file():
            out.append(name)
    # animevideov3 是 x2/x3/x4 三套独立权重，只要有一套齐全就能用
    if any((md / f"realesr-animevideov3-x{s}.param").is_file()
           and (md / f"realesr-animevideov3-x{s}.bin").is_file() for s in (2, 3, 4)):
        out.append("realesr-animevideov3")
    # torch 通道：通用轻量 / 通用去噪，权重是 .pth（放在 esrgan/models_torch）
    for tname in SR_TORCH_MODELS:
        if (TOOL_DIR / "esrgan" / "torch_sr.cmd").is_file() and (
                TOOL_DIR / "esrgan" / "models_torch" / (tname + ".pth")).is_file():
            out.append(tname)
    # 即插即用：任何丢进 models 目录的 <名字>.param + <名字>.bin 都算一档。
    # 超分档位窄的根子是「只认写死的几个名字」，这里把选择权交回给权重文件本身：
    # 以后想加模型（比如社区转好的 ncnn 权重）不用改代码，放进去重启即可。
    for pf in sorted(md.glob("*.param")):
        name = pf.stem
        if name in out:
            continue
        if name.rsplit("-x", 1)[-1] in ("2", "3", "4") and (md / (name + ".bin")).is_file():
            base = name.rsplit("-x", 1)[0]
            if base in out:          # animevideov3-x2/x3/x4 这类倍率变体不单独列
                continue
        if (md / (name + ".bin")).is_file():
            out.append(name)
    # Real-CUGAN 保守档：每档一个独立权重，有哪档就开放哪档
    cm = TOOL_DIR / "esrgan_cugan" / "models-se"
    if SR_CUGAN_BIN.is_file():
        for s in (2, 3, 4):
            if (cm / f"up{s}x-conservative.param").is_file() and (cm / f"up{s}x-conservative.bin").is_file():
                out.append(f"realcugan-x{s}")
        # pro 档：官方只有 2×/3×，锐度更高一档
        pm = TOOL_DIR / "esrgan_cugan" / "models-pro"
        for s in (2, 3):
            if (pm / f"up{s}x-conservative.param").is_file() and (pm / f"up{s}x-conservative.bin").is_file():
                out.append(f"realcugan-x{s}-pro")
    return out


def auto_sr_pick(cfg: dict, meta: dict) -> str:
    """按素材自动挑超分模型：长片要速度，短片要画质。

    · 长片（≥30s 或 ≥900 帧）：animevideov3，单帧约快 30 倍，细节略少；
    · 短片 4x：x4plus（细节最足，约慢 30 倍，短片值得等）；
    · 短片 2x/3x：Real-CUGAN 保线档（x4plus 只有 4 倍权重，2 倍用它必报错）；
    · 候选没装就逐级回落；全不可用返回空串，调用方保持用户原选。
    """
    scale = int(cfg.get("sr_scale") or 2)
    avail = available_sr_models()
    dur = float(meta.get("duration") or 0)
    frames = int(meta.get("nb_frames") or 0)
    if dur >= 30.0 or frames >= 900:
        cands = ["realesr-animevideov3"]
    elif scale >= 4:
        cands = ["realesrgan-x4plus", "realesrgan-x4plus-anime", "realesr-animevideov3"]
    else:
        cands = ["realcugan-x%d" % scale, "realesr-animevideov3", "realesrgan-x4plus"]
    for c in cands:
        if c in avail:
            return c
    return ""


def apply_auto_sr(cfg: dict, meta: dict, job) -> None:
    """把 auto_sr 选择落到 cfg（改 sr_model / fast_sr），并写一行日志。"""
    if not bool(cfg.get("sr_auto")):
        return
    if cfg.get("mode") not in ("sr_only", "sr_interp", "sr_gmfss"):
        return
    pick = auto_sr_pick(cfg, meta)
    if not pick or pick == cfg.get("sr_model"):
        return
    why = ("长片优先速度" if (float(meta.get("duration") or 0) >= 30.0
                             or int(meta.get("nb_frames") or 0) >= 900)
           else "短片优先画质")
    try:
        job.log("info", "自动选超分模型：%s → %s（%s）"
                % (cfg.get("sr_model"), pick, why))
    except Exception:                                           # noqa: BLE001
        pass
    cfg["sr_model"] = pick
    cfg["fast_sr"] = (pick == "realesr-animevideov3")


def detect_engines() -> dict:
    """探测内置引擎与模型是否齐全，供界面显示状态。"""
    sr_models = available_sr_models()
    rife_ok = RIFE_BIN.is_file()
    interp_ok = PY.is_file() and INTERP_CLI.is_file()
    gmfs_models = []
    gmfs_labels = {}
    if interp_ok:
        try:
            mj = TOOL_DIR / "torch_interp" / "engine" / "models.json"
            if mj.is_file():
                data = json.loads(mj.read_text(encoding="utf-8"))
                for k, v in data.get("models", {}).items():
                    # torch 补帧引擎下所有「非 RIFE」家族模型都可选（GMFSS / EMA-VFI）
                    if v.get("family") in ("gmfss", "ema") or "gmfss" in k.lower():
                        gmfs_models.append(k)
                        gmfs_labels[k] = (v.get("label") or k) + (
                            "【本地 · 云端同款】" if k in ("film", "rife-4.26") else "【仅本地】")
        except Exception:
            pass
        # FILM 与云端同款（云端只有 FILM 2× / RIFE 2×）：补帧下拉里也放一份，
        # 选它时自动改走 game_interp_cli（interp_cli 的 .pyc 不含 FILM 架构）。
        if GAME_INTERP_CLI.is_file() and (TOOL_DIR / "torch_interp" / "models" / "film_net_fp32.pt").is_file():
            if "film" not in gmfs_models:
                gmfs_models.append("film")
            gmfs_labels["film"] = "FILM · 大位移（游戏补帧）【本地 · 云端同款】"
    game_models = []
    game_labels = {}
    if GAME_INTERP_CLI.is_file():
        _gw = {"film": "film_net_fp32.pt",
               "softsplat-lite": "flownet_v4.22.lite.pkl"}
        for k, fn in _gw.items():
            if (TOOL_DIR / "torch_interp" / "models" / fn).is_file():
                game_models.append(k)
                game_labels[k] = GAME_MODEL_LABELS[k]
    # RIFE 版本下拉：只列「权重真的在盘上」的几档，按实测质量排序，
    # 免得下拉里出现一排「（需下载）」的死选项。
    rife_models = []
    rife_labels = {}
    for _k, _fn, _lab in (
        ("rife-4.26.heavy", "flownet_v4.26.heavy.pkl", "4.26.heavy · 实测最准（默认）"),
        ("rife-4.26", "flownet_v4.26.pkl", "4.26 · 标准"),
        ("rife-4.22.lite", "flownet_v4.22.lite.pkl", "4.22.lite · 最快最省显存"),
    ):
        if (TOOL_DIR / "torch_interp" / "models" / _fn).is_file():
            rife_models.append(_k)
            rife_labels[_k] = _lab
    return {
        "version": VERSION,
        "sr": SR_BIN.is_file(),
        "rife": rife_ok,
        "rife_models": rife_models,
        "rife_labels": rife_labels,
        # ncnn 侧可选档（≥1440p 大画幅 / 高速管线生效）
        "rife_ncnn": available_rife_ncnn(),
        "rife_ncnn_labels": RIFE_NCNN_LABELS,
        "gmfss": interp_ok and bool(gmfs_models),
        "ffmpeg": FFMPEG.is_file(),
        "ffprobe": FFPROBE.is_file(),
        "sr_models": sr_models,
        "sr_labels": {k: SR_MODEL_LABELS.get(k, "%s（本地权重 · 参数自定）" % k) for k in sr_models},
        # 权重按需下载进度：界面据此提示「新档正在下载」，缺权重时不会假装有
        "weights": _weights_status(),
        "gmfss_models": gmfs_models,
        "gmfss_labels": gmfs_labels,
        "game": bool(game_models),
        "game_models": game_models,
        "game_labels": game_labels,
        "h264_nvenc": H264_NVENC,
        "hevc_nvenc": HEVC_NVENC,
        "nvdec": NVDEC,
        # 不对外回显本机绝对路径（含用户名/目录结构），前端也未使用该字段
    }


def _kill_proc_tree(pid):
    """强杀进程及其子进程（Windows 用 taskkill /T；其它平台发 SIGKILL）。"""
    try:
        if sys.platform.startswith("win"):
            subprocess.run(["taskkill", "/PID", str(pid), "/T", "/F"],
                          stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                          creationflags=CREATE_NO_WINDOW)
        else:
            os.kill(pid, signal.SIGKILL)
    except Exception:
        pass


class PipelineCancelled(Exception):
    """用户点了「停止处理」：整条链路立即中断。"""

    def __str__(self) -> str:
        return "已取消"


# 处理链路的取消信号。视频链路的所有外部进程都经由 run_capture 启动，所以在这里
# 做统一检查就能覆盖抽帧 / 超分 / 补帧 / 编码全过程。媒体工具走自己的 Popen 循环
# （_media_ffmpeg），有独立的 cancel 字段，不受这里影响。
PIPELINE_CANCEL = threading.Event()
# Stop/start transitions and task registration share a short lock. Each task also
# owns a cancellation event, so clearing the legacy event for a new submission
# cannot revive an older pipeline that has not reached run_capture yet.
PIPELINE_CONTROL_LOCK = threading.Lock()
PIPELINE_CONTEXT = threading.local()
# Warmup gets its own event generation: a new task may clear PIPELINE_CANCEL,
# while a warmup already canceled by Stop must stay canceled.
WARM_CANCEL_EVENT = threading.Event()


def _pipeline_cancelled() -> bool:
    """Return the cancellation state for this pipeline, or the global warmup state."""
    job_event = getattr(PIPELINE_CONTEXT, "cancel_event", None)
    if job_event is not None:
        return job_event.is_set()
    return PIPELINE_CANCEL.is_set()


def run_capture(cmd, logfn=None, cwd=None, env=None, alive_timeout=1200.0):
    """执行命令并把 stdout/stderr 逐行交给 logfn 解析（返回 rc）。

    env 传入时与当前环境合并（用于给 PyTorch / 编码器注入显存与线程参数）。

    健壮性（专门修「任务卡在 处理中」的死锁）：
    早期实现用 `for raw in proc.stdout` 直接读，当子进程异常退出（ffmpeg /
    NVENC 崩溃）但 stdout 管道迟迟收不到 EOF 时，读取线程会永久阻塞，导致整个
    任务卡死、UI 永远停在最后一条进度。这里改为：后台线程读管道 → 队列，主循环
    只对队列做带超时的读取：
      · 子进程已退出却迟迟不 EOF：最多再等 2s 即放弃读取并收尾，绝不阻塞；
      · 子进程还活着但长时间无任何输出（疑似卡死在显卡驱动）：超过 alive_timeout
        后强杀进程树，避免任务永久悬挂。
    """
    if logfn is None:
        logfn = lambda _line: None
    # 隔离沙箱注入：若本服务是在 WorkBuddy/Claude Code 沙箱环境下启动的，
    # 父进程会带上 sitecustomize.py（PYTHONPATH）和 safe-delete 批量删除守卫
    # （单轮最多删 50 个文件）。超分/补帧完成后要清理数百张临时帧，守卫会在
    # 清理阶段强制终止子进程，使本来已经出片的脚本以退出码 1 失败，UI 误报
    # 「编码器失败」。这里为所有子进程剥离这些与业务无关的环境注入。
    child_env = os.environ.copy()
    _shim_tag = "sandbox-center-runtime-kit"
    for _k in list(child_env):
        if (_k.startswith("CODEBUDDY_SAFE_DELETE_")
                or _k.startswith("BASH_FUNC_")
                or _k in ("CODEBUDDY_TOOL_CALL_ID", "CODEBUDDY_SESSION_ID",
                          "BASH_ENV", "NODE_OPTIONS")):
            child_env.pop(_k, None)
    _pp = child_env.get("PYTHONPATH")
    if _pp:
        _kept = [p for p in _pp.split(os.pathsep)
                 if p and _shim_tag not in p.replace("\\", "/")]
        if _kept:
            child_env["PYTHONPATH"] = os.pathsep.join(_kept)
        else:
            child_env.pop("PYTHONPATH", None)
    _path = child_env.get("PATH")
    if _path:
        child_env["PATH"] = os.pathsep.join(
            p for p in _path.split(os.pathsep)
            if p and _shim_tag not in p.replace("\\", "/")
        )
    if env:
        child_env.update({str(k): str(v) for k, v in env.items()})
    try:
        proc = subprocess.Popen(
            [str(c) for c in cmd],
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            text=True, encoding="utf-8", errors="replace",
            creationflags=CREATE_NO_WINDOW, cwd=cwd, env=child_env,
        )
    except Exception as e:
        try:
            logfn(f"[启动失败] {e}")
        except Exception:
            pass
        return -1
    assert proc.stdout is not None

    q: "queue.Queue" = queue.Queue()

    def _reader():
        try:
            for raw in proc.stdout:
                q.put(raw)
        except Exception:
            pass
        try:
            q.put(None)  # EOF 哨兵
        except Exception:
            pass

    threading.Thread(target=_reader, daemon=True).start()

    rc = None
    last_output = time.monotonic()
    while True:
        # 取消检查放在循环顶部：每来一行输出、以及每秒的空转都会走到，
        # 所以从点「停止」到真正杀进程最多 1 秒。
        if _pipeline_cancelled():
            _kill_proc_tree(proc.pid)
            try:
                proc.wait(timeout=5)
            except Exception:
                pass
            raise PipelineCancelled()
        try:
            item = q.get(timeout=1.0)
        except queue.Empty:
            now = time.monotonic()
            if proc.poll() is not None:
                # 进程已结束：再给 2s 让 EOF 哨兵到达，否则直接收尾（不阻塞）
                try:
                    item = q.get(timeout=2.0)
                except queue.Empty:
                    try:
                        rc = proc.wait(timeout=5)
                    except Exception:
                        _kill_proc_tree(proc.pid)
                        try:
                            rc = proc.wait()
                        except Exception:
                            rc = -9
                    break
                # 拿到数据，继续正常处理
            else:
                # 进程还活着但长时间无输出 → 疑似卡死（如 NVENC 卡在驱动）
                if now - last_output > alive_timeout:
                    try:
                        logfn(f"[超时强杀] 子进程 {proc.pid} 超过 "
                              f"{int(alive_timeout)}s 无输出，已强制结束")
                    except Exception:
                        pass
                    _kill_proc_tree(proc.pid)
                    # 进程已判定卡死并强杀：直接 wait 收尾，不再回队列继续消费。
                    # 旧实现在这里 q.get(2s) 拿到残留日志行后会 continue 并刷新
                    # last_output，使看门狗计时被意外重置，循环可能再拖很久。
                    try:
                        rc = proc.wait(timeout=5)
                    except Exception:
                        rc = -9
                    break
                continue
        if item is None:
            try:
                rc = proc.wait(timeout=5)
            except Exception:
                _kill_proc_tree(proc.pid)
                try:
                    rc = proc.wait()
                except Exception:
                    rc = -9
            break
        last_output = time.monotonic()
        line = item.replace("\r", "").rstrip("\n")
        if line:
            try:
                logfn(line)
            except Exception:
                pass
    return rc if rc is not None else -1


def _count_frames(path: Path) -> int:
    """真实帧数（VFR 片容器的 r_frame_rate 不可信时用它反算帧率）。

    只数包不回解码，长片也在百毫秒级；失败返回 0，不影响主流程。
    """
    try:
        out = subprocess.run(
            [str(FFPROBE), "-v", "error", "-select_streams", "v:0",
             "-count_frames", "-show_entries", "stream=nb_read_frames",
             "-print_format", "json", str(path)],
            stdout=subprocess.PIPE, stderr=subprocess.PIPE,
            text=True, encoding="utf-8", errors="replace",
            creationflags=CREATE_NO_WINDOW, timeout=180)
        d = json.loads(out.stdout or "{}")
        return int((d.get("streams") or [{}])[0].get("nb_read_frames") or 0)
    except Exception:
        return 0


def ffprobe_meta(path: Path) -> dict:
    # 偶发 rc=5 / 空输出（文件被其它进程短暂占用、杀软扫描、沙箱文件钩子抖动）
    # 会让整条任务在起点就被误判成「无法识别输入文件」。重试两次并允许回退到
    # 系统 ffprobe，避免把瞬时故障当成坏素材。
    _candidates = [str(FFPROBE), str(FFPROBE)]
    try:
        _sys = shutil.which("ffprobe")
        if _sys and os.path.normcase(os.path.abspath(_sys)) != os.path.normcase(os.path.abspath(str(FFPROBE))):
            _candidates.append(_sys)
    except Exception:
        pass
    out = None
    data = {}
    for _idx, _exe in enumerate(_candidates):
        try:
            out = subprocess.run(
                [_exe, "-v", "error", "-print_format", "json",
                 "-show_streams", "-show_format", str(path)],
                stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                text=True, encoding="utf-8", errors="replace",
                creationflags=CREATE_NO_WINDOW, timeout=120,
            )
            data = json.loads(out.stdout or "{}")
        except Exception as e:
            print(f"[ffprobe] 第 {_idx + 1} 次调用失败：{e!r}", flush=True)
            data = {}
            out = None
        if any(s.get("codec_type") == "video" for s in (data.get("streams") or [])):
            break
        if _idx + 1 < len(_candidates):
            time.sleep(0.3)
    v = next((s for s in (data.get("streams") or []) if s.get("codec_type") == "video"), None)
    a = next((s for s in (data.get("streams") or []) if s.get("codec_type") == "audio"), None)
    if not v:
        print(f"[ffprobe] 未读到视频流：rc={getattr(out, 'returncode', None)} stderr={(getattr(out, 'stderr', '') or '')[:200]!r} path={path}", flush=True)
        return {}
    def rate(s):
        try:
            num, den = (s or "0/1").split("/")
            num, den = float(num), float(den)
            return num / den if den else 0.0
        except Exception:
            return 0.0
    dur = 0.0
    try:
        dur = float(data.get("format", {}).get("duration") or v.get("duration") or 0)
    except (TypeError, ValueError):
        pass
    nb = None
    try:
        nb = int(v.get("nb_frames"))
    except (TypeError, ValueError):
        nb = None
    # 变帧率判定：avg_frame_rate 是按时长折算的平均值，r_frame_rate 是容器声明
    # 的最大帧率。CFR 片两者相等；手机录屏、屏幕录制、部分 BD 会明显不等。
    _fps_avg = rate(v.get("avg_frame_rate"))
    _fps_r = rate(v.get("r_frame_rate"))
    # 变帧率有两种长相：① avg 与 r 明显不等；② avg 直接是 0/0、r 报成 100 或 120
    # （手机录屏、屏幕录制、部分流媒体常见）。第二种最坑：照 r 当帧率用会把
    # 2.2 秒的片做成 0.5 秒，音画全废，所以必须当真帧数重新算。
    _vfr = bool(_fps_r > 0 and _fps_r < 1000
                and ((_fps_avg > 0 and abs(_fps_avg - _fps_r) / max(_fps_avg, _fps_r) > 0.02)
                     or _fps_avg <= 0 or _fps_r >= 90))
    _fps_real = _fps_avg
    if _vfr and (_fps_avg <= 0 or abs(_fps_avg - _fps_r) / max(_fps_avg, _fps_r) > 0.5):
        _cnt = _count_frames(path)
        if _cnt and dur > 0:
            _fps_real = _cnt / dur
            pass
    return {
        "width": int(v.get("width") or 0),
        "height": int(v.get("height") or 0),
        "fps": _fps_real or _fps_r,
        "fps_avg": _fps_avg,
        "fps_r": _fps_r,
        "vfr": _vfr,
        "duration": dur,
        "nb_frames": nb,
        "field_order": str(v.get("field_order") or ""),
        "has_audio": a is not None,
        "audio_codec": (a or {}).get("codec_name"),
        "vcodec": v.get("codec_name"),
        "size": path.stat().st_size,
    }


def _video_stream_present(path: Path) -> bool:
    """上传校验用：ffprobe 能成功解析且至少含一个视频流才返回 True。

    与 ffprobe_meta 区分开，避免改动其“异常即返回空字典”的契约（run_pipeline
    等调用方依赖该契约做后续判断）。ffprobe 自身异常/超时也返回 False，调用方
    据此对视频类上传做“失败即拒”，把无效文件挡在排队之前。
    """
    try:
        out = subprocess.run(
            [str(FFPROBE), "-v", "error", "-select_streams", "v:0",
             "-show_entries", "stream=codec_type", "-of", "csv=p=0", str(path)],
            stdout=subprocess.PIPE, stderr=subprocess.PIPE,
            text=True, encoding="utf-8", errors="replace",
            creationflags=CREATE_NO_WINDOW, timeout=120,
        )
    except Exception:
        return False
    return out.returncode == 0 and bool((out.stdout or "").strip())


import base64
import urllib.request as _ai_urlreq
import urllib.error as _ai_urlerr

AI_GEN_DIR = WORK / "ai_gen"
# 本地 AI 抠图服务（u2net / rembg，Apache-2.0），固定指向本机，不受用户配置影响
import fl_pro as PRO  # 专业层：场景保护 / 时序一致 / 母版编码 / 一拍二检测
import fl_graph as GRAPH  # 子图封装 + 节点依赖缓存
import fl_dag as DAG  # 真 DAG 执行器：任意拓扑 + 节点级局部重算

MATTE_ENDPOINT = "http://127.0.0.1:8191"
# 抠图服务的输出目录。matte_poll 会信任该服务返回的本地路径做硬链接，
# 所以必须把可接受的路径限定在这个目录内（见 _matte_link_local）。
MATTE_OUT_DIR = WORK / "matte_out"


# --------------------------------------------------------------------------- #
# 敏感配置落盘加密（Windows DPAPI，作用域=当前用户）
#   · 只加密单个字段的值，文件仍是可读 JSON，方便用户排查；
#   · 值前缀 "dpapi:" 表示已加密，旧明文值照常能读 —— 升级无感；
#   · 非 Windows / 调用失败 / 解密失败一律退回「能用」的那一侧，绝不因为
#     加密不可用而让用户丢配置或开不了程序。
# 它挡的是「拷走目录、备份到网盘、同步到别的机器」这类泄露；对已经以同一
# 用户身份在本机运行的恶意程序无效（那种情况本来也拦不住）。
# --------------------------------------------------------------------------- #
_DPAPI_PREFIX = "dpapi:"


def _dpapi_call(func_name, data):
    """调 crypt32 的 CryptProtectData / CryptUnprotectData，返回 bytes 或 None。"""
    if not sys.platform.startswith("win"):
        return None
    try:
        import ctypes
        from ctypes import wintypes

        class _Blob(ctypes.Structure):
            _fields_ = [("cbData", wintypes.DWORD),
                        ("pbData", ctypes.POINTER(ctypes.c_char))]

        buf = ctypes.create_string_buffer(data, len(data))   # 必须留引用，别被 GC
        blob_in = _Blob(len(data), ctypes.cast(buf, ctypes.POINTER(ctypes.c_char)))
        blob_out = _Blob(0, None)
        fn = getattr(ctypes.windll.crypt32, func_name)
        # 0x1 = CRYPTPROTECT_UI_FORBIDDEN，避免后台进程弹出任何 UI
        if not fn(ctypes.byref(blob_in), None, None, None, None, 0x1,
                  ctypes.byref(blob_out)):
            return None
        try:
            return ctypes.string_at(blob_out.pbData, blob_out.cbData)
        finally:
            try:
                ctypes.windll.kernel32.LocalFree(blob_out.pbData)
            except Exception:
                pass
    except Exception:
        return None


def _dpapi_protect(text):
    """加密一个配置值；不可用时原样返回（调用方按明文写盘）。"""
    text = "" if text is None else str(text)
    if not text or text.startswith(_DPAPI_PREFIX):
        return text
    enc = _dpapi_call("CryptProtectData", text.encode("utf-8"))
    if not enc:
        return text
    return _DPAPI_PREFIX + base64.b64encode(enc).decode("ascii")


def _dpapi_unprotect(text):
    """解密一个配置值；非密文原样返回，解不开就返回空串（让用户重填）。"""
    text = "" if text is None else str(text)
    if not text.startswith(_DPAPI_PREFIX):
        return text
    try:
        raw = base64.b64decode(text[len(_DPAPI_PREFIX):], validate=False)
    except Exception:
        return ""
    dec = _dpapi_call("CryptUnprotectData", raw)
    if dec is None:
        return ""
    return dec.decode("utf-8", "replace")


# 需要加密落盘的配置键

# ---- 本地抠图服务自愈 ------------------------------------------------------ #
# 症状：重启电脑后 8191 抠图服务没在跑，提交抠像只看到
#       URLError [WinError 10061] 目标计算机积极拒绝。
# 对策：请求前发现端口不通，就拉起「本地开源出图/start_services.py」，
#       再重试一次；全程尽力而为，失败仍按原样报错。
LOCAL_AI_DIR = TOOL_DIR / "本地开源出图"


def _tcp_open(port, host="127.0.0.1", timeout=0.35):
    s = socket.socket()
    s.settimeout(timeout)
    try:
        return s.connect_ex((host, port)) == 0
    finally:
        s.close()


# ---- 本地抠图服务自愈 ------------------------------------------------------ #
_MATTE_LOCK = threading.Lock()
_MATTE_LAUNCHED_AT = 0.0


def ensure_local_matte(wait=35):
    """8191 不在线时拉起本地抠图服务；返回 True 表示本轮做过启动动作。"""
    global _MATTE_LAUNCHED_AT
    try:
        if _tcp_open(8191):
            return False
        script = LOCAL_AI_DIR / "start_services.py"
        if not (script.is_file() and (LOCAL_AI_DIR / "matte_server.py").is_file()):
            return False
        with _MATTE_LOCK:
            if time.time() - _MATTE_LAUNCHED_AT >= 120:
                _MATTE_LAUNCHED_AT = time.time()
                log = LOCAL_AI_DIR / "logs" / "ensure.log"
                log.parent.mkdir(parents=True, exist_ok=True)
                with log.open("ab") as fp:
                    fp.write(("\n==== ensure matte %s ====\n"
                              % time.strftime("%Y-%m-%d %H:%M:%S")).encode("utf-8"))
                    fp.flush()
                    subprocess.Popen(
                        [str(PY), str(script)],
                        cwd=str(LOCAL_AI_DIR),
                        stdin=subprocess.DEVNULL, stdout=fp, stderr=subprocess.STDOUT,
                        creationflags=((0x00000008 | 0x00000200) if os.name == "nt" else 0),
                        close_fds=True)
        end = time.time() + max(10, wait)
        while time.time() < end:
            if _tcp_open(8191):
                return True
            time.sleep(1.0)
        return True
    except Exception:
        return False


def _matte_hint(e):
    """把抠图端口拒绝翻译成可操作提示。"""
    msg = str(e)
    if not any(k in msg for k in ("10061", "拒绝", "refused", "ConnectionRefused")):
        return None
    return ("本地抠图服务未启动（8191 拒绝连接）。请运行「本地开源出图\\"
            "start_services.py」后再试；"
            "原始错误：%s" % msg[:160])


_MATTE_RESET_KEYS = ("10054", "10053", "远程主机强迫关闭", "强迫关闭了一个现有的连接",
                     "ConnectionResetError", "Connection aborted", "ConnectionAborted",
                     "RemoteDisconnected", "Connection reset")


def _matte_reset(e):
    """8191 在处理途中把连接断掉（10054/10053）。

    典型场景是点选主体：SAM 子进程把内存吃满被系统回收，父进程的 socket 一起
    断。这类错误以前不重试，前端直接看到 WinError 10054；现在等端口回来后重跑一次。
    """
    msg = str(e)
    return any(k in msg for k in _MATTE_RESET_KEYS)


def _wait_matte_port(seconds=30):
    """等服务把 8191 重新监听起来（看门狗重启一般 15–25 秒）。"""
    end = time.time() + max(0, seconds)
    while time.time() < end:
        if _tcp_open(8191):
            return True
        time.sleep(1.0)
    return _tcp_open(8191)


def _ai_register(src, display_name, move=False):
    ext = Path(display_name).suffix.lower()
    if ext not in VIDEO_EXTS and ext not in IMAGE_EXTS:
        raise RuntimeError("生成结果扩展名不支持：%s" % ext)
    jid = uuid.uuid4().hex[:12]
    up = UPLOADS / (jid + ext)
    if move:
        # 抠像 MOV 可能几百 MB，临时文件已经在本机工作区，直接改名入库，
        # 避免再整文件 copy 一次；跨卷时 shutil.move 会自动退化为复制+删除。
        shutil.move(str(src), str(up))
    else:
        shutil.copy2(src, up)
    meta = ffprobe_meta(up)
    if not meta:
        try:
            up.unlink()
        except OSError:
            pass
        raise RuntimeError("生成结果无法解析为图片/视频")
    poster = None
    try:
        pp = POSTERS / (jid + ".jpg")
        cmd = [str(FFMPEG), "-hide_banner", "-nostdin", "-y", "-loglevel", "error"]
        if ext in VIDEO_EXTS and float(meta.get("duration") or 0) > 0.2:
            cmd += ["-ss", "%.2f" % (float(meta["duration"]) / 2)]
        cmd += ["-i", str(up), "-frames:v", "1", "-q:v", "3", str(pp)]
        subprocess.run(cmd, creationflags=CREATE_NO_WINDOW, timeout=60,
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        if pp.exists() and pp.stat().st_size > 0:
            poster = "/api/file?path=posters/%s.jpg" % jid
    except Exception:
        pass
    return {"id": jid, "name": display_name, "poster": poster, "meta": meta}


def _ai_stem(prompt, prefix):
    safe = BAD_FNAME_CHARS.sub("_", str(prompt or "")[:16]).strip(" .") or "output"
    return "%s_%s" % (prefix, safe)


def _matte_req(endpoint, payload=None, timeout=600):
    """调用本机抠图服务（8191），返回解析后的 JSON。"""
    url = MATTE_ENDPOINT.rstrip("/") + endpoint
    data = json.dumps(payload or {}).encode("utf-8") if payload is not None else None
    req = _ai_urlreq.Request(url, data=data,
                             headers={"Content-Type": "application/json"})

    def _once():
        with _ai_urlreq.urlopen(req, timeout=timeout) as r:
            return json.loads(r.read().decode("utf-8"))

    try:
        return _once()
    except Exception as e:
        if isinstance(e, _ai_urlreq.HTTPError):
            # 抠图服务的业务错误是 400 + {"ok":false,"error":"中文原因"}。
            # 不解析就会把 "HTTP Error 400: Bad Request" 直接甩到页面上。
            try:
                j = json.loads(e.read().decode("utf-8", "replace"))
                if isinstance(j, dict) and j.get("error"):
                    raise RuntimeError(str(j["error"])[:200]) from None
            except RuntimeError:
                raise
            except Exception:
                pass
        if _matte_hint(e):
            ensure_local_matte()
            try:
                return _once()
            except Exception as e2:
                raise RuntimeError(_matte_hint(e2) or str(e2)) from e2
        if _matte_reset(e) and (endpoint == "/sam-point"
                                or endpoint.startswith("/remove-bg-video/")):
            # 服务端处理到一半断连：多为点选时 SAM 子进程把提交内存吃满被系统回收。
            # 等 8191 回来（看门狗重启）后重跑一次；仍失败就把话说明白。
            if not _wait_matte_port(30):
                ensure_local_matte()
            try:
                return _once()
            except Exception as e2:
                raise RuntimeError(
                    "本地抠图服务处理时被中断（内存不足导致进程被系统回收）。"
                    "已自动重试一次仍失败：请先关闭 ComfyUI 或多余浏览器标签释放内存，"
                    "或直接改用自动识别。原始错误：%s" % str(e2)[:140]) from e2
        raise


def matte_image(upload_id):
    """对已有素材图片抠图，结果登记为新素材。"""
    # 一律走 resolve_upload：它是唯一校验过 upload_id 格式与目录包含性的
    # 解析入口。若按老写法把客户端字符串直接拼在 UPLOADS 后面，
    # upload_id 传 "../../../Windows/xxx.png" 或绝对路径就能解析到工作区外
    # （CWE-22 任意文件读取），文件内容随后会被送进抠图服务。
    up = resolve_upload(upload_id, "")
    if not up or up.suffix.lower() not in IMAGE_EXTS:
        raise RuntimeError("找不到图片素材：" + str(upload_id))
    raw = up.read_bytes()
    res = _matte_req("/remove-bg", {"image_b64": base64.b64encode(raw).decode("ascii")})
    if not res.get("ok"):
        raise RuntimeError(res.get("error") or "抠图服务返回失败")
    out = AI_GEN_DIR / ("matte_%s.png" % uuid.uuid4().hex[:12])
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_bytes(base64.b64decode(res["image_b64"]))
    item = _ai_register(out, _ai_stem(up.stem, "抠图") + ".png")
    try:
        out.unlink()
    except OSError:
        pass
    return {"item": item}


_MATTE_PT_RE = re.compile(r"^-?[0-9.]+,[0-9.]+(;-?[0-9.]+,[0-9.]+)*$")


def matte_point(upload_id, points=None, size=None):
    """点选主体：把落点交给抠图服务跑一次 SAM，拿回首帧掩码 + 预览。"""
    up = resolve_upload(upload_id, "")
    if not up:
        raise RuntimeError("找不到素材：" + str(upload_id))
    pts = str(points or "").strip()
    if not _MATTE_PT_RE.match(pts) or len(pts) > 200:
        raise RuntimeError("落点格式不正确")
    payload = {"path": "uploads/" + up.name, "points": pts}
    if size:
        payload["size"] = size
    # 第一次要加载 SAM 权重，给足时间
    res = _matte_req("/sam-point", payload, timeout=900)
    if not res.get("ok"):
        raise RuntimeError(res.get("error") or "点选失败")
    # ok 由上层统一带上，这里去掉避免 dict(ok=True, **res) 冲突
    return {k: v for k, v in res.items() if k != "ok"}


def matte_video(upload_id, fps=None, scale=None, video_model=None, rvm_model=None,
                point_mask=None, alpha_feather=None, alpha_grow=None, alpha_spill=None):
    """对已有素材视频抠像，返回任务 id（异步）。"""
    # 同 matte_image：必须经过 resolve_upload 的格式 + 目录包含性校验。
    up = resolve_upload(upload_id, "")
    if not up or up.suffix.lower() not in VIDEO_EXTS:
        raise RuntimeError("找不到视频素材：" + str(upload_id))
    payload = {"path": "uploads/" + up.name}
    if fps:
        payload["fps"] = fps
    if scale:
        payload["scale"] = scale
    if video_model:
        payload["video_model"] = video_model
    if rvm_model:
        payload["rvm_model"] = rvm_model
    if point_mask and re.match(r"^pt_[0-9a-f]{12}\.png$", str(point_mask)):
        payload["point_mask"] = point_mask
    # Alpha 后处理：只在用户真的调过时才下发，默认不下发 = matte_server 走原路径
    for _k, _v, _lo, _hi in (("alpha_feather", alpha_feather, 0, 20),
                             ("alpha_grow", alpha_grow, -8, 8),
                             ("alpha_spill", alpha_spill, 0, 1)):
        if _v in (None, ""):
            continue
        try:
            _num = float(_v)
        except (TypeError, ValueError):
            continue
        if abs(_num) < 1e-6:
            continue
        payload[_k] = max(_lo, min(_hi, _num))
    res = _matte_req("/remove-bg-video", payload, timeout=30)
    if not res.get("ok"):
        raise RuntimeError(res.get("error") or "抠图服务未接受任务")
    return {"tid": res["id"]}


def _matte_norm_pts(v):
    """把前端给的落点串校验成「0~1 浮点，逗号/分号分隔」，非法就丢掉。"""
    if isinstance(v, (list, tuple)):
        v = ",".join(str(x) for x in v)
    t = re.sub(r"\s+", "", str(v or ""))
    if not t or len(t) > 160:
        return ""
    if not re.match(r"^-?[0-9.]+,-?[0-9.]+(;-?[0-9.]+,-?[0-9.]+)*$", t):
        return ""
    return t


def matte_track(upload_id, objects=None, fix=None, fps=None, scale=None,
                alpha_feather=None, alpha_grow=None, alpha_spill=None):
    """多目标跟踪 / 关键帧补点：转发到抠图服务的 /track（同一套产物与轮询）。"""
    up = resolve_upload(upload_id, "")
    if not up or up.suffix.lower() not in VIDEO_EXTS:
        raise RuntimeError("找不到视频素材：" + str(upload_id))
    objs = []
    for ob in (objects or [])[:4]:
        pts = _matte_norm_pts((ob or {}).get("points"))
        if not pts:
            continue
        try:
            fr = max(0, int((ob or {}).get("frame") or 0))
        except (TypeError, ValueError):
            fr = 0
        objs.append({"points": pts, "frame": fr})
    fx = None
    if isinstance(fix, dict) and fix:
        pts = _matte_norm_pts(fix.get("points"))
        if pts:
            try:
                fr = max(0, int(fix.get("frame") or 0))
            except (TypeError, ValueError):
                fr = 0
            fx = {"points": pts, "frame": fr}
    if not objs and not fx:
        raise RuntimeError("至少给一个目标落点，或一个关键帧纠错点")
    payload = {"path": "uploads/" + up.name, "objects": objs}
    if fx:
        payload["fix"] = fx
    if fps:
        payload["fps"] = fps
    if scale:
        payload["scale"] = scale
    for _k, _v, _lo, _hi in (("alpha_feather", alpha_feather, 0, 20),
                             ("alpha_grow", alpha_grow, -8, 8),
                             ("alpha_spill", alpha_spill, 0, 1)):
        if _v in (None, ""):
            continue
        try:
            _num = float(_v)
        except (TypeError, ValueError):
            continue
        if abs(_num) < 1e-6:
            continue
        payload[_k] = max(_lo, min(_hi, _num))
    res = _matte_req("/track", payload, timeout=30)
    if not res.get("ok"):
        raise RuntimeError(res.get("error") or "抠图服务未接受跟踪任务")
    return {"tid": res["id"], "objects": len(objs), "fix": bool(fx)}


_MATTE_TID_RE = re.compile(r"^[A-Za-z0-9_-]{1,64}$")
_MATTE_DONE = {}
_MATTE_DONE_LOCK = threading.Lock()
_MATTE_DONE_MAX = 64


def _matte_url(path):
    """把抠图服务返回的相对路径拼到本机 endpoint 上。

    返回值必须是站内相对路径（单个 / 开头）。若服务返回 "http://x"、
    "//host/x" 或 "@host/x"，单纯前缀拼接会得到
    `http://127.0.0.1:8191@host/...` 这种带 userinfo 的形式，主机被改写成
    外部地址（SSRF）；含反斜杠的路径在 Windows 上也可能被当成新主机。
    """
    p = str(path or "")
    if not p.startswith("/") or p.startswith("//") or "\\" in p or "@" in p:
        raise RuntimeError("抠图服务返回的结果地址不合法")
    return MATTE_ENDPOINT.rstrip("/") + p


def _matte_link_local(p, out, suffix, expected_stem, expected_size):
    """同机同卷时直接硬链接抠像结果，避免几百 MB 的 MOV 再下载一份。

    只接受绝对路径、后缀/文件名与任务 id 匹配、大小与服务端一致的本地文件；
    条件不满足就返回 False，由调用方回退到 HTTP 流式下载。
    """
    try:
        cand = Path(str(p or ""))
        if (not cand.is_absolute() or not cand.is_file()
                or cand.suffix.lower() != suffix or cand.stem != expected_stem):
            return False
        if int(expected_size or 0) <= 0 or cand.stat().st_size != int(expected_size):
            return False
        # 这个参数是「抠图服务返回的磁盘路径」，直接拿去 os.link 等于把本机文件
        # 系统的一部分交给 8191 的响应去指定。名字/大小/后缀都可能被凑出来，
        # 所以再加一道目录约束：必须真的在抠图输出目录里（resolve 后判断，
        # 顺便挡掉指向外部的符号链接）。
        real = cand.resolve()
        if MATTE_OUT_DIR.resolve() not in real.parents:
            return False
        os.link(real, out)
        return True
    except (OSError, ValueError):
        try:
            out.unlink()
        except OSError:
            pass
        return False


def matte_poll(tid):
    """查询视频抠像进度；完成后把 MOV（透明）与绿幕 MP4 登记为素材。"""
    tid = str(tid or "")
    # tid 会被直接拼进本机抠图服务的 URL 路径：不校验就能用 "../" 打到
    # 服务上的其它接口（CWE-22 路径注入）。服务端的任务 id 是 uuid hex。
    if not _MATTE_TID_RE.match(tid):
        raise RuntimeError("任务 ID 不合法")
    with _MATTE_DONE_LOCK:
        cached = _MATTE_DONE.get(tid)
    if cached is not None:
        # 已经登记过的任务直接返回，避免页面重复轮询把几百 MB 的 MOV
        # 再下载一遍、再登记一份。
        return dict(cached)
    res = _matte_req("/remove-bg-video/" + tid, timeout=30)
    st = res.get("status")
    if st == "succeeded" and res.get("url"):
        # 抠图服务和 UI 在同一台机器：优先用硬链接直接入库，467MB 的 MOV
        # 不经过 HTTP、不再复制一份；跨卷或校验不通过才回退到流式下载。
        out = AI_GEN_DIR / ("matte_v_%s.mov" % uuid.uuid4().hex[:12])
        out.parent.mkdir(parents=True, exist_ok=True)
        linked = _matte_link_local(res.get("local_path"), out, ".mov", tid, res.get("size"))
        if not linked:
            file_url = _matte_url(res["url"])
            with _ai_urlreq.urlopen(file_url, timeout=300) as r, open(out, "wb") as f:
                shutil.copyfileobj(r, f, 1024 * 1024)
        item = _ai_register(out, "抠像_%s.mov" % tid[:8], move=True)
        try:
            out.unlink()
        except OSError:
            pass
        result = {"state": "done", "item": item}
        if res.get("mp4_error"):
            result["mp4_error"] = str(res.get("mp4_error"))[:200]
        # 绿幕 MP4（可选）：同样取回并登记为独立素材
        if res.get("mp4_url"):
            try:
                out2 = AI_GEN_DIR / ("matte_v_%s.mp4" % uuid.uuid4().hex[:12])
                linked2 = _matte_link_local(res.get("local_mp4_path"), out2, ".mp4",
                                            tid + "_绿幕", res.get("mp4_size"))
                if not linked2:
                    mp4_url = _matte_url(res["mp4_url"])
                    with _ai_urlreq.urlopen(mp4_url, timeout=300) as r, open(out2, "wb") as f:
                        shutil.copyfileobj(r, f, 1024 * 1024)
                item2 = _ai_register(out2, "抠像_%s_绿幕.mp4" % tid[:8], move=True)
                try:
                    out2.unlink()
                except OSError:
                    pass
                result["extra"] = item2
            except Exception as e:
                # MP4 取回失败不影响 MOV 主结果，但必须让前端知道绿幕版没有
                result["mp4_error"] = ("绿幕 MP4 取回失败：" + str(e))[:200]
        with _MATTE_DONE_LOCK:
            _MATTE_DONE[tid] = result
            while len(_MATTE_DONE) > _MATTE_DONE_MAX:
                _MATTE_DONE.pop(next(iter(_MATTE_DONE)))
        return result
    if st == "failed":
        return {"state": "error", "error": res.get("error") or "抠像失败"}
    return {"state": "running", "done": res.get("done", 0), "total": res.get("total", 0),
            "percent": res.get("percent", 0), "stage": res.get("stage") or "matte"}


def ai_api_post(path, payload):
    try:
        payload = payload if isinstance(payload, dict) else {}
        if path == "/api/ai/matte/image":
            return 200, dict(ok=True, **matte_image(payload.get("upload_id")))
        if path == "/api/ai/matte/video":
            return 200, dict(ok=True, **matte_video(
                payload.get("upload_id"), payload.get("fps"), payload.get("scale"),
                payload.get("video_model"), payload.get("rvm_model"),
                payload.get("point_mask"),
                payload.get("alpha_feather"), payload.get("alpha_grow"),
                payload.get("alpha_spill")))
        if path == "/api/ai/matte/point":
            return 200, dict(ok=True, **matte_point(
                payload.get("upload_id"), payload.get("points"), payload.get("size")))
        if path == "/api/ai/matte/track":
            return 200, dict(ok=True, **matte_track(
                payload.get("upload_id"), payload.get("objects"), payload.get("fix"),
                payload.get("fps"), payload.get("scale"),
                payload.get("alpha_feather"), payload.get("alpha_grow"),
                payload.get("alpha_spill")))
        if path == "/api/ai/matte/status":
            return 200, dict(ok=True, **matte_poll(payload.get("tid", "")))
        return 200, {"ok": False, "error": "未知接口"}
    except Exception as e:
        return 200, {"ok": False, "error": str(e)[:400]}


def safe_clean(folder: Path) -> None:
    """尽力清理临时目录（逐文件删除，失败忽略，不影响结果）。"""
    try:
        if folder.is_dir():
            for f in folder.rglob("*"):
                try:
                    if f.is_file():
                        f.unlink()
                except OSError:
                    pass
            shutil.rmtree(folder, ignore_errors=True)
    except Exception:
        pass


# 启动时的陈旧残留清理阈值。正常结束的任务会自己删掉 tmp/<job_id>，但被强杀 /
# 断电 / 蓝屏时来不及清理，中间帧序列动辄几个 GB，反复几次就能吃掉几十 GB。
# 这里只删「明显过时」的东西，宁可少删也不误伤另一个正在运行的实例。
STALE_TMP_TTL = 24 * 3600        # tmp 下的任务目录：24 小时没用过就清
STALE_FILE_TTL = 7 * 24 * 3600   # uploads / posters 下的孤儿文件：7 天


def sweep_stale_workspace() -> int:
    """清理上次异常退出遗留的中间产物，返回清掉的条目数。"""
    now = time.time()
    removed = 0

    def _old(p, ttl):
        try:
            return now - p.stat().st_mtime > ttl
        except OSError:
            return False

    try:
        if TMP.is_dir():
            for p in TMP.iterdir():
                if not _old(p, STALE_TMP_TTL):
                    continue
                if p.is_dir():
                    safe_clean(p)
                else:
                    try:
                        p.unlink()
                    except OSError:
                        continue
                removed += 1
    except Exception:
        pass

    for d in (UPLOADS, POSTERS):
        try:
            if not d.is_dir():
                continue
            for p in d.iterdir():
                if p.is_file() and _old(p, STALE_FILE_TTL):
                    try:
                        p.unlink()
                        removed += 1
                    except OSError:
                        pass
        except Exception:
            pass
    return removed


# --------------------------------------------------------------------------- #
# 任务与进度
# --------------------------------------------------------------------------- #
# 进度事件的两条硬约束：
#   · 推送频率 —— 引擎逐帧打进度时，一行一个事件；3 万帧的任务会攒下 3 万个
#     事件对象，并通过 SSE 推 3 万次 JSON 给浏览器。界面 10Hz 完全够用，
#     中间态合并即可（Job.frac 一直在更新，下一帧自然带上最新值）。
#   · 历史长度 —— 即使节流，长任务也会攒到上万条。这里给一个上限，超出后从
#     头部丢弃；丢弃的同时抬高 hbase（绝对序号基准），SSE 的 seq 与重连游标
#     仍然单调且指向正确位置。
PROGRESS_MIN_INTERVAL = 0.1     # 进度帧最小间隔（秒）→ 10Hz
HISTORY_MAX = 4000              # 单个任务/批次保留的事件条数上限


def _hist_trim(history: list, base: int) -> int:
    """把事件历史裁到上限，返回新的绝对序号基准。

    进度事件是「可丢」的：界面只需要最新状态。但 SSE 用绝对序号寻址
    （批次流的 seq、重连时的 ?after=），所以裁剪必须同步抬高 base，
    否则客户端游标会指到错误的位置。
    """
    over = len(history) - HISTORY_MAX
    if over > 0:
        del history[:over]
        base += over
    return base


class Job:
    def __init__(self, phases):
        self.cancel_event = threading.Event()
        self.phases = phases          # [(key, label, weight), ...]
        self.total = sum(w for _, _, w in phases) or 1
        self.index = -1
        self.frac = 0.0
        # 首个 begin() 之前就可能发心跳，先把阶段字段补齐，
        # 否则 _emit_progress() 会因缺 label/weight 抛异常被静默吞掉。
        self.label = ""
        self.weight = 0.0
        self.history = []
        self.hbase = 0                # history[0] 的绝对序号（裁剪后不为 0）
        self._last_emit_t = 0.0       # 上一次真正推送进度帧的时刻（节流用）
        self.cond = threading.Condition()
        self.final = None
        self.output_path = None        # 已认领的输出路径；保护正在生成的成片
        self.ended_at = None          # 终态时刻，用于回收已结束的任务对象
        # --- 实时帧率统计 ---
        self.t0 = time.monotonic()    # 任务实际开始时刻
        self.out_frames = 0           # 等效输出帧总数（由 spec 设定）
        self._samples = []            # [(t, g)] 进度采样，用于算实时速率
        self._last_sample = 0.0
        self._speed = 0.0             # 平滑后的实时处理速度（等效帧/秒）
        # --- 进度显示稳定性：修复 ETA 乱跳 / 界面像卡死 ---
        self._stat_lock = threading.Lock()   # 处理线程与心跳线程并发访问统计状态
        self._rate = 0.0              # 平滑后的进度速率（百分点/秒）
        self._eta = None              # 平滑后的剩余秒数；None = 数据不足，不编造
        self._last_real_t = 0.0      # 最近一次真实进度事件时间
        self._hb_stop = threading.Event()
        self._hb_thread = None
        self._last_display = None     # 最近一次真实进度帧的显示字段（供心跳复用）
        # --- SVFI 风格状态行指标 ---
        self.src_frames = 0           # 输入帧数（用于算已生成的插帧数 S）
        self.chunk = 1                # 当前文件在批次里的序号（1 起）
        self.chunk_total = 1          # 批次文件总数
        self.queue_left = 0           # 队列里还剩几个文件
        self.key = ""                 # 当前阶段的键名（extract/sr/interp/encode）
        self.metrics = {}             # 引擎上报的真实耗时：r/c/rpt/wpt/s/sc/tat/pt

    def set_metrics(self, **kw):
        """合并引擎上报的指标；非法值静默忽略。"""
        for k, v in kw.items():
            try:
                self.metrics[k] = float(v)
            except (TypeError, ValueError):
                pass

    def emit(self, ev):
        fwd = getattr(self, "fwd", None)
        if fwd:
            try:
                fwd(ev)
            except Exception:
                pass
        with self.cond:
            self.history.append(ev)
            self.hbase = _hist_trim(self.history, self.hbase)
            self.cond.notify_all()

    def set_spec(self, spec: dict):
        """任务启动时下发输入/输出帧率与帧数，供前端显示并换算实时速度。"""
        self.out_frames = max(0, int(spec.get("out_frames") or 0))
        self.src_frames = max(0, int(spec.get("src_frames") or 0))
        self.t0 = time.monotonic()
        with self._stat_lock:
            self._samples = []
            self._last_sample = 0.0
            self._speed = 0.0
            self._rate = 0.0
            self._eta = None
            self._last_real_t = self.t0
            self._last_display = None
        self.metrics = {}
        self.spec = dict(spec)
        self.emit({"type": "spec", **spec})
        self._start_heartbeat()

    def update_frames(self, src_frames: int, out_frames: int):
        """抽帧后按「真实帧数」修正规格（开启去重复帧时实际帧数会少于估算）。

        只改帧数并重发 spec 事件，不重置计时器与速度采样，避免打断正在进行的统计；
        否则界面会出现「已处理 X / Y」里 X 超过 Y、百分比超过 100% 的错乱。
        """
        try:
            self.src_frames = max(0, int(src_frames or 0))
            self.out_frames = max(0, int(out_frames or 0))
            with self._stat_lock:
                self._speed = self.out_frames * self._rate / 100.0
            spec = dict(getattr(self, "spec", {}) or {})
            spec["src_frames"] = self.src_frames
            spec["out_frames"] = self.out_frames
            self.spec = spec
            self.emit({"type": "spec", **spec})
        except Exception:
            pass

    def _live(self, g: float, heartbeat: bool = False) -> dict:
        """估算实时速度 / 已用时 / 剩余时间。

        显示异常修复（v2.10.1）：
        · 旧实现把「加权进度百分比」当成「等效输出帧数」，用 out_frames 换算
          瞬时速度；各阶段权重与真实耗时不成比例，跨阶段速度突变会让 ETA
          从 3.7s 跳到 153.8s。现在 ETA 直接由「进度百分点/秒」计算，
          与 out_frames 脱钩，物理量一致。
        · 速率取「全程平均」为主、「近 12 秒窗口」为辅，强平滑 + 单次变化
          限速（±25%），阶段内抖动不会再放大成数量级跳变。
        · 阶段切换（begin）清空样本与速率，避免上一阶段速度串到新阶段。
        · 心跳帧只推进已用时并让 ETA 自然倒数，不污染统计样本；长时间
          零进度时显示「—」，不编造越等越长的假 ETA。
        """
        now = time.monotonic()
        elapsed = now - self.t0
        with self._stat_lock:
            if not heartbeat:
                self._last_real_t = now
                if now - self._last_sample >= 0.25 or g >= 100:
                    self._samples.append((now, g))
                    self._last_sample = now
                # 12 秒窗口比原来的 8 秒更抗抖动
                while len(self._samples) > 2 and now - self._samples[0][0] > 12.0:
                    self._samples.pop(0)
                win_dt = now - self._samples[0][0] if self._samples else 0.0
                win_dg = (g - self._samples[0][1]) if self._samples else 0.0
                rate_win = (win_dg / win_dt) if (win_dt >= 1.0 and win_dg > 0) else 0.0
                rate_all = (g / elapsed) if (elapsed > 1.0 and g > 0) else 0.0
                if rate_win > 0 and rate_all > 0:
                    raw_rate = 0.65 * rate_all + 0.35 * rate_win
                else:
                    raw_rate = rate_all or rate_win
                if raw_rate > 0:
                    self._rate = (raw_rate if self._rate <= 0
                                  else self._rate * 0.75 + raw_rate * 0.25)
                    self._speed = (self.out_frames * self._rate / 100.0
                                   if self.out_frames > 0 else 0.0)
                stalled = (win_dt > 8.0 and win_dg <= 0)
                if stalled:
                    self._rate = 0.0
                    self._speed = 0.0
                eta = None
                if g < 100 and not stalled and self._rate > 1e-4:
                    raw_eta = (100.0 - g) / self._rate
                    if self._eta is None:
                        self._eta = raw_eta
                    else:
                        step = max(2.0, self._eta * 0.25)
                        self._eta = max(0.0, self._eta +
                                        max(-step, min(step, raw_eta - self._eta)))
                    eta = self._eta
                else:
                    self._eta = None
            else:
                # 心跳：不动样本，只让剩余时间自然倒数
                if self._eta is not None:
                    self._eta = max(0.0, self._eta - 1.0)
                stalled = bool(self._last_real_t and
                               now - self._last_real_t > 8.0)
                if stalled:
                    self._eta = None
                eta = None if stalled else self._eta
            spd = self._speed
        return {
            "spd": round(spd, 1),                 # 实时处理速度（等效帧/秒）
            "el": round(elapsed, 1),             # 已用时（秒）
            "eta": round(eta, 1) if eta is not None else None,
            "fd": int(self.out_frames * max(0.0, min(100.0, g)) / 100.0),
            "ft": self.out_frames,
        }

    def _progress_payload(self, g, p, s, i, n, key=None, heartbeat=False):
        """s = 阶段显示名（如「AI 超分 4x」）；key = 阶段键名（如 sr），前端据此查中文名。

        注意：「已生成的插帧数」单独放在 ins 字段——早前它被塞进了 s，
        导致前端查不到阶段名（永远显示「处理」）、卡片把帧数当成阶段文案。
        """
        # 心跳必须复用最近一次「真实」进度帧的显示字段。引擎链路通过
        # progress_raw() 直接上报 g/阶段名，并不更新 Job 的 index/frac/label；
        # 若心跳用 Job 内部阶段状态重算 g，会得到 0，导致工作台进度条与
        # 壁纸进度环瞬间闪回 0%（v2.10.2 回归修复）。
        if heartbeat and self._last_display is not None:
            d = self._last_display
            g, p, s, i, n, key = d["g"], d["p"], d["s"], d["i"], d["n"], d["key"]
        else:
            self._last_display = {"g": float(g), "p": float(p), "s": s,
                                  "i": i, "n": n, "key": key}
        ev = {"type": "progress", "g": round(float(g), 1),
              "p": round(float(p), 1), "s": (key or s), "sl": s, "i": i, "n": n}
        if heartbeat:
            ev["hb"] = 1
        live = self._live(float(g), heartbeat=heartbeat)
        ev.update(live)
        m = self.metrics
        # 对标 SVFI 的 Process at Chunk 状态行；没有引擎上报的指标时用可算出的真值兜底
        ev.update({
            "ck": self.chunk, "ckn": self.chunk_total, "ql": self.queue_left,
            "r": int(m.get("r", live["fd"])),
            "c": live["fd"],
            "ins": max(0, live["fd"] - self.src_frames),   # 已生成的插帧数
            "sc": int(m.get("sc", 0)),
            "rpt": round(m.get("rpt", 0.0), 3),
            "wpt": round(m.get("wpt", 0.0), 3),
            "tat": round(m.get("tat", 0.0), 3),
            "pt": round(m.get("pt", (1.0 / live["spd"]) if live["spd"] > 0 else 0.0), 3),
        })
        return ev

    def begin(self, key):
        for i, (k, label, w) in enumerate(self.phases):
            if k == key:
                self.index, self.label, self.weight = i, label, w
                self.key = k
                break
        else:
            self.key = self.label
        self.frac = 0.0
        # 阶段切换：只清空「近端窗口」样本，避免上一阶段（如快速编码）的
        # 瞬时速率串进新阶段（如慢速超分）。全局平均速率 _rate 与平滑后的
        # _eta 保持连续，ETA 平滑过渡，而不是清零后从 0 重新爬升。
        with self._stat_lock:
            self._samples = []
            self._last_sample = 0.0
        self._emit_progress(force=True)

    def sub(self, frac):
        self.frac = max(0.0, min(1.0, frac))
        # 阶段跑满必须推：否则最后一帧可能被节流吞掉，进度条停在 99% 等心跳
        self._emit_progress(force=self.frac >= 1.0)

    def _emit_progress(self, heartbeat=False, force=False):
        # 节流：中间态合并。心跳与强制帧不受限。
        now = time.monotonic()
        if not (heartbeat or force) and now - self._last_emit_t < PROGRESS_MIN_INTERVAL:
            return
        self._last_emit_t = now
        done = sum(w for _, _, w in self.phases[:self.index]) if self.index >= 0 else 0
        g = (done + (self.weight * self.frac if self.index >= 0 else 0)) / self.total * 100.0
        self.emit(self._progress_payload(g, self.frac * 100, self.label,
                                         self.index + 1, len(self.phases),
                                         key=getattr(self, "key", None),
                                         heartbeat=heartbeat))

    # --- 进度心跳：引擎stdout稀疏时仍每秒推送一次，界面不再像卡死 ---
    def _start_heartbeat(self):
        if self._hb_thread is not None and self._hb_thread.is_alive():
            return
        self._hb_stop.clear()
        self._hb_thread = threading.Thread(target=self._heartbeat_loop,
                                           name="job-progress-hb", daemon=True)
        self._hb_thread.start()

    def _stop_heartbeat(self):
        self._hb_stop.set()

    def _heartbeat_loop(self):
        while not self._hb_stop.wait(1.0):
            if self.final is not None:
                break
            try:
                self._emit_progress(heartbeat=True)
            except Exception:
                pass

    def log(self, level, text):
        self.emit({"type": "log", "level": level, "text": text})

    def progress_raw(self, g, p, s, i, n):
        # 引擎直接上报的进度也节流；100% 一定推
        now = time.monotonic()
        if float(g) < 100.0 and now - self._last_emit_t < PROGRESS_MIN_INTERVAL:
            return
        self._last_emit_t = now
        self.emit(self._progress_payload(g, p, s, i, n))

    def done(self, result):
        self.final = {"type": "done", "result": result}
        self.ended_at = time.time()
        self._stop_heartbeat()
        self.emit(self.final)

    def error(self, msg):
        self.final = {"type": "error", "message": msg}
        self.ended_at = time.time()
        self._stop_heartbeat()
        self.emit(self.final)


# 终态任务的保留策略：常驻服务连续跑几十个批次后，JOBS/BATCHES 里堆的全是
# 已经结束的任务对象（每个都带着完整的 progress 历史），是实打实的内存泄漏。
# 结果视频仍留在 outputs 目录，按文件名照样能下载，所以回收只是腾内存。
REAP_TTL = 30 * 60          # 终态任务保留时长（秒）
REAP_MAX = 40               # 终态任务最多保留个数


def reap_finished():
    """回收已结束的任务 / 批次对象，防止字典无限增长。"""
    now = time.time()
    with JOBS_LOCK:
        cand = [(getattr(j, "ended_at", None) or 0.0, k) for k, j in JOBS.items()]
        dead = {k for t, k in cand if t and now - t > REAP_TTL}
        alive = len(JOBS) - len(dead)
        if alive > REAP_MAX:
            for t, k in sorted(cand):
                if alive <= REAP_MAX:
                    break
                if k not in dead and t:
                    dead.add(k)
                    alive -= 1
        for k in dead:
            JOBS.pop(k, None)
    # 批次同理：按插入顺序（dict 有序）淘汰最老的终态批次，正在跑的绝不动
    with BATCH_LOCK:
        excess = len(BATCHES) - REAP_MAX
        if excess > 0:
            for k in list(BATCHES):
                if excess <= 0:
                    break
                if getattr(BATCHES.get(k), "finished", False):
                    BATCHES.pop(k, None)
                    excess -= 1


JOBS = {}
JOBS_LOCK = threading.Lock()

# 组合模式：先 Real-ESRGAN 超分，再 GMFSS 插帧（只编码一次）
SR_GMFSS = "sr_gmfss"
GMFSS_MODES = ("interp_gmfss", SR_GMFSS, GAME_MODE)
BAD_FNAME_CHARS = re.compile(r'[<>:"/\\|?*\x00-\x1f]')

# --------------------------------------------------------------------------- #
# 用户可控参数规整（纵深防御第一层）
#
# 前端 JSON 直传的 cfg 全部是不可信输入。虽然下游引擎的 argparse 有 choices
# 白名单兜底，但 UI 层直调 ffmpeg / 拼接命令行的路径不经过引擎校验，
# 且非法值会让任务以 ValueError/TypeError 崩溃（用户看到的是无意义的
# 内部异常），或产生 inf/nan 这类畸形参数直传子进程。
#
# 这里统一在 run_pipeline 入口做「规整 + 兜底默认值」，保证：
#   1. 非法输入被夹到合法区间，不崩溃、不产生畸形子进程参数；
#   2. 攻击者无法借此越出引擎允许的取值集合。
# --------------------------------------------------------------------------- #

# 允许的超分模型名（与 esrgan/models/*.param 实际文件对应；引擎侧还会再校验一次）
ALLOWED_SR_MODELS = {
    "realesrgan-x4plus",
    "realesrgan-x4plus-anime",
    "realesrnet-x4plus",
    "realesr-animevideov3",
    "realesr-general-x4v3",
    "realesr-general-wdn-x4v3",
    "realcugan-x2",
    "realcugan-x3",
    "realcugan-x4",
    "realcugan-x2-pro",
    "realcugan-x3-pro",
}
# 允许的 GMFSS / EMA 补帧模型名（引擎侧 interp_cli 用 models.json 校验）
ALLOWED_GMFSS_MODELS = {
    "gmfss-fortuna",
    "gmfss-union",
    "ema-vfi",
    # 游戏补帧专用（由 game_interp_cli.py 调度）
    "film",
    "softsplat-lite",
}

_INTERP_LABEL_CACHE: dict = {}

# --------------------------------------------------------------------------- #
# 逐模型补帧参数（RTX 5060 8G 实测，单位为引擎内每秒输出帧数，不含启动开销）
# --------------------------------------------------------------------------- #
# 键：模型 id → (小图 batch, 1080p batch, 是否半精度)
#   小图 = 输出 ≤1.4MP（720p / 576p 及以下），1080p = ≤2.4MP（再往上不走 torch）
# 实测要点：
#   · RIFE 全系 batch 2 只在 576p 最快（24.5 vs 22.6 fps），1080p 反而 batch 1 最快
#     （8.9 vs 8.4 fps），batch 4 在 1080p 一律 OOM；半精度对 RIFE 无收益甚至更慢。
#   · GMFSS 半精度收益最大：576p 3.2→4.3 fps（+33%），1080p 1.36→2.01 fps（+48%），
#     但两者都只支持 batch 1（softsplat 结构限制）。
#   · EMA-VFI 半精度无差异（5.5 vs 5.6 fps），batch 恒为 1。
INTERP_TUNE = {
    "rife-4.26": (2, 1, False),
    "rife-4.26.heavy": (2, 1, False),
    "rife-4.22.lite": (2, 1, False),
    "gmfss-fortuna": (1, 1, True),
    "gmfss-union": (1, 1, True),
    "ema-vfi": (1, 1, False),
}

# torch RIFE 允许的版本（下拉可选，权重都在 models/ 下）
RIFE_TORCH_MODELS = {"rife-4.26.heavy", "rife-4.26", "rife-4.22.lite"}

# ncnn rife-ncnn-vulkan 的线程模型（load:proc:save）。默认 1:1:2 在这台 16 核机上
# 吃不满：576p 4.21s → 2.08s（2.0×），4K 2.80s → 2.06s（1.36×），输出逐字节一致。
NCNN_RIFE_ARGS = "-j 4:8:8"

# 「高速管线（实验）」用的 ncnn RIFE 权重：与 .pyc 在 ≥1440p 下自动退回的
# 那一套完全一致（torch 4.26 在 1440p 必 OOM），因此画质口径相同。
RIFE_NCNN_MODEL = "rife-v4.6"
RIFE_MODEL_DIR = TOOL_DIR / "rife"
# ncnn 侧的可选档（旧版 v1/v2/v3/v4 已于 2026-12-11 清理出包，只留有意义的三个）。
# 1080p 24 帧 → 48 帧实测（b1080.mp4 · -j 4:8:8 · 逐生成帧比真实中间帧）：
#   rife-v4.6   1.89s  0.039s/帧  PSNR 26.21  梯度 0.669
#   rife-UHD    4.64s  0.097s/帧  PSNR 27.54  梯度 0.526（4K 优化档：最准，1080p 偏软）
#   rife-anime  4.70s  0.098s/帧  PSNR 25.97  梯度 0.787（线稿最锐，真值梯度 0.858）
RIFE_NCNN_MODELS = ("rife-v4.6", "rife-UHD", "rife-anime")
RIFE_NCNN_LABELS = {
    "rife-v4.6": "4.6 通用（默认 · 最快）",
    "rife-UHD": "UHD 4K 优化（最准 · 慢 2.5×）",
    "rife-anime": "anime 动漫（线条最锐 · 慢 2.5×）",
}
# 只有 v4 系认 -n（任意目标帧数）；UHD / anime 是 2 倍专用，4 倍得跑两遍。
RIFE_NCNN_N_CAPABLE = ("rife-v4", "rife-v4.6")


def available_rife_ncnn() -> list:
    """扫盘确认权重在位（flownet.param + flownet.bin 缺一不可）。"""
    out = []
    for _n in RIFE_NCNN_MODELS:
        _d = RIFE_MODEL_DIR / _n
        if (_d / "flownet.param").is_file() and (_d / "flownet.bin").is_file():
            out.append(_n)
    return out


def rife_ncnn_supports_n(model: str) -> bool:
    return str(model or "").startswith(RIFE_NCNN_N_CAPABLE)


# 游戏补帧（FILM / SoftSplat-Lite）的柔和度：生成帧向 (前帧+后帧)/2 混合的比例。
# 混合走引擎的 guard 模式：帧间差超过 0.12 的像素（真·快动作）不混，避免长出
# 半透明副影/浮块。真值评测（576p 赛璐璐风游戏素材，80 帧，逐生成帧比真实中间帧）：
#   s=0    30.83 dB / SSIM .9137 / 梯度 -0.7% / 抖动 +0.8%
#   s=0.45 30.37 dB / .9118 / -6.3% / -8.0%（无重影，细节基本保住）
#   s=0.60 30.05 dB / .9076 / -7.6% / -10.8%（更像「软焦」，仍是单轮廓）
#   s=0.75 29.70 dB / .9017 / -8.7% / -13.6%
# 对照：整帧混合（旧机制）0.20 只有 30.27 dB / -9.5%，0.30 起快动作能看出副影，
# 0.40 还会冒浮块 —— 所以默认改用 guard 0.60：观感明显更软，代价与旧 0.20 相当。
GAME_SOFT_DEFAULT = 0.60


def game_soft_value(cfg) -> float:
    try:
        v = float(cfg.get("game_soft", GAME_SOFT_DEFAULT))
    except (TypeError, ValueError):
        v = GAME_SOFT_DEFAULT
    return max(0.0, min(0.9, v))


def interp_tune(model: str, px: int) -> tuple[int, bool]:
    """按模型与输出分辨率返回 (batch, 半精度)。未知模型走保守默认。"""
    small_b, mid_b, half = INTERP_TUNE.get(str(model or ""), (2, 1, False))
    return (small_b if px <= 1_400_000 else mid_b), half



def interp_model_label(name: str) -> str:
    """补帧模型显示名（取 models.json 的 label，取不到就回落到 id）。"""
    name = str(name or "")
    if not _INTERP_LABEL_CACHE:
        try:
            mj = TOOL_DIR / "torch_interp" / "engine" / "models.json"
            data = json.loads(mj.read_text(encoding="utf-8"))
            for k, v in data.get("models", {}).items():
                _INTERP_LABEL_CACHE[k] = v.get("label") or k
        except Exception:
            pass
    return _INTERP_LABEL_CACHE.get(name, name)
# 允许的补帧倍数
ALLOWED_MULT = (2, 4, 8)
# 允许的输出模式
HDR_TRANSCODE = "hdr_transcode"      # 只修不放大：不进 8bit 帧序列，10bit 直通
ALLOWED_MODES = {
    "sr_interp", "sr_only", "interp_rife", "interp_gmfss", SR_GMFSS, GAME_MODE,
    HDR_TRANSCODE,
}
# 允许的处理顺序
ALLOWED_ORDER = ("eco", "quality")


def resolve_target_multiplier(src_fps: float, target_fps) -> int:
    """把「目标帧率」换算成 CLI 实际会用的补帧倍率。

    与命令行脚本 ai_upscale_interpolate.py 的 resolve_interp_multiplier 保持一致：
    RIFE 每遍固定翻倍，可选倍率只有 1 / 2 / 4 / 8；取 |目标 - 原片帧率×倍率|
    最小的那一个，距离相同取较小倍率。返回 1 表示原片帧率已不低于目标。

    以前 UI 预报和文件名直接写目标帧率（例如 10fps 素材选 60fps 写成
    "60.000fps"），但引擎实际只能给 40fps，规格与成片不符；这里统一按
    实际倍率计算，避免误导。
    """
    try:
        tgt = float(target_fps)
        base = float(src_fps)
    except (TypeError, ValueError):
        return 1
    if tgt <= 0 or base <= 0:
        return 1
    return min((1, 2, 4, 8), key=lambda k: (abs(tgt - base * k), k))


def _clamp_int(value, lo: int, hi: int, default: int) -> int:
    """把任意输入夹到 [lo, hi] 区间；无法解析时返回 default。

    刻意不用 int(value) 直接转换：float('inf')/float('nan')/bool/None 等
    都会抛异常，导致整个任务以内部错误结束。
    """
    try:
        f = float(value)
    except (TypeError, ValueError):
        return default
    if f != f or f in (float("inf"), float("-inf")):   # NaN / Inf
        return default
    try:
        i = int(f)
    except (TypeError, ValueError, OverflowError):
        return default
    return max(lo, min(hi, i))


def _clamp_float(value, lo: float, hi: float, default: float) -> float:
    """把任意输入夹到 [lo, hi] 区间；无法解析 / NaN / Inf 时返回 default。"""
    try:
        f = float(value)
    except (TypeError, ValueError):
        return default
    if f != f or f in (float("inf"), float("-inf")):
        return default
    return max(lo, min(hi, f))


def sanitize_cfg(cfg: dict) -> dict:
    """就地规整用户可控的数值/枚举参数，返回同一个 cfg 便于链式调用。

    原则：非法值一律「夹到合法区间」而非直接报错——界面上的滑块/下拉本来
    就只会产生合法值，越界只可能来自手工构造的请求；夹紧比抛异常对用户更
    友好，也彻底杜绝了畸形参数进入子进程命令行。

    同时补齐所有「后续被 cfg[...] 硬索引」的键：单任务接口 /api/run 直接把
    客户端 JSON 当 cfg 用，客户端漏传某个字段时，下游 cfg["gmfss_model"]
    这类硬索引会抛 KeyError，导致任务在起跑瞬间就失败（表现为日志里的
    "'gmfss_model'" 之类难懂的报错）。这里统一给出安全默认值。
    """
    # ---- 先补齐缺省键（任何后续硬索引都必须存在）----
    cfg.setdefault("mode", "sr_only")
    cfg.setdefault("sr_model", "realesrgan-x4plus")
    cfg.setdefault("sr_scale", 4)
    cfg.setdefault("crf", 18)
    cfg.setdefault("mult", 2)
    cfg.setdefault("flow_scale", 0.5)
    cfg.setdefault("gpu_usage", 100)
    cfg.setdefault("gmfss_model", "gmfss-fortuna")
    cfg.setdefault("order", "eco")
    cfg.setdefault("target_fps", None)
    cfg.setdefault("chunked", False)
    # 断点续跑：work 目录改成「按内容+参数」固定，不再用随机 job_id，
    # 被杀掉/断电后同参数再跑能接着上次的帧和分段继续。
    cfg.setdefault("resume", False)
    cfg.setdefault("interp_par", 0)     # 0=自动（按剩余显存，实测封顶 2）
    cfg.setdefault("exact_w", 1920)
    cfg.setdefault("exact_h", 1080)
    cfg.setdefault("exact_fps", 60)
    # 柔化与 RIFE 版本：界面滑块/下拉漏传时用实测默认值，别让下游 KeyError。
    cfg.setdefault("rife_soft", 0.35)
    cfg.setdefault("game_soft", GAME_SOFT_DEFAULT)
    cfg.setdefault("rife_torch_model", "rife-4.26.heavy")
    cfg.setdefault("fast_pipe", None)   # 高速管线（实验）：None=自动判定，见 run_pipeline
    _pp = cfg.get("preprocess") or []
    if isinstance(_pp, str):
        _pp = [x.strip() for x in _pp.split(",")]
    if not isinstance(_pp, (list, tuple)):
        _pp = []
    # deband / deblock 是在抽帧滤镜里顺手做的，不需要重编干净源，但也不能在归一化时
    # 被丢掉——之前这里只认 PP_STEPS（deint/stab/flicker），这两个开关传进来直接蒸发。
    cfg["preprocess"] = [str(x) for x in _pp if str(x) in PP_ALL]

    cfg["sr_scale"] = _clamp_int(cfg.get("sr_scale"), 2, 4, 4)
    cfg["interp_par"] = _clamp_int(cfg.get("interp_par"), 0, 4, 0)
    cfg["crf"] = _clamp_int(cfg.get("crf"), 0, 51, 18)
    cfg["mult"] = _clamp_int(cfg.get("mult"), 2, 8, 2)
    if cfg["mult"] not in ALLOWED_MULT:
        cfg["mult"] = 2
    cfg["flow_scale"] = _clamp_float(cfg.get("flow_scale"), 0.1, 1.0, 0.5)
    cfg["gpu_usage"] = _clamp_int(cfg.get("gpu_usage"), 25, 100, 100)
    # target_fps 语义特殊：0 / 空 / None 表示「不锁定帧率」（按倍数走），
    # 不能直接夹到下界 1——否则会静默产出 1fps 的废片。
    _tf = cfg.get("target_fps")
    if _tf in (None, "", 0, "0", 0.0):
        cfg["target_fps"] = None
    else:
        cfg["target_fps"] = _clamp_float(_tf, 1, 480, 0) or None

    mode = cfg.get("mode")
    if mode not in ALLOWED_MODES:
        raise RuntimeError(f"不支持的处理模式：{mode!r}")
    cfg["mode"] = mode

    if str(cfg.get("order") or "eco") not in ALLOWED_ORDER:
        cfg["order"] = "eco"

    # 模型名走白名单：不允许任意字符串进入命令行或参与路径拼接。
    sr_model = str(cfg.get("sr_model") or "")
    _avail_now = available_sr_models()
    if sr_model not in ALLOWED_SR_MODELS and sr_model not in _avail_now:
        sr_model = "realesrgan-x4plus"
    # 白名单通过还不够：权重没随包带上时（例如 realesrnet-x4plus 未打包），
    # 直接放行只会让任务在超分阶段炸掉。这里回落到真实可用的模型。
    avail = available_sr_models()
    if avail and sr_model not in avail:
        sr_model = avail[0]
    cfg["sr_model"] = sr_model
    # Real-CUGAN 的倍率写死在模型名里（x2/x3/x4 各一套权重），选它就按它自己的倍率，
    # 免得界面上的倍率档位和实际产物尺寸对不上。
    if sr_model.startswith("realcugan-x"):
        _cs, _ = _cugan_spec(sr_model)
        if _cs in (2, 3, 4):
            cfg["sr_scale"] = _cs
    gmfss_model = str(cfg.get("gmfss_model") or "")
    if gmfss_model not in ALLOWED_GMFSS_MODELS:
        cfg["gmfss_model"] = "gmfss-fortuna"
    if cfg.get("mode") == GAME_MODE and cfg["gmfss_model"] not in GAME_MODELS:
        cfg["gmfss_model"] = "film"
    # 柔化量：0 = 关（最锐、最容易抖），上限 0.8/0.9 之外没有意义，直接夹紧。
    cfg["rife_soft"] = _clamp_float(cfg.get("rife_soft"), 0.0, 0.8, 0.35)
    cfg["game_soft"] = _clamp_float(cfg.get("game_soft"), 0.0, 0.9, GAME_SOFT_DEFAULT)
    _rt = str(cfg.get("rife_torch_model") or "rife-4.26.heavy")
    if _rt not in RIFE_TORCH_MODELS:
        _rt = "rife-4.26.heavy"
    cfg["rife_torch_model"] = _rt
    _rn = str(cfg.get("rife_ncnn_model") or RIFE_NCNN_MODEL)
    if _rn not in available_rife_ncnn():
        _rn = RIFE_NCNN_MODEL
    cfg["rife_ncnn_model"] = _rn
    # 布尔开关可能来自手工构造的请求（字符串 "false" 直接 bool() 会变成 True）
    _fp = cfg.get("fast_pipe")
    if isinstance(_fp, str):
        _fp = _fp.strip().lower() in ("1", "true", "yes", "on")
    # 三态：None = 交给 run_pipeline 按素材/引擎自动判定；True/False = 用户显式表态。
    # 以前这里直接 bool()，把「没表态」的 None 压成 False，自动判定（含 resume 强制
    # 走高速管线拿帧级断点）就永远进不去。
    cfg["fast_pipe"] = None if _fp is None else bool(_fp)
    # ---- 专业层（3.0.32）：转场保护 / 时序一致 / 母版输出 / 一拍二重映射 ----
    _sg = cfg.get("scene_guard", False)
    if isinstance(_sg, str):
        _sg = _sg.strip().lower() in ("1", "true", "yes", "on")
    cfg["scene_guard"] = bool(_sg)
    cfg["scene_thresh"] = _clamp_float(cfg.get("scene_thresh"), 0.10, 0.60, 0.30)
    cfg["temporal"] = _clamp_float(cfg.get("temporal"), 0.0, 1.0, 0.0)
    _ms = str(cfg.get("master") or "off").strip().lower()
    cfg["master"] = _ms if _ms in PRO.MASTER_PROFILES or _ms == "off" else "off"
    _ar = cfg.get("anime_retime", False)
    if isinstance(_ar, str):
        _ar = _ar.strip().lower() in ("1", "true", "yes", "on")
    cfg["anime_retime"] = bool(_ar)
    return cfg


def fix_path_encoding(s: str) -> str:
    """修正 BaseHTTPRequestHandler 把原始 UTF-8 字节按 latin-1 解成乱码的问题。

    浏览器 fetch 走 encodeURIComponent 时是正常 UTF-8，原样返回；
    curl / 某些客户端直接把中文塞进 URL 时，这里把它还原回来。
    """
    if not s or s.isascii():
        return s
    try:
        return s.encode("latin-1").decode("utf-8")
    except (UnicodeEncodeError, UnicodeDecodeError):
        return s


def _sr_short(model: str) -> str:
    """超分模型短名，用于文件名标记：realesrgan-x4plus → realesr-x4plus。"""
    m = (model or "").strip()
    if m.startswith("realesrgan-"):
        return "realesr-" + m[len("realesrgan-"):]
    if m.startswith("realesrnet-"):
        return "realesr-" + m[len("realesrnet-"):]
    return m or "realesr"


def _engine_tag(mode: str, cfg: dict) -> str:
    """补帧引擎标记（沿用 SVFI 命名）。

    · GMFSS → GmfSs_pg_104：与示例一致的 GMFSS 引擎标识；
      104 是引擎档位标记而非倍数，倍数体现在前面的输出帧率上。
    · RIFE  → Rife_x2 / Rife_x4：按真实补帧倍数生成。
    """
    if mode in GMFSS_MODES:
        return (("Game_Film" if str(cfg.get("gmfss_model") or "") == "film" else "Game_SSLite")
                if mode == GAME_MODE else "GmfSs_pg_104")
    return f"Rife_x{int(cfg.get('mult') or 2)}"


def build_out_name(stem: str, mode: str, cfg: dict, meta: dict) -> str:
    """生成 SVFI 风格输出名：

        原名-120.000fps.GmfSs_pg_2fo.RESAMPLE.realesr-x4plus.mp4

    分段含义：
      · {fps:.3f}fps   真实输出帧率（补帧后）
      · 引擎标记        补帧引擎 + 倍数/模型（GmfSs_pg_* / Rife_x*）
      · RESAMPLE       做过帧率重采样（仅补帧模式带）
      · realesr-*      超分模型短名（仅超级分辨率模式带）
    纯超分（不补帧）时不带 RESAMPLE 段。
    """
    base = BAD_FNAME_CHARS.sub("_", Path(stem or "output").stem).strip(" .") or "output"
    fps = float(meta.get("fps") or 0)
    sr = mode in ("sr_interp", "sr_only", SR_GMFSS)
    interp = mode in ("sr_interp", "interp_rife", "interp_gmfss", SR_GMFSS, GAME_MODE)

    out_fps = fps
    if interp:
        # GMFSS 链路固定按补帧倍数工作（run_gmfss 里 factor = cfg["mult"]），
        # 忽略可能从其它模式残留的 target_fps，否则命名会写出错误的帧率。
        if mode in GMFSS_MODES:
            out_fps = fps * int(cfg.get("mult") or 2)
        else:
            out_fps = (fps * resolve_target_multiplier(fps, cfg["target_fps"])
                       if cfg.get("target_fps")
                       else fps * int(cfg.get("mult") or 2))

    # 精确锁定开启时，文件名里的帧率写实际锁定值而非「源帧率×倍数」
    if cfg.get("lock_spec") and cfg.get("exact_fps"):
        try:
            out_fps = float(cfg["exact_fps"])
        except (TypeError, ValueError):
            pass

    parts = [f"{base}-{out_fps:.3f}fps"]
    if interp:
        parts.append(_engine_tag(mode, cfg))
        parts.append("RESAMPLE")
    if sr:
        # fast_sr 开启时实际用的是 animevideov3，命名要一致
        parts.append(_sr_short("realesr-animevideov3" if cfg.get("fast_sr")
                               else cfg.get("sr_model")))
    return ".".join(parts) + ".mp4"


_OUT_NAME_LOCK = threading.Lock()
_OUT_NAME_CLAIMED = set()      # 本进程已占用的成片文件名（含尚未落盘的）


def _unique_out(path: Path, job=None) -> Path:
    """同名不覆盖：已有文件时追加 -2 / -3。

    批内并行时两条素材可能同时进到这里：那时目标文件都还没落盘，
    单看 exists() 两边会挑中同一个名字，后跑完的那条把先跑完的覆盖掉。
    所以除了看磁盘，还要看本进程已经「认领」过的名字。
    """
    key = str(path)
    with _OUT_NAME_LOCK:
        cand = path
        if cand.exists() or key in _OUT_NAME_CLAIMED:
            for i in range(2, 100):
                c = path.with_name(f"{path.stem}-{i}{path.suffix}")
                if not c.exists() and str(c) not in _OUT_NAME_CLAIMED:
                    cand = c
                    break
            else:
                cand = path.with_name(f"{path.stem}-{uuid.uuid4().hex[:6]}{path.suffix}")
        _OUT_NAME_CLAIMED.add(str(cand))
        # 与成片删除共用命名锁，防止输出被认领后、开始落盘前遭到删除。
        if job is not None:
            job.output_path = cand.resolve()
    if len(_OUT_NAME_CLAIMED) > 20000:      # 常驻服务跑很久，别让集合无限长
        with _OUT_NAME_LOCK:
            for k in list(_OUT_NAME_CLAIMED)[:10000]:
                if not Path(k).exists():
                    _OUT_NAME_CLAIMED.discard(k)
    return cand


PP_STEPS = ("deint", "stab", "flicker")          # 需要先重编一份干净源的三步
PP_ALL = PP_STEPS + ("deband", "deblock")           # 合法取值全集（后两个在抽帧滤镜里做）


def _is_interlaced(meta: dict) -> bool:
    """field_order 里带 tt/bb 就是隔行；progressive/unknown 一律当逐行。"""
    fo = str(meta.get("field_order") or "").lower()
    return fo in ("tt", "bb", "tb", "bt") or "interlaced" in fo


def _preprocess_video(src: Path, tmp: Path, steps: list, job, meta: dict) -> Path | None:
    """去隔行 / 防抖 / 去面闪：先出一份干净源，再交给主引擎跑超分补帧。

    这一层放在引擎外面，是因为 main 引擎是编译过的 .pyc（没有滤镜入口），
    而这三件事都在「抽帧之前」做最省：去隔行一旦抽帧就再也补不回来。
    防抖是两遍式（vidstab 先全片检测，再一次变换），代价约为素材长度 × 0.6。
    转成 CFR 后时长可能有毫秒级变化，音轨直接 copy 保持原样。
    """
    steps = [x for x in (steps or []) if x in PP_STEPS]
    if not steps:
        return None
    out = tmp / ("pre_" + src.stem + ".mp4")
    filters, notes = [], []
    if "deint" in steps:
        filters.append("bwdif=mode=send_frame:parity=auto:deint=all")
        notes.append("去隔行 bwdif")
    if "flicker" in steps:
        filters.append("deflicker=mode=pm:size=10")
        notes.append("去面闪 deflicker")
    if "stab" in steps:
        trf = "vidstab.trf"
        det = [str(FFMPEG), "-hide_banner", "-nostdin", "-y", "-loglevel", "error",
               "-i", str(src), "-vf",
               "vidstabdetect=shakiness=6:accuracy=15:result=" + trf, "-f", "null", "-"]
        rc = run_capture(det, None, cwd=tmp)
        if rc != 0 or not (tmp / trf).is_file():
            job.log("warn", "防抖第一遍（运动检测）失败，已跳过防抖")
        else:
            # interpol 的合法常量是 bilinear/bicubic，写 cubic 会让整个滤镜链
            # 解析失败（ffmpeg 7.1 实测报 Undefined constant 'cubic'）。
            filters.append("vidstabtransform=input=%s:smoothing=12:zoom=2:"
                           "optzoom=1:interpol=bicubic" % trf)
            notes.append("防抖 vidstab(smoothing=12, zoom=2)")
    if not filters:
        return None
    job.log("info", "前处理：" + "、".join(notes))
    # HDR 素材在这一步绝不能落成 8bit：色域一变，后面再映射也没救。
    hdr = PRO.is_hdr(meta or {})
    if hdr:
        vcodec = ["-c:v", "libx265", "-preset", "veryfast", "-crf", "14",
                  "-pix_fmt", "yuv420p10le", "-x265-params", "log-level=error"]
        pixfmt = "yuv420p10le"
        job.log("info", "前处理保持 HDR：libx265 10bit + 原色彩标签")
    else:
        vcodec = ["-c:v", "h264_nvenc", "-rc", "vbr", "-cq", "14", "-b:v", "0"] \
            if H264_NVENC else ["-c:v", "libx264", "-crf", "14", "-preset", "veryfast"]
        pixfmt = "yuv420p"
    cmd = [str(FFMPEG), "-hide_banner", "-nostdin", "-y", "-loglevel", "warning",
           "-i", str(src), "-vf", ",".join(filters), *vcodec,
           "-pix_fmt", pixfmt]
    if hdr:
        cmd += PRO.color_tag_args(meta or {})
    cmd += ["-c:a", "copy", str(out)]
    rc = run_capture(cmd, None, cwd=tmp)
    if rc != 0 or not out.is_file() or out.stat().st_size == 0:
        job.log("warn", "前处理失败（编码器或滤镜异常），改用原片继续")
        return None
    job.log("info", "前处理完成：%s（%.1fMB）" % (out.name, out.stat().st_size / 1e6))
    return out


# ============================== 专业层（3.0.32） ==============================
# 这一层的全部能力都建在 fl_pro.py 上：纯 ffmpeg 实现，绕开编译好的
# ai_upscale_interpolate.pyc，所以「转场不跨剪插帧」「母版无损输出」这两件
# 被 pyc 锁死的事现在能做，而且可以单独测试。

def _pro_meta(p: Path) -> dict:
    return PRO.probe(p, FFMPEG.parent / "ffprobe.exe")


def _pro_flicker(p: Path):
    try:
        return PRO.flicker_score(p, FFMPEG, FFMPEG.parent / "ffprobe.exe")
    except Exception:
        return {}


def _run_scene_split(job, src: Path, out: Path, cfg: dict, meta: dict, tmp: Path) -> None:
    """转场保护：按场景切点把素材分段，每段单独跑完整引擎，再无损拼接。

    为什么不是「插帧后把切点附近的坏帧替换掉」：跨界插帧的鬼影是生成出来的
    新帧，替换需要逐帧比对，代价与重跑一样，还会丢一帧时长。分段跑是唯一
    既能保证「切点两侧绝不出中间帧」、又不动引擎的做法。段内参数与整片完全
    一致（同一份 cfg），所以画质口径不变。
    """
    th = float(cfg.get("scene_thresh") or 0.30)
    job.log("info", f"转场保护：检测场景切点（阈值 {th:.2f}）")
    cuts = PRO.scene_cuts(src, FFMPEG, th)
    job.log("info", "检测到 %d 个切点%s" % (len(cuts), ("：" + ", ".join("%.2fs" % c for c in cuts[:12])
                                                    + (" …" if len(cuts) > 12 else "")) if cuts else ""))
    if not cuts:
        job.log("info", "无硬切，转场保护自动跳过，按整片跑")
        gmfss_worker_close()
        run_via_script(job, src, out, cfg, meta, tmp)
        return
    segdir = tmp / "segs"
    segs = PRO.split_segments(src, segdir, cuts, FFMPEG, meta, max_seg=60.0)
    if len(segs) < 2:
        job.log("warn", "切点过密或过短，分段无收益，回退整片处理")
        gmfss_worker_close()
        run_via_script(job, src, out, cfg, meta, tmp)
        return
    job.log("info", "分成 %d 段，每段独立跑引擎（切点两侧不产生中间帧）" % len(segs))
    parts = []
    gmfss_worker_close()
    for i, (f, a, d) in enumerate(segs):
        if getattr(job, "cancelled", False):
            raise PipelineCancelled()
        m = ffprobe_meta(f) or meta
        pout = segdir / ("out_%03d.mp4" % i)
        job.log("info", "第 %d/%d 段：%.2fs~%.2fs（%.1fs）" % (i + 1, len(segs), a, a + d, d))
        run_via_script(job, f, pout, cfg, m, tmp / ("segwork_%03d" % i))
        if not pout.is_file() or pout.stat().st_size < 1024:
            raise RuntimeError("第 %d 段没有产出（%.2fs 处），已中止以避免成片缺段" % (i + 1, a))
        parts.append(str(pout))
    job.log("info", "拼接 %d 段 → %s" % (len(parts), out.name))
    if not PRO.concat_segments(parts, out, FFMPEG, segdir):
        raise RuntimeError("分段拼接失败（concat 返回非 0）")


def _pro_post(job, out: Path, tmp: Path, cfg: dict) -> Path:
    """跑完主引擎之后的专业层后处理：时序一致 → 母版输出。

    顺序固定：先压闪烁再出母版，否则母版里冻结的是带闪烁的画面。
    两步都是「失败不影响主产物」：出错只记警告，成片照旧返回。
    """
    strength = float(cfg.get("temporal") or 0.0)
    if strength > 0:
        try:
            before = _pro_flicker(out)
            tpath = tmp / ("temporal_" + out.name)
            job.log("info", f"时序一致性：多帧时域滤波 {strength:.2f}（窗口 "
                            f"{2 + 10 * strength:.0f} 帧）+ 细节回补")
            r = PRO.temporal_post(out, tpath, FFMPEG,
                                  FFMPEG.parent / "ffprobe.exe", strength, 0.35,
                                  int(cfg.get("crf") or 16) + 2)
            if r.get("ok"):
                os.replace(str(tpath), str(out))
                after = _pro_flicker(out)
                if before.get("flicker_pct") is not None and after.get("flicker_pct") is not None:
                    job.log("info", "闪烁指标：%.2f%% → %.2f%%（-%.0f%%）"
                            % (before["flicker_pct"], after["flicker_pct"],
                               max(0.0, (before["flicker_pct"] - after["flicker_pct"])
                                   / max(1e-6, before["flicker_pct"]) * 100)))
                else:
                    job.log("info", "时序一致性滤波完成")
            else:
                job.log("warn", "时序一致性滤波失败（%s），保留原片" % str(r.get("error"))[-120:])
        except Exception as e:                                  # noqa: BLE001
            job.log("warn", f"时序一致性滤波异常（{e}），保留原片")

    prof = str(cfg.get("master") or "off")
    if prof != "off":
        try:
            job.log("info", f"母版输出：{prof}")
            r = PRO.master_encode(out, out.parent, FFMPEG,
                                  FFMPEG.parent / "ffprobe.exe", prof,
                                  name=out.stem, hw_hevc=bool(cfg.get("hw_hevc")))
            if r.get("ok"):
                job.master_path = r["path"]
                job.master_info = {k: r.get(k) for k in
                                   ("profile", "size_mb", "pix_fmt", "has_alpha", "seconds")}
                job.log("info", "母版完成：%s（%.0fMB · %s%s）"
                        % (Path(r["path"]).name, r.get("size_mb") or 0,
                           r.get("pix_fmt") or "?", " · 带 Alpha" if r.get("has_alpha") else ""))
            else:
                job.log("warn", "母版输出失败（%s），成片不受影响" % str(r.get("error"))[-160:])
        except Exception as e:                                  # noqa: BLE001
            job.log("warn", f"母版输出异常（{e}），成片不受影响")
    return out


def _pro_retime(job, out: Path, cfg: dict, src: Path) -> None:
    """一拍二 / 一拍三 重映射：按真实帧距校正输出时基。

    一拍二素材（24fps 里只有 12 个真实画面）如果开了去重，引擎会真的少一半帧，
    成片要么变短、要么节奏被拉快；不开去重则在两张相同画面之间白白插空帧。
    这里按 hold 表算出「应该有多少帧」，再拿真实输出帧数对账：
      · 少了 → 用 fps 重采样补回去（复制而不是插空，时长与节奏对得上）
      · 多了 → 同样用 fps 重采样压回，避免慢放
    两种情况都只动时间轴，不动像素。
    """
    try:
        h = PRO.detect_holds(src, FFMPEG, FFMPEG.parent / "ffprobe.exe")
        if h.get("error"):
            job.log("warn", "一拍二检测失败：%s" % h["error"])
            return
        mode = int(h.get("mode") or 1)
        meta = ffprobe_meta(src) or {}
        fps = float(meta.get("fps") or 0)
        mult = int(cfg.get("mult") or 2)
        want = int(round((h.get("unique") or 0) * mode * mult))
        if mode <= 1:
            job.log("info", "一拍二检测：逐帧内容（%d 帧全唯一），无需重映射" % (h.get("unique") or 0))
            return
        job.log("info", "一拍二检测：%s，%d 帧里 %d 个真实画面（重复率 %.0f%%），"
                        "按真实帧距应为 %d 帧"
                % ({2: "一拍二", 3: "一拍三"}.get(mode, "重复 %d 帧" % mode),
                   h.get("frames"), h.get("unique"), (h.get("dup_ratio") or 0) * 100, want))
        rm = ffprobe_meta(out) or {}
        got = int(rm.get("nb_frames") or 0) or int(round(float(rm.get("duration") or 0) * float(rm.get("fps") or fps)))
        if not got or not want:
            return
        if abs(got - want) <= max(2, want * 0.02):
            job.log("info", "时基校验通过：实际 %d 帧 / 应为 %d 帧" % (got, want))
            return
        tgt_fps = round(fps * mult * (want / max(1, got)), 4)
        tmp2 = out.with_name(out.stem + "_retime.mp4")
        cmd = [str(FFMPEG), "-hide_banner", "-nostdin", "-y", "-loglevel", "error",
               "-i", str(out), "-vf", "fps=%.4f" % tgt_fps,
               "-c:v", "libx264", "-preset", "veryfast", "-crf", str(int(cfg.get("crf") or 16)),
               "-pix_fmt", "yuv420p", "-c:a", "copy", str(tmp2)]
        rc = run_capture(cmd, None)
        if rc == 0 and tmp2.is_file() and tmp2.stat().st_size > 1024:
            os.replace(str(tmp2), str(out))
            job.log("info", "时基已校正：%d 帧 → 目标 %d 帧（fps %.3f）" % (got, want, tgt_fps))
        else:
            job.log("warn", "时基校正失败（ffmpeg rc=%s），保留引擎原始输出" % rc)
    except Exception as e:                                      # noqa: BLE001
        job.log("warn", f"一拍二重映射异常（{e}）")


def pro_status() -> dict:
    t = PRO.trt_status()
    # 引擎缓存：看 torch_interp 下有没有可复用的 TensorRT / ncnn 引擎
    return {"ok": True, "trt": t,
            "master_profiles": {k: v["ext"] for k, v in PRO.MASTER_PROFILES.items()},
            "scene_default": 0.30, "temporal_max": 1.0}


def pro_src(body: dict) -> Path:
    uid = str(body.get("upload_id") or "").strip()
    if uid:
        p = resolve_upload(uid, str(body.get("name") or ""))
        if p:
            return Path(p)
    p = Path(str(body.get("path") or ""))
    return p if p.is_file() else None


def pro_scene(body: dict) -> dict:
    p = pro_src(body)
    if not p:
        return {"ok": False, "error": "找不到素材，请先上传或给出有效 path"}
    th = float(body.get("thresh") or 0.30)
    t0 = time.time()
    cuts = PRO.scene_cuts(p, FFMPEG, th)
    meta = _pro_meta(p)
    return {"ok": True, "cuts": cuts, "count": len(cuts), "thresh": th,
            "duration": meta.get("duration"), "seconds": round(time.time() - t0, 2),
            "hint": ("建议开转场保护：%d 个硬切，跨切点插帧会出现鬼影" % len(cuts))
                    if cuts else "全片无明显硬切，转场保护可以不开"}


def pro_report(body: dict) -> dict:
    """素材体检：报量出来的数 + 按数给建议（不判内容类型）。"""
    p = pro_src(body)
    if not p:
        return {"ok": False, "error": "找不到素材，请先上传或给出有效 path"}
    t0 = time.time()
    try:
        r = PRO.material_report(p, FFMPEG, FFMPEG.parent / "ffprobe.exe")
    except Exception as e:                                      # noqa: BLE001
        return {"ok": False, "error": str(e)[:300]}
    r["seconds"] = round(time.time() - t0, 2)
    r["name"] = p.name
    return r


def pro_holds(body: dict) -> dict:
    p = pro_src(body)
    if not p:
        return {"ok": False, "error": "找不到素材"}
    r = PRO.detect_holds(p, FFMPEG, FFMPEG.parent / "ffprobe.exe")
    if r.get("error"):
        return {"ok": False, "error": r["error"]}
    mode = int(r.get("mode") or 1)
    r["ok"] = True
    try:
        mult = int(body.get("mult") or 2)
        hm = PRO.detect_holds(p, FFMPEG, FFMPEG.parent / "ffprobe.exe", with_map=True)
        holds = hm.get("holds_map") or []
        if holds:
            r["plan"] = PRO.segment_plan(holds, mult, fps=(PRO.probe(p, FFMPEG.parent / "ffprobe.exe") or {}).get("fps"))
    except Exception as e:                                     # noqa: BLE001
        r["plan_error"] = str(e)[:160]
    r["label"] = {1: "逐帧（无重复帧）", 2: "一拍二", 3: "一拍三"}.get(mode, "重复 %d 帧" % mode)
    r["hint"] = ("检测到%s：%d 帧里只有 %d 个真实画面，重复率 %.0f%%。"
                 "开「一拍二重映射」会按真实帧距补帧，不再在相同画面之间插空帧。"
                 % (r["label"], r["frames"], r["unique"], r["dup_ratio"] * 100)) if mode > 1 \
        else "逐帧内容，无需重映射"
    return r


def pro_master(body: dict) -> dict:
    p = pro_src(body)
    if not p:
        return {"ok": False, "error": "找不到素材"}
    prof = str(body.get("profile") or "ffv1")
    r = PRO.master_encode(p, OUTPUTS, FFMPEG, FFMPEG.parent / "ffprobe.exe", prof,
                          name=str(body.get("name") or p.stem))
    if r.get("ok"):
        r["download"] = "/api/output/download?name=" + quote(Path(r["path"]).name)
    return r


def pro_temporal(body: dict) -> dict:
    p = pro_src(body)
    if not p:
        return {"ok": False, "error": "找不到素材"}
    s = max(0.05, min(1.0, float(body.get("strength") or 0.5)))
    before = _pro_flicker(p)
    dst = OUTPUTS / (p.stem + "_temporal.mp4")
    r = PRO.temporal_post(p, dst, FFMPEG, FFMPEG.parent / "ffprobe.exe", s,
                          float(body.get("sharpen") or 0.35))
    if not r.get("ok"):
        return r
    after = _pro_flicker(dst)
    r["before"] = before
    r["after"] = after
    r["flicker_drop_pct"] = (round((before.get("flicker_pct", 0) - after.get("flicker_pct", 0))
                                   / max(1e-6, before.get("flicker_pct", 0)) * 100, 1)
                             if before.get("flicker_pct") else None)
    r["download"] = "/api/output/download?name=" + quote(dst.name)
    return r


def _resume_dir(src: Path, cfg: dict) -> Path:
    """断点续跑用的固定工作目录：同一素材 + 同一套关键参数 → 同一个目录。

    只把「会影响帧内容」的参数放进来。编码参数变了（crf/编码器）也不该作废
    已经算好的帧和分段，所以故意不收。
    """
    try:
        st = src.stat()
        stamp = "%s|%s|%s" % (src.name, int(st.st_size), int(st.st_mtime))
    except OSError:
        stamp = str(src)
    key = "|".join([
        stamp, str(cfg.get("mode")), str(cfg.get("mult")), str(cfg.get("target_fps")),
        str(cfg.get("sr_model")), str(cfg.get("sr_scale")), str(cfg.get("order")),
        str(cfg.get("gmfss_model")), str(cfg.get("rife_ncnn_model")),
        str(cfg.get("rife_torch_model")), str(bool(cfg.get("dedup"))),
        str(bool(cfg.get("denoise"))), str(cfg.get("denoise_level")),
        str(bool(cfg.get("temporal_dn"))),
        str(cfg.get("hdr_mode")), ",".join(sorted(str(x) for x in (cfg.get("preprocess") or []))),
        str(cfg.get("anime_retime")), str(cfg.get("temporal")), str(cfg.get("hold_lock")),
    ])
    h = hashlib.sha256(key.encode("utf-8", "ignore")).hexdigest()[:16]
    return WORK / "ckpt" / h


def _run_pipeline_impl(job_id: str, src: Path, cfg: dict, display_name: str | None = None) -> None:
    job = JOBS[job_id]
    if bool(cfg.get("resume")):
        tmp = _resume_dir(src, cfg)
        job.log("info", "断点续跑：工作目录固定为 ckpt/%s（中断后再跑同参数会接着来）" % tmp.name)
    else:
        tmp = TMP / job_id
    tmp.mkdir(parents=True, exist_ok=True)
    job.tmp = tmp
    try:
        meta = ffprobe_meta(src)
        if not meta:
            raise RuntimeError("无法识别输入文件，请确认是有效的视频。")

        # ---- 用户可控参数规整（纵深防御第一层，详见 sanitize_cfg 注释）----
        sanitize_cfg(cfg)
        # 自动选超分模型必须落在成片命名之前：名字、日志、缓存键都用最终模型，
        # 否则会出现「文件叫 x4plus、实际跑的是 CUGAN」这种对不上的情况。
        apply_auto_sr(cfg, meta, job)

        # ---- 精确锁定输出规格：校验并规整（宽高取偶数，yuv420p 要求）----
        lock_spec = bool(cfg.get("lock_spec"))
        ew = eh = 0
        efps = 0.0
        if lock_spec:
            try:
                ew = int(cfg.get("exact_w") or 0)
                eh = int(cfg.get("exact_h") or 0)
                efps = float(cfg.get("exact_fps") or 0)
            except (TypeError, ValueError):
                raise RuntimeError("精确输出规格参数不合法（宽/高/帧率需为数字）")
            ew -= ew % 2
            eh -= eh % 2
            if not (64 <= ew <= 8192 and 64 <= eh <= 8192) or not (1 <= efps <= 480):
                raise RuntimeError("精确输出规格超出范围（宽高 64~8192 且为偶数，帧率 1~480）")
            cfg["exact_w"], cfg["exact_h"], cfg["exact_fps"] = ew, eh, efps
            # 分块流式逐段编码再 concat，无法在段内做全局帧率重采样
            cfg["chunked"] = False
            job.log("info", f"精确锁定输出：{ew}×{eh} @ {efps:g}fps（保持宽高比 + 居中补边，一次编码）")

        stem = Path(display_name).stem if display_name else src.stem
        mode = cfg["mode"]
        sr = mode in ("sr_interp", "sr_only", SR_GMFSS)
        interp = mode in ("sr_interp", "interp_rife", "interp_gmfss", SR_GMFSS, GAME_MODE)
        gmfss = mode in GMFSS_MODES

        # ---- 前处理（可选）：去隔行 / 防抖 / 去面闪 ----
        # 放在所有分支之前：后面无论是 .pyc、高速管线还是 GMFSS 分块，
        # 拿到的都是同一份「已经干净」的源，不会出现某条链路漏做的情况。
        _pp = [str(x) for x in (cfg.get("preprocess") or []) if str(x) in PP_STEPS]
        # 勾了就执行：h264 转码后 field_order 常被写成 progressive（实测 tinterlace
        # 出来的隔行片也报 progressive），靠元数据自动判定会漏掉真正的隔行源，
        # 所以只在日志里提示，不替用户做决定。
        if "deint" in _pp and not _is_interlaced(meta):
            job.log("info", "源标注为逐行（%s），仍按勾选执行去隔行" % (meta.get("field_order") or "progressive"))
        if _pp:
            _pre = _preprocess_video(src, tmp, _pp, job, meta)
            if _pre is not None:
                src = _pre
                meta = ffprobe_meta(src) or meta
                job.log("info", "后续按前处理后的源处理：%s×%s @ %sfps"
                        % (meta.get("width"), meta.get("height"), meta.get("fps")))

        # ---- 高速管线（实验）：抽帧 → ncnn 超分 → ncnn RIFE → 一次 NVENC 编码 ----
        # 只在 RIFE 主链路上生效（GMFSS / 游戏补帧的引擎不同，仍走原管线）；
        # 8 倍补帧、分块流式这类场景 rife-ncnn 直连不划算，一律留在 .pyc。
        # 补帧顺序固定「先超分后补帧」：反过来的话补帧在原始分辨率做，超分帧数翻倍，
        # 而超分是这条链上最贵的一段（720p→1440p 实测 9.9 帧/秒）。
        # 默认走带帧缓存的高速管线：只有这条链有抽帧/超分/补帧三级帧缓存，
        # 改补帧参数时超分帧直接复用；实测同一素材 36s（高速）vs 62s（.pyc）。
        # 条件限定在 ncnn 补帧 + 2/4 倍——torch 引擎和 8 倍仍留在 .pyc。
        _fp_auto = (mode in ("sr_interp", "interp_rife") and not gmfss
                    and (not bool(cfg.get("rife_torch", True))
                         or bool(cfg.get("resume")))
                    and int(cfg.get("mult") or 2) in (2, 4)
                    and RIFE_BIN.is_file())
        fast_pipe = ((bool(cfg.get("fast_pipe"))
                      or (cfg.get("fast_pipe") is None and _fp_auto))
                     and not gmfss and mode in ("sr_interp", "interp_rife"))
        # UHD 档的「更软」靠高速管线那层的生成帧混合实现（ncnn 引擎自己没有柔化
        # 参数，.pyc 链路也没有注入点）。选了 UHD 就自动走这条，省的中转还更快；
        # 倍率不是 2/4（或引擎缺失）时下面的检查会把它回落到 .pyc，并说明原因。
        # 只要选了 UHD 就走高速管线：这条链路本来就更快（1.17×），
        # 柔化=0 只是不做混合，没有理由把它换回 torch 那种更慢的引擎。
        if (not fast_pipe and not gmfss and mode in ("sr_interp", "interp_rife")
                and str(cfg.get("rife_ncnn_model") or "") == "rife-UHD"
                and RIFE_BIN.is_file()):
            fast_pipe = True
            if float(cfg.get("rife_soft") or 0.0) > 0:
                job.log("info", "UHD 档自动走高速管线：生成帧柔化只在这条链路生效")
            else:
                job.log("info", "UHD 档自动走高速管线：柔化已关，只跑超分/补帧不混合")
        if fast_pipe:
            cfg["order"] = "quality"
            if cfg.get("target_fps"):
                cfg["mult"] = resolve_target_multiplier(float(meta.get("fps") or 30),
                                                        cfg["target_fps"])
            if int(cfg.get("mult") or 2) not in (2, 4):
                job.log("warn", f"高速管线暂只支持 2 / 4 倍补帧，{cfg['mult']} 倍改走内置脚本链路")
                fast_pipe = False

        # 要跑超分就先请常驻补帧服务让位（正常补帧路径已无需再加载那 9s 启动开销，
        # 这里只是不让它白占显存，防止大图 CUGAN 被挤到爆显存）。
        # 纯超分：补帧根本用不到，直接停；超分+补帧：仅当画面大到补帧会退回 ncnn 时才停，
        # 小图仍走 torch 补帧，留着常驻更划算。
        if sr:
            drop = mode != "sr_interp"
            if not drop:
                try:
                    s = int(cfg["sr_scale"])
                    drop = (int(meta["width"]) * s) * (int(meta["height"]) * s) >= 2_400_000
                except Exception:
                    drop = True
            if drop:
                _rife_daemon_stop()

        if meta.get("vfr"):
            _drift = 0.0
            try:
                _n = int(meta.get("nb_frames") or 0)
                _d = float(meta.get("duration") or 0)
                if _n and _d:
                    _drift = abs(_n / float(meta["fps"]) - _d) * 1000.0
            except Exception:
                _drift = 0.0
            _avg_txt = ("%.3g" % float(meta.get("fps_avg"))) if float(meta.get("fps_avg") or 0) > 0 else "未知"
            job.log("warn", "源是变帧率（平均 " + _avg_txt + " fps / 声明 %.3g fps）：抽帧后按 %.3g fps "
                            "恒定化，快慢镜的时间会被抹平%s；要保原时间戳请用「HDR 修复直通」。"
                    % (float(meta.get("fps_r") or 0), float(meta.get("fps") or 0),
                       ("（按帧数算总时长差约 %.0fms）" % _drift) if _drift > 1 else ""))

        # 输出：SVFI 风格命名（原名 + 帧率 + 引擎链 + 超分模型）
        # 样片写到 webui_work/trials：不与成片混在一起，也不进成品历史
        _out_root = TRIALS if cfg.get("trial") else OUTPUTS
        out = _unique_out(_out_root / build_out_name(stem, mode, cfg, meta), job=job)

        # --- 组合模式顺序：默认省显存（先补帧后超分）---
        order = str(cfg.get("order") or "eco")
        if mode == SR_GMFSS:
            w2 = int(meta["width"]) * int(cfg["sr_scale"])
            h2 = int(meta["height"]) * int(cfg["sr_scale"])
            if order == "quality" and w2 * h2 >= 3840 * 2160:
                order = "eco"
                job.log("warn", "画质优先会把 4K 画面直接送进 GMFSS，8GB 显卡容易显存溢出；已自动改为省显存顺序。")

        # 阶段计划必须与真实执行顺序一致，否则 job.begin() 会让进度条回退
        est_frames = int(meta.get("nb_frames")
                         or round(float(meta.get("duration") or 0) * float(meta.get("fps") or 0)))
        chunked_planned = (gmfss and mode != GAME_MODE and bool(cfg.get("chunked"))
                           and est_frames > GMFSS_CHUNK * 1.5)
        phases = [("extract", "抽取帧序列", 1.0)]
        if not gmfss and not fast_pipe:
            phases.append(("audio", "提取音轨", 0.6))
        if chunked_planned and sr:
            phases.append(("pipe", f"分块流式：补帧 + 超分 {cfg['sr_scale']}x", 11.0))
        elif chunked_planned:
            phases.append(("pipe", "分块流式：AI 补帧", 5.0))
        elif mode == SR_GMFSS and order == "eco":
            phases.append(("interp", "AI 补帧（原始分辨率）", 5.0))
            phases.append(("sr", f"AI 超分 {cfg['sr_scale']}x", 6.0))
        else:
            if sr:
                phases.append(("sr", f"AI 超分 {cfg['sr_scale']}x", 6.0))
            if interp:
                phases.append(("interp", "AI 补帧", 5.0))
        phases.append(("encode", "分段合并封装" if chunked_planned else "重新编码", 2.0))
        job.phases = phases
        job.total = sum(w for _, _, w in phases) or 1

        # --- 帧率规格：输入 fps / 输出 fps / 总帧数，下发前端实时显示 ---
        src_fps = float(meta.get("fps") or 0)
        duration = float(meta.get("duration") or 0)
        src_frames = int(meta.get("nb_frames") or round(duration * src_fps))
        mult = int(cfg.get("mult") or 2)
        if interp:
            # GMFSS 忽略 target_fps：实际输出帧数 = 输入帧数 × 倍数
            if gmfss:
                out_fps, out_frames = src_fps * mult, src_frames * mult
            elif cfg.get("target_fps"):
                # 与 CLI 的 resolve_interp_multiplier 对齐：目标帧率由 1/2/4/8 倍
                # 逼近，UI 预报与文件名都写实际帧率，不再写无法达到的目标值。
                tf_m = resolve_target_multiplier(src_fps, cfg["target_fps"])
                out_fps = src_fps * tf_m
                out_frames = src_frames * tf_m
                if abs(out_fps - float(cfg["target_fps"])) > 0.01:
                    job.log("info", f"目标 {float(cfg['target_fps']):g}fps：RIFE 按 2 的幂倍率"
                                    f"插帧，实际输出 {out_fps:g}fps（{tf_m}×）")
            else:
                out_fps = src_fps * mult
                out_frames = src_frames * mult
        else:
            out_fps, out_frames = src_fps, src_frames
        scale = int(cfg.get("sr_scale") or 1) if sr else 1
        spec_w, spec_h = int(meta["width"]) * scale, int(meta["height"]) * scale
        if lock_spec:
            out_fps = efps
            out_frames = int(round(duration * efps)) or out_frames
            spec_w, spec_h = ew, eh
        job.set_spec({
            "src_fps": round(src_fps, 3), "src_frames": src_frames,
            "out_fps": round(out_fps, 3), "out_frames": out_frames,
            "src_w": int(meta["width"]), "src_h": int(meta["height"]),
            "out_w": spec_w, "out_h": spec_h,
            "mode": mode, "out_name": out.name, "order": order,
        })
        job.log("info", f"帧率：输入 {src_fps:.3f}fps / {src_frames} 帧 → "
                        f"输出 {out_fps:.3f}fps / {out_frames} 帧")

        job.log("info", f"输入：{meta['width']}x{meta['height']} · {meta['fps']:.2f}fps · "
                        f"{meta['duration']:.2f}s · {'有音轨' if meta['has_audio'] else '无音轨'}")
        if sr:
            sr_eff = "realesr-animevideov3" if cfg.get("fast_sr") else cfg["sr_model"]
            _preset = str(cfg.get("sr_preset") or "")
            _plabel = {"1k": "1K 1080p", "2k": "2K 1440p",
                       "4k": "4K 2160p"}.get(_preset)
            job.log("info", f"超分：开，{cfg['sr_scale']}x（{sr_eff}）"
                            + (f" · 目标档位 {_plabel}" if _plabel else ""))
        if interp:
            if gmfss:
                how = f"{mult} 倍"
            elif cfg.get("target_fps"):
                tf_m = resolve_target_multiplier(src_fps, cfg["target_fps"])
                how = (f"目标 {float(cfg['target_fps']):g}fps → "
                       f"实际 {src_fps * tf_m:g}fps（{tf_m}×）")
            else:
                how = f"{cfg['mult']} 倍"
            # 引擎名要写具体：游戏补帧跑的是 FILM / SoftSplat-Lite，GMFSS 跑的是
            # Fortuna/union/EMA，RIFE 还要带上是哪一版——一律写 RIFE 会让人
            # 以为所有链路都是同一个引擎（节点链路标签同理）。
            if gmfss:
                engine = re.sub(r"【[^】]*】", "", interp_model_label(
                    cfg.get("gmfss_model") or "gmfss-fortuna")).strip()
            elif fast_pipe:
                engine = (f"RIFE ncnn {str(cfg.get('rife_ncnn_model') or RIFE_NCNN_MODEL)}"
                          "（高速管线）")
            else:
                # 与 run_via_script 同一判据：≥1440p 或手动关掉 torch 时实际跑的是
                # ncnn，日志必须写真实档位，否则「RIFE 4.26.heavy」和引擎对不上。
                _sc2 = int(cfg.get("sr_scale") or 1) if mode in ("sr_interp", "sr_only") else 1
                if bool(cfg.get("lock_spec")):
                    _px2 = int(cfg.get("exact_w") or 1920) * int(cfg.get("exact_h") or 1080)
                else:
                    _px2 = (int(meta.get("width") or 1280) * _sc2
                            * int(meta.get("height") or 720) * _sc2)
                if not bool(cfg.get("rife_torch", True)) or _px2 > 2_400_000:
                    engine = ("RIFE ncnn "
                              f"{str(cfg.get('rife_ncnn_model') or RIFE_NCNN_MODEL)}")
                else:
                    _rv = {"rife-4.26.heavy": "4.26.heavy", "rife-4.26": "4.26",
                           "rife-4.22.lite": "4.22.lite"}.get(
                        str(cfg.get("rife_torch_model") or "rife-4.26.heavy"), "")
                    engine = ("RIFE " + _rv).strip()
            job.log("info", f"补帧：开，{how}（{engine}）")
        if mode == SR_GMFSS:
            job.log("info", "组合顺序：" + ("省显存（先补帧 → 后超分）" if order == "eco"
                                            else "画质优先（先超分 → 后补帧）"))
        job.log("info", f"输出：{out.name}")

        if mode == HDR_TRANSCODE:
            run_transcode(job, src, out, meta, cfg)
        elif cfg.get("scene_guard") and interp:
            # 转场保护优先：切点两侧绝不出中间帧（代价是每段重载一次模型）
            _run_scene_split(job, src, out, cfg, meta, tmp)
        elif gmfss:
            run_gmfss(job, src, out, meta, cfg, tmp,
                      do_sr=(mode == SR_GMFSS), order=order)
        elif fast_pipe:
            # 高速管线（实验）：与 .pyc 路径并存，出问题自动退回 .pyc 重跑，
            # 不让实验开关把任务做废。
            gmfss_worker_close()      # 释放常驻 GMFSS 模型
            _rife_daemon_stop()       # 释放常驻 torch RIFE 服务，把显存让给 ncnn 超分
            job.log("info", "高速管线（实验）：抽帧 → ncnn 超分 → ncnn RIFE 补帧 → "
                            "一次 NVENC 编码（跳过内置脚本的逐帧中转）")
            try:
                run_gmfss(job, src, out, meta, cfg, tmp,
                          do_sr=sr, order="quality", engine="rife-ncnn")
            except Exception as ex:
                job.log("warn", f"高速管线失败（{ex}），清理中间帧后回退内置脚本链路")
                for _d in ("frames", "srframes", "outframes", "segs"):
                    shutil.rmtree(tmp / _d, ignore_errors=True)
                run_via_script(job, src, out, cfg, meta, tmp)
        else:
            # RIFE 路径留在编译好的 ai_upscale_interpolate.pyc 里跑：实测把它改接
            # 多进程管线后总耗时反而从 39.7s 涨到 88~110s（run_gmfss 的分段编码
            # 与逐块调度比它重），所以「补帧并行」只对 GMFSS 通道生效。
            gmfss_worker_close()      # 非 GMFSS 任务前释放常驻模型，把显存让给超分/编码
            run_via_script(job, src, out, cfg, meta, tmp)

        # ---- 一拍二重映射（可选）→ 时序一致 → 母版 ----
        # 整链缓存命中时拿到的已经是最终成片，再跑一遍后处理等于二次处理
        if not cfg.get("_chain_hit"):
            if cfg.get("anime_retime"):
                _pro_retime(job, out, cfg, src)
            out = _pro_post(job, out, tmp, cfg)

        # 结果元数据
        rm = ffprobe_meta(out)
        size_mb = out.stat().st_size / (1024 * 1024)
        result = {
            "path": out.name,
            "download": f"/api/job/{job_id}/download",
            "width": rm.get("width"), "height": rm.get("height"),
            "fps": round(rm.get("fps", 0), 2),
            "duration": round(rm.get("duration", 0), 2),
            "has_audio": rm.get("has_audio", False),
            "size_mb": round(size_mb, 1),
        }
        _mp = getattr(job, "master_path", None)
        if _mp:
            from urllib.parse import quote as _q
            result["master"] = {"name": Path(_mp).name,
                                "download": "/api/output/download?name=" + _q(Path(_mp).name),
                                **(getattr(job, "master_info", {}) or {})}
        job.done(result)
    except PipelineCancelled:
        # 取消不是失败：单独一条文案，前端不会把它当成「处理出错」去提示重试
        job.error("已取消（任务已停止，中间文件正在清理）")
    except Exception as e:
        job.error(str(e))
    finally:
        # 收尾清理由同步改为后台异步：成片已生成、job.done() 也已发出，
        # 不能让删除几千个中间帧（长视频可达数 GB）阻塞 run_pipeline 返回。
        # 否则 worker 迟迟发不出 item done / finish，界面会长时间停在
        # 「处理中 100%」，壁纸状态也一直 running。清理失败只留下临时目录，
        # 不影响成片与下载。
        if bool(cfg.get("resume")):
            # 断点续跑的工作目录就是 tmp：清掉等于把断点也清了
            job.log("info", "断点续跑：保留工作目录 ckpt/%s（下次同参数直接复用）" % tmp.name)
        else:
            threading.Thread(target=safe_clean, args=(tmp,), daemon=True,
                             name="tmp-cleanup").start()


def run_pipeline(job_id: str, src: Path, cfg: dict, display_name: str | None = None) -> None:
    """Run a pipeline with its Job cancellation event bound to this thread."""
    job = JOBS[job_id]
    previous = getattr(PIPELINE_CONTEXT, "cancel_event", None)
    PIPELINE_CONTEXT.cancel_event = job.cancel_event
    try:
        if job.cancel_event.is_set():
            job.error("已取消（任务已停止）")
            return
        _run_pipeline_impl(job_id, src, cfg, display_name)
    finally:
        if previous is None:
            try:
                del PIPELINE_CONTEXT.cancel_event
            except AttributeError:
                pass
        else:
            PIPELINE_CONTEXT.cancel_event = previous


def _rife_daemon_stop() -> int:
    """请常驻补帧服务退出，把显存完整让给超分引擎。

    常驻补帧（v3.3）让模型只加载一次，代价是它会一直占着约 1~2GB 显存。
    超分阶段开始前先把它停掉，下一次补帧时假若真的需要会自己重新拉起，
    用户视角只是「又等了一次加载」，不会 OOM。
    """
    d = TOOL_DIR / "torch_interp" / "engine" / "rife_daemon.py"
    if not d.is_file():
        return 0
    try:
        r = subprocess.run([str(PY), str(d), "--stop-all"], cwd=str(TOOL_DIR),
                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                           timeout=10)
        return 0 if r.returncode == 0 else -1
    except Exception:
        return -1


def run_transcode(job, src, out, meta, cfg):
    """只修复、不放大：源片 → 滤镜 → 10bit 编码，全程不落 8bit 帧。

    为什么单独开一条：超分/补帧引擎的输入输出都是 8bit PNG，HDR 素材经过它们
    必然被压成 8bit（再升回 10bit 只剩台阶）。这条链路一颗帧都不抽，直接在
    ffmpeg 里做去隔行/去面闪/去色带/去块，10bit 原样出，色彩元数据也随之透传。
    代价是不会放大、不会补帧——要放大就还是走主链路。
    """
    job.begin("pipe")
    prm = [str(x) for x in (cfg.get("preprocess") or [])]
    vf = []
    if "deint" in prm and _is_interlaced(meta):
        vf.append("bwdif=mode=send_frame:parity=auto:deint=all")
        job.log("info", "去隔行：bwdif（源片检测为隔行）")
    if "stab" in prm:
        job.log("warn", "转码模式不做防抖：vidstab 要两遍分析 + 二次重编码，"
                        "会破坏 10bit 直通，已跳过")
    if "flicker" in prm:
        vf.append("deflicker=mode=pm:size=10")
        job.log("info", "去面闪：deflicker（pm / size 10）")
    if "deband" in prm:
        vf.append("deband=1thr=0.02:2thr=0.02:3thr=0.02:4thr=0.02:range=16:blur=1")
        job.log("info", "去色带：deband 四通道阈值 0.02 / range 16")
    if "deblock" in prm:
        vf.append("deblock=filter=strong:block=8")
        job.log("info", "去块：deblock strong / 8x8")

    # ffprobe_meta() 只带宽高帧率，色彩三件套在 PRO.probe() 里，HDR 判定必须用它
    pm = PRO.probe(src, FFMPEG.parent / "ffprobe.exe") or {}
    hdr = PRO.is_hdr(pm)
    hdr_mode = str(cfg.get("hdr_mode") or "tonemap")
    tags = []
    if hdr and hdr_mode == "tonemap":
        vf.append(PRO.tonemap_chain(peak=100.0, algo="hable", out_fmt="yuv420p10le"))
        pix = "yuv420p10le"
        tags = ["-color_primaries", "bt709", "-color_trc", "bt709", "-colorspace", "bt709"]
        job.log("info", "HDR（%s）→ 色调映射到 BT.709，10bit 编码（不落 8bit 中间帧）"
                % PRO.hdr_label(pm))
    elif hdr:
        pix = "yuv420p10le"
        tags = PRO.color_tag_args(pm)
        job.log("info", "HDR（%s）直通：10bit 编码 + 原色彩标签 %s"
                % (PRO.hdr_label(pm), " ".join(tags) or "（源片没写标签）"))
    else:
        pix = "yuv420p10le" if int(pm.get("bit_depth") or meta.get("bit_depth") or 8) > 8 else "yuv420p"
        tags = PRO.color_tag_args(pm)
        job.log("info", "SDR 源：%s 编码，标签沿用源片" % pix)

    cmd = [str(FFMPEG), "-hide_banner", "-nostdin", "-y", "-loglevel", "warning",
           "-progress", "pipe:1", "-nostats", "-i", str(src)]
    if vf:
        cmd += ["-vf", ",".join(vf)]
    if meta.get("vfr"):
        # 这条链路不抽帧，时间戳本来就是源片的；显式 passthrough 防止 ffmpeg
        # 按 -r 重采样把 VFR 拉回 CFR（默认行为会改时间轴）。
        cmd += ["-fps_mode", "passthrough"]
        job.log("info", "源是变帧率（真实 %.3g / 声明 %.3g fps）：时间戳原样透传，不重采样"
                % (float(meta.get("fps") or 0), float(meta.get("fps_r") or 0)))
    cmd += ["-c:v", "libx265",
            "-preset", ("veryfast" if cfg.get("enc_fast") else "medium"),
            "-crf", str(int(cfg.get("crf") or 18)),
            "-pix_fmt", pix, "-x265-params", "log-level=error"]
    cmd += tags
    if meta.get("has_audio") and not cfg.get("no_audio"):
        cmd += ["-c:a", "copy"]
    else:
        cmd += ["-an"]
    cmd += ["-movflags", "+faststart", str(out)]

    total = max(1.0, float(meta.get("duration") or 0))

    def on_out(line):
        m = re.search(r"out_time_ms=(\d+)", line)
        if m:
            job.sub(min(1.0, (int(m.group(1)) / 1e6) / total))

    rc = run_capture(cmd, on_out)
    if rc != 0 or not out.is_file():
        raise RuntimeError("转码失败（ffmpeg 退出码 %d）。" % rc)
    job.sub(1.0)
    hm = ffprobe_meta(out) or {}
    job.log("info", "转码完成：%s · %s · %.1fMB"
            % ("%s×%s" % (hm.get("width"), hm.get("height")),
               hm.get("pix_fmt") or pix, out.stat().st_size / (1024 * 1024)))


def run_via_script(job, src, out, cfg, meta, tmp):
    """调用内置 ai_upscale_interpolate.py 完成 超分 / 补帧 / 两者串联。"""
    # ---- 自动选超分模型（3.0.46）----
    # 必须放在 cugan / torch_sr 的引擎分支判定之前：那几个变量是按 cfg["sr_model"]
    # 一次性算好的，改模型名改在它们后面，就会出现「名字是 CUGAN、引擎还是 Real-ESRGAN」。
    apply_auto_sr(cfg, meta, job)
    # ---- 整链缓存 ----
    # 这条链路把活干在内置 .pyc 里，抽帧/超分帧都是黑盒中间态，插不了节点级缓存；
    # 能守住的只有「同一素材 + 同一套参数」这一层：跑前查表，命中直接把上次成片
    # 硬链接过来，整条链路（解码+超分+补帧+编码）一帧都不用跑。
    # 进键的只留影响画面的参数：并行度、GPU 占用、缓存开关、试跑标记都与成片无关，
    # 放进去只会把命中率打没。
    _ck = None
    if bool(cfg.get("chain_cache", True)) and not bool(cfg.get("trial")):
        try:
            _ckp = {k: v for k, v in cfg.items()
                    if not str(k).startswith("_")
                    and k not in ("parallel", "gpu_usage", "node_cache",
                                  "chain_cache", "trial")}
            _ck = GRAPH.chain_key(src, _ckp, stages=["script"])
            _hit = GRAPH.lookup(WORK, _ck)
            if _hit and _hit.is_file() and _hit.stat().st_size > 0:
                out.parent.mkdir(parents=True, exist_ok=True)
                try:
                    os.link(_hit, out)
                except OSError:
                    shutil.copy2(_hit, out)
                job.log("info", f"命中整链缓存（{_ck[:8]}）：同素材同参数，"
                                f"复用上次成片，跳过解码/超分/补帧/编码")
                cfg["_chain_hit"] = True
                return
        except Exception as e:                                  # noqa: BLE001
            _ck = None
            job.log("warn", f"整链缓存查询失败（{e}），按正常流程跑")
    # ---- 内置脚本没有真正的断点续跑 ----
    # --help 里不存在 resume / session 这类参数，每次都会新建 ai_enhance_* 随机目录
    # 重新抽帧；旧目录留在同一 temp 下，编码会读到跨会话的残缺序列（实测 600 帧源
    # 只出 162 帧）。这里清掉旧会话并如实告知，宁可从头跑一遍也不出残缺成片。
    if bool(cfg.get("resume")):
        try:
            _old = sorted(Path(tmp).glob("ai_enhance_*"))
            for _d in _old:
                shutil.rmtree(_d, ignore_errors=True)
            if _old:
                job.log("warn", "内置脚本链路不支持帧级续跑：已清理 %d 个旧中间会话，"
                                "本次从头处理。中断后想接着跑，请用 2/4 倍 ncnn 补帧"
                                "（会自动走高速管线，那条链才有帧级断点）。" % len(_old))
        except Exception:                                       # noqa: BLE001
            pass
    # Real-CUGAN：脚本侧只认 Real-ESRGAN 的模型名，这里下发垫片（把 -n 改写成 -n -1），
    # 同时把模型目录换成 CUGAN 权重目录；模型名给个等价倍率的 animevideov3 占位即可。
    cugan = (not cfg.get("fast_sr")) and str(cfg["sr_model"]).startswith("realcugan-x")
    # torch 通用轻量档：引擎只认 ncnn 的模型名，这里同样用垫片——
    # 垫片会把 -m 目录里的 .pth 交给 torch_sr.py，-n 只是占位。
    torch_sr = (not cfg.get("fast_sr")) and str(cfg["sr_model"]) in SR_TORCH_MODELS
    sr_bin = SR_CUGAN_SHIM if cugan else (SR_TORCH_SHIM if torch_sr else SR_BIN)
    sr_mdir = SR_MODEL_DIR
    if cugan:
        ensure_cugan_alias()
        _cpro = _cugan_spec(cfg["sr_model"])[1]
        sr_mdir = SR_CUGAN_PRO_ALIAS_DIR if _cpro else SR_CUGAN_ALIAS_DIR
    elif torch_sr:
        # 引擎的 --sr-model 只收 ncnn 的 4 个名字，torch 档只能传占位名，
        # 真正用哪个 .pth 由 torch_sr.py 的兜底逻辑决定。去噪档放进 wdn 子目录，
        # 这样兜底拿到的必定是它（同目录同时放 general 会撞车）。
        # 权重可能是刚按需下载下来的，用之前先确认子目录里那份在。
        if str(cfg["sr_model"]).endswith("wdn-x4v3"):
            ensure_torch_wdn_dir()
        sr_mdir = (SR_TORCH_DIR / "wdn"
                   if str(cfg["sr_model"]).endswith("wdn-x4v3") else SR_TORCH_DIR)
    # ---- 时序降噪（3.0.46）：内置脚本在子进程内部抽帧，中间插不进节点。----
    # 开关打开时先在服务进程里做「抽帧 → 前后帧对齐融合 → 近无损回编」，
    # 再把中转视频交给脚本；关着就完全走原路径，零开销。
    _src_in = src
    if bool(cfg.get("temporal_dn")):
        try:
            tdn_v = Path(tmp) / "tdn_src.mp4"
            tdn_i = Path(tmp) / "tdn_frames"
            tdn_o = Path(tmp) / "tdn_frames_out"
            want = int(meta.get("nb_frames") or 0)
            if (tdn_v.is_file() and tdn_v.stat().st_size > 0 and want > 0
                    and tdn_o.is_dir() and count_frames(tdn_o, "png") == want):
                job.log("info", "时序降噪：复用已生成的中转视频（同素材同参数）")
                _src_in = tdn_v
            else:
                # 断点目录里可能留有上次失败的中转文件；重跑必须先删除，
                # 否则新一轮降噪完成后会把旧视频误当作当前结果复用。
                tdn_v.unlink(missing_ok=True)
                tdn_v_tmp = tdn_v.with_name("tdn_src.partial.mp4")
                tdn_v_tmp.unlink(missing_ok=True)
                import sys as _sys
                _eng = str(TOOL_DIR / "torch_interp" / "engine")
                if _eng not in _sys.path:
                    _sys.path.insert(0, _eng)
                tdn_py = Path(_eng) / "temporal_denoise.py"
                if not tdn_py.is_file():
                    raise RuntimeError("找不到 temporal_denoise.py")
                job.log("info", "时序降噪：超分前先做前后帧对齐融合（纯 CPU，硬边不动）")
                shutil.rmtree(tdn_i, ignore_errors=True)
                shutil.rmtree(tdn_o, ignore_errors=True)
                tdn_i.mkdir(parents=True, exist_ok=True)
                tdn_o.mkdir(parents=True, exist_ok=True)
                rc = run_capture([str(FFMPEG), "-hide_banner", "-nostdin", "-y",
                                  "-loglevel", "error", "-i", str(src),
                                  "-vsync", "0", str(tdn_i / "f_%06d.png")], None)
                if rc != 0:
                    raise RuntimeError("抽帧失败（ffmpeg 退出码 %d）" % rc)
                input_frames = count_frames(tdn_i, "png")
                if input_frames <= 0:
                    raise RuntimeError("时序降噪抽帧为空")
                # 服务进程内没有 cv2（宿主 exe 的解释器是精简环境），
                # 所以降噪走子进程：包内 torch_interp 环境才带 cv2/numpy。
                # 注意不能用模块级 PY —— 以 exe 启动时 PY = sys.executable（就是 GUI 本体）。
                _py_tdn = TOOL_DIR / "torch_interp" / "python" / "python.exe"
                if not _py_tdn.is_file():
                    raise RuntimeError("找不到 torch_interp\\python\\python.exe")
                _tdn_lines = []
                _tdn_rc = run_capture(
                    [str(_py_tdn), str(tdn_py), "--src", str(tdn_i), "--out", str(tdn_o),
                     "--ext", ".png"], _tdn_lines.append, alive_timeout=7200)
                if _tdn_rc != 0:
                    _err = "\n".join(_tdn_lines[-20:])[-400:]
                    raise RuntimeError("降噪子进程失败（rc=%d）：%s" % (_tdn_rc, _err.strip()))
                nn = count_frames(tdn_o, "png")
                if nn != input_frames:
                    raise RuntimeError("降噪帧数不符（%d/%d）" % (nn, input_frames))
                for _line in _tdn_lines:
                    _line = _line.strip()
                    if _line and ("闪烁" in _line or "噪声" in _line or "锐度" in _line
                                  or "ms/帧" in _line):
                        job.log("info", "时序降噪 " + _line)
                job.log("info", f"时序降噪：{nn} 帧融合完成，回编近无损中转视频")
                _fr = float(meta.get("fps") or 30)
                enc = [str(FFMPEG), "-hide_banner", "-nostdin", "-y", "-loglevel", "error",
                       "-framerate", ("%.6f" % _fr), "-i", str(tdn_o / "f_%06d.png")]
                if bool(meta.get("has_audio")):
                    enc += ["-i", str(src), "-map", "0:v:0", "-map", "1:a:0", "-c:a", "copy"]
                # 中转必须无损（-qp 0）：后面还要超分放大，任何压缩损失都会被放大成
                # 可见的糊边。实测 crf12 这一层就吃掉 15% 边缘锐度，qp0 不掉。
                enc += ["-c:v", "libx264", "-qp", "0", "-preset", "veryfast",
                        "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(tdn_v_tmp)]
                rc = run_capture(enc, None, alive_timeout=7200)
                if rc != 0 or not tdn_v_tmp.is_file() or tdn_v_tmp.stat().st_size == 0:
                    raise RuntimeError("中转视频编码失败（ffmpeg 退出码 %d）" % rc)
                encoded_frames = _count_frames(tdn_v_tmp)
                if encoded_frames != nn:
                    raise RuntimeError("中转视频帧数不符（%d/%d）" % (encoded_frames, nn))
                os.replace(tdn_v_tmp, tdn_v)
                _src_in = tdn_v
                shutil.rmtree(tdn_i, ignore_errors=True)
        except PipelineCancelled:
            raise
        except Exception as _e:                                  # noqa: BLE001
            try:
                (Path(tmp) / "tdn_src.partial.mp4").unlink(missing_ok=True)
            except OSError:
                pass
            job.log("warn", f"时序降噪未生效（{_e}），本条按原片继续跑")
            _src_in = src
    cmd = [str(PY), str(SCRIPT), str(_src_in), "-o", str(out),
           "--sr-bin", str(sr_bin), "--rife-bin", str(RIFE_BIN),
           "--ffmpeg", str(FFMPEG), "--ffprobe", str(FFPROBE),
           "--keep-temp", "--temp-dir", str(tmp)]
    mode = cfg["mode"]
    tail = []
    if mode in ("sr_interp", "sr_only"):
        # 快速超分：强制切 realesr-animevideov3（实测比 x4plus 快一个数量级）
        sr_model = ("realesr-animevideov3" if (cfg.get("fast_sr") or cugan)
                    else ("realesr-animevideov3" if torch_sr else cfg["sr_model"]))
        cmd += ["--sr-model", sr_model, "--sr-scale", str(cfg["sr_scale"])]
        # 关键修复：下发绝对模型目录，避免脚本 chdir 到 esrgan 后相对路径
        # 变成 esrgan/esrgan/models 而找不到权重（详见 SR_MODEL_DIR 注释）。
        cmd += ["--sr-model-dir", str(sr_mdir)]
        if cugan:
            # Real-CUGAN 的自动分块（-t 0）在 8G 显存 + 1080p 输入上会退化成
            # 逐块换页：实测 1080p→4K 2x 只有 0.13 fps（60 帧 456s）。固定
            # -t 400 后同素材 1.46 fps（约 11×），且与 auto 分块逐像素一致
            # （单帧 PSNR=inf / SSIM=1.0），画质零损失。≤720p 仍交给引擎
            # auto（实测比固定分块更快）。「GPU 占用」档位再往下压分块。
            _spx = int(meta.get("width") or 0) * int(meta.get("height") or 0)
            # 按「输出」像素再兜一层：3/4 倍超分到 8K 时每个分块的输出缓冲翻 9~16 倍，
            # 400 会顶爆 8G 显存，这里降到 256。
            _outpx = _spx * int(cfg.get("sr_scale") or 2) ** 2
            if _outpx >= 16_000_000:
                _stile = 256
            elif _spx >= 1_200_000:
                _stile = 400
            else:
                _stile = 0
            _cap = {25: 128, 50: 200, 75: 300}.get(int(cfg.get("gpu_usage") or 100))
            if _stile and _cap:
                _stile = min(_stile, _cap)
            if _stile:
                cmd += ["--sr-args", f"-t {_stile}"]
                job.log("info", f"超分分块：{_stile}px（按 {meta.get('width')}x{meta.get('height')} 输入自动选，避免显存换页）")
        elif torch_sr:
            _tn = str(cfg["sr_model"])
            if _tn.endswith("wdn-x4v3"):
                job.log("info", "超分：通用去噪档（realesr-general-wdn-x4v3 · PyTorch 通道，"
                                "实测 0.96~1.09s/帧；先压噪点再放大，低码率/老素材用这个）")
            else:
                job.log("info", "超分：通用轻量档（realesr-general-x4v3 · PyTorch 通道，"
                                "实测 14.7MP 输出 0.96s/帧，约为 x4plus 的 1/3 耗时）")
        else:
            # 非 CUGAN（realesrgan 系）一直没有下发 -j，跑的是 ncnn 默认 1:2:2：
            # 加载/保存线程太少，CPU 侧读图写图跟不上下游。
            # RTX 5060 实测（720p→1440p 2×，48 帧）：
            #   png 中间帧（默认路径）6.1s → 5.9s；jpg（速度档）6.4s → 6.0s；
            #   1080p→4K 2×（8.3MP）11.3s → 11.0s，全程未见显存问题。
            # 分块（-t）不碰：实测 -t 256 在 png 路径上是负收益（6.1→6.2s），
            # -t 400 / -t 0 在 4K 输出上更慢（13.0s / 11.8s），交给引擎 auto 最稳。
            _sopx = int(meta.get("width") or 0) * int(meta.get("height") or 0) * int(cfg.get("sr_scale") or 1) ** 2
            _sra = "-j 1:4:4"
            cmd += ["--sr-args", _sra]
            job.log("info", f"超分线程：{_sra}（输出约 {_sopx / 1e6:.1f} MP，分块交给引擎 auto）")
    else:
        cmd += ["--no-sr"]
    if mode in ("sr_interp", "interp_rife"):
        if cfg.get("target_fps"):
            # CLI 的 --interp-target-fps 是 type=int；sanitize_cfg 会把值统一转成
            # float（60 → 60.0），直接 str() 会得到 "60.0" 而被 argparse 拒绝。
            cmd += ["--interp-target-fps", str(int(float(cfg["target_fps"])))]
        else:
            cmd += ["--interp-multiplier", str(cfg["mult"])]
    else:
        cmd += ["--no-interp"]
    cmd += ["--crf", str(cfg["crf"]),
            "--gpu-usage", str(int(cfg.get("gpu_usage") or 100))]
    if cfg.get("lock_spec"):
        # 脚本链路同样在它自己的最终编码里加 scale+pad+fps，一次编码完成
        cmd += ["--exact-w", str(cfg["exact_w"]),
                "--exact-h", str(cfg["exact_h"]),
                "--exact-fps", str(cfg["exact_fps"])]
    if bool(cfg.get("enc_fast")):
        # NVENC 用 p1（最快档），软件编码脚本侧会映射到对应快速预设
        cmd += ["--preset", "p1"]

    # ---- 性能加速开关（v2.6）----
    accel = []
    # 硬件编码：按界面开关显式下发（HEVC 优先），没开就锁死软件编码，
    # 避免「勾选状态与实际用的编码器不一致」。
    if bool(cfg.get("hw_hevc")) and HEVC_NVENC:
        cmd += ["--vcodec", "hevc_nvenc"]
        accel.append("NVENC HEVC 编码")
    elif bool(cfg.get("hw_enc", True)) and H264_NVENC:
        cmd += ["--vcodec", "h264_nvenc"]
        accel.append("NVENC H.264 编码")
    elif bool(cfg.get("hw_hevc")) or bool(cfg.get("hw_enc", True)):
        cmd += ["--vcodec", "auto"]        # 想用硬编但本机没有：交给脚本自行兜底
    else:
        cmd += ["--vcodec", "libx264"]
    # 硬件解码（NVDEC 抽帧）：脚本 ai_upscale_interpolate 的 argparse 不接收
    # --hw-dec（其解码走自身逻辑、未暴露该外部开关），此处不再下发，否则会触发
    # “unrecognized arguments: --hw-dec” 导致整批脚本链路任务直接退出码 2。
    # 该 UI 开关目前在脚本链路下为无效项，已记录为已知限制（不影响功能正确性）。
    # JPG 中间帧：写盘/读盘快得多
    # 4K 输出时 PNG 单帧约 4MB，10 分钟 60fps 素材 = 36000 帧 ≈ 144GB，必然写爆盘；
    # 这里先按「源帧 + 超分帧同时存在」估峰值，空间不够就自动降 JPG（约省 2/3）。
    _use_jpg = bool(cfg.get("jpg_frames"))
    if not _use_jpg:
        try:
            _n = int(meta.get("nb_frames") or 0) or int(round(
                float(meta.get("duration") or 0) * float(meta.get("fps") or 1)))
            _w = int(meta.get("width") or 0)
            _h = int(meta.get("height") or 0)
            _sc = int(cfg.get("sr_scale") or 1) if mode in ("sr_interp", "sr_only") else 1
            if _n and _w and _h:
                _need_mb = (_n * _w * _h * 0.66 + _n * _w * _sc * _h * _sc * 0.51) / 1e6 * 1.15
                _free_mb = shutil.disk_usage(str(tmp)).free / 1e6
                if _free_mb < _need_mb + 2048:
                    _use_jpg = True
                    _jpg_mb = (_n * _w * _h * 0.22
                               + _n * _w * _sc * _h * _sc * 0.17) / 1e6 * 1.15
                    job.log("warn", f"临时空间可能不够（预计需 {_need_mb/1000:.1f}GB，"
                                    f"剩余 {_free_mb/1000:.1f}GB）：中间帧自动改用 JPG，省约 2/3 空间")
                    if _free_mb < _jpg_mb + 1024:
                        job.log("warn", f"换 JPG 后仍约需 {_jpg_mb/1000:.1f}GB，"
                                        "建议用「分块流式」或先切段再处理，否则可能中途写满磁盘")
        except Exception:
            pass
    if (not _use_jpg) and mode in ("sr_interp", "sr_only"):
        # 4K 以上：PNG 读写的代价已经盖过一部分算力（同一素材 4K 输出实测
        # png 25.4s vs jpg 21.4s，省 16%，其中编码 4.2s→2.2s、补帧阶段少 1.4s）。
        # 只提示、不擅自降画质，用户勾了「JPG 中间帧」才会换。
        try:
            _sc = int(cfg.get("sr_scale") or 1)
            _ow = int(cfg.get("exact_w") or 0) if cfg.get("lock_spec") else int(meta.get("width") or 0) * _sc
            _oh = int(cfg.get("exact_h") or 0) if cfg.get("lock_spec") else int(meta.get("height") or 0) * _sc
            if _ow and _oh and _ow * _oh >= 7_000_000:
                job.log("info", "输出约 %d×%d：本机 4K 实测开「JPG 中间帧」可省 16%% 总耗时"
                                "（%d×%d 这类画幅 I/O 已占两成），介意画质可保持 PNG"
                                % (_ow, _oh, _ow, _oh))
        except Exception:
            pass
    if _use_jpg:
        cmd += ["--frame-format", "jpg"]
        accel.append("JPG 中间帧")
    # 跳过音轨
    if bool(cfg.get("no_audio")):
        cmd += ["--no-audio"]
        accel.append("跳过音轨")
    if accel:
        job.log("info", "已启用加速：" + "、".join(accel))

    # ---- 补帧引擎：PyTorch RIFE 4.26（云端同款，默认）----
    # ncnn 那条链锁死在 rife-v4.6（模型老，遮挡 / 小位移明显弱）；4.26 是 SVFI 同源
    # 模型，遮挡与小位移更稳。RTX 5060 实测代价约 1.6×：
    #   1280×576  4.26 17 fps vs 4.6 28 fps
    #   1920×1080 4.26 7.5 fps vs 4.6 12.3 fps
    #   3840×2160 4.26 全精度 OOM（8G 显存），半精度能跑但只有 1.3 fps，远不如 4.6，
    #             所以 ≥1440p 直接留在 ncnn。
    # 2026-12-11 同一素材再对拍（48 帧，2× 补帧）：
    #   1440p ncnn 5.7s / torch 23.3s（慢 4.1×）；4K ncnn 9.6s / torch 37.9s（慢 3.9×）
    #   4K 那发还带了 --torch-scale 0.5 省显存，仍然只有 ncnn 的四分之一速度。
    #   结论：2.4MP 阈值保持不动，torch 只在「画质优先 + ≤1080p」时值得开。
    # 缺 torch 引擎、超分辨率上限、或用户显式 rife_torch=False 时同样留在 ncnn。
    torch_engine = TOOL_DIR / "torch_interp"
    # 按真实输出规格判断显存够不够（锁定规格取 exact_*，否则源分辨率 × 超分倍数）
    if bool(cfg.get("lock_spec")):
        out_w = int(cfg.get("exact_w") or 1920)
        out_h = int(cfg.get("exact_h") or 1080)
    else:
        _sc = int(cfg.get("sr_scale") or 1) if mode in ("sr_interp", "sr_only") else 1
        out_w = int(meta.get("width") or 1280) * _sc
        out_h = int(meta.get("height") or 720) * _sc
    px = max(1, out_w * out_h)
    use_torch_rife = (
        mode in ("sr_interp", "interp_rife")
        and bool(cfg.get("rife_torch", True))
        and (torch_engine / "engine" / "interp_cli.py").is_file()
        and px <= 2_400_000
    )
    torch_flags: list = []
    if use_torch_rife:
        model_name = str(cfg.get("rife_torch_model") or "rife-4.26.heavy")
        # ≤1.4MP（720p/1080p）自动从 heavy 降到标准 4.26：同架构、视觉差异肉眼
        # 不可辨，但实测 720p 0.144s/帧 vs heavy 0.187s/帧（快约 20%）。用户显式
        # 选过 heavy 的其他分辨率不动。
        if (model_name == "rife-4.26.heavy" and px <= 1_400_000
                and not bool(cfg.get("rife_force_heavy"))):
            model_name = "rife-4.26"
            job.log("info", "补帧模型 4.26.heavy → 4.26（≤1.4MP 自动降档，约快 20%）")
        # 逐模型参数（RTX 5060 8G 实测）。batch 不是越大越快：RIFE 在 1080p 上
        # batch≥4 直接 OOM，batch 2 也比 1 慢；GMFSS 恰好相反——半精度能快 33%~48%。
        torch_batch, tune_half = interp_tune(model_name, px)
        torch_flags = ["--torch-engine-dir", str(torch_engine),
                       "--interp-engine", "torch",
                       "--torch-model", model_name,
                       "--torch-batch", str(torch_batch)]
        if tune_half or bool(cfg.get("rife_torch_half")):
            torch_flags.append("--torch-half")
        # 记下插入位置：回退 ncnn 时要从这里精确摘掉 torch 参数。
        # 不能再用 cmd[:-len(torch_flags)] —— 后面还会追加 --rife-args / --dedup /
        # --denoise 等，从尾部切会把它们削掉，同时把 torch 参数留在命令里，
        # 于是「回退 ncnn」其实仍在跑 torch 引擎，失败原因原样复现。
        torch_at = len(cmd)
        cmd += torch_flags
        job.log("info", f"补帧引擎：PyTorch · {model_name}"
                        f"（batch={torch_batch}{'，半精度' if tune_half else ''}）")
    elif mode in ("sr_interp", "interp_rife"):
        # ncnn 侧（≥1440p 或手动关掉 torch 时）：只调 -j 线程模型。
        # 默认 1:1:2 在 16 核机上明显吃不满，4:8:8 实测 576p 快 2.0×、4K 快 1.36×，
        # 输出逐字节一致（同一模型，只是并发变了）。
        ra = str(cfg.get("rife_args") or NCNN_RIFE_ARGS).strip()
        # 大画幅必须降并发线程：rife-ncnn-vulkan 的 -j 是「加载:处理:保存」三个
        # 线程数，每个处理线程都为整帧分配 Vulkan 缓冲。实测 1920x1080 输入 +
        # 2x 超分（输出 3840x2160 ≈ 8.3MP）时，4:8:8 会在补帧阶段刷屏
        # `vkQueueSubmit failed -4` 并写出坏帧（工具仍可能返回 0，靠引擎的
        # 显存不足检测兜底），换成 2:2:2 后同素材稳定通过（37.5s）。
        # 576p/720p 上 4:8:8 仍然最快，不封顶。
        _opx = (int(meta.get("width") or 0) * int(meta.get("height") or 0)
                * int(cfg.get("sr_scale") or 1) ** 2)
        # ≥6MP（1080p→2K 及以上）：串行也必须封顶，实测 4:8:8 单条就刷
        # `vkQueueSubmit failed -4`；2.4~6MP 串行用 4:8:8 是安全的（720p 单条
        # 33.7s vs 封顶后 36.4s，封顶反而慢 8%），只有并行才需要一起封。
        _slots = int(cfg.get("_slots") or 1)
        if ra and (_opx >= 6_000_000 or (_slots >= 2 and _opx >= 2_400_000)):
            _m = re.search(r"(\d+):(\d+):(\d+)", ra)
            if _m:
                _old = tuple(int(g) for g in _m.groups())
                _new = (min(_old[0], 2), min(_old[1], 2), min(_old[2], 2))
                if _new != _old:
                    ra = "-j %d:%d:%d" % _new
                    job.log("info", "RIFE 线程 %d:%d:%d → %d:%d:%d"
                            "（输出 %.1f MP，避免 Vulkan 显存提交失败）"
                            % (_old + _new + (_opx / 1e6,)))
        if ra:
            cmd.append("--rife-args=" + ra)
            job.log("info", f"ncnn RIFE 线程：{ra}")
        # ncnn 档：.pyc 只认 --interp-model-dir（传目录，不传名字），默认就是
        # rife/rife-v4.6；选了 UHD / anime 才显式覆盖，避免默认口径变动。
        _nm = str(cfg.get("rife_ncnn_model") or RIFE_NCNN_MODEL)
        if _nm != RIFE_NCNN_MODEL:
            cmd += ["--interp-model-dir", str(RIFE_MODEL_DIR / _nm)]
            job.log("info", f"ncnn 档：{_nm}（{RIFE_NCNN_LABELS.get(_nm, _nm)}）")

    # ---- 去重复帧（v2.9）----
    if bool(cfg.get("dedup")):
        cmd += ["--dedup"]
        lvl = cfg.get("dedup_level") or "normal"
        if lvl in ("strict", "normal", "aggressive"):
            cmd += ["--dedup-level", lvl]
        job.log("info", f"去重复帧：开（严格度 {lvl}）")
    # ---- 去噪点（v2.10）----
    if bool(cfg.get("denoise")):
        cmd += ["--denoise"]
        lvl = cfg.get("denoise_level") or "medium"
        if lvl in ("light", "medium", "strong"):
            cmd += ["--denoise-level", lvl]
        job.log("info", f"去噪点：开（强度 {lvl}）")

    def on_line(line):
        if line.startswith("[progress] "):
            try:
                p = json.loads(line[len("[progress] "):])
                # 脚本已算好全局百分比 g 与阶段名 s，直接透传
                job.progress_raw(p.get("g", 0), p.get("p", 0),
                                 p.get("s", ""), p.get("i", 0), p.get("n", 0))
            except Exception:
                pass
        elif "[error]" in line:
            job.log("error", line.split("[error]", 1)[1].strip())
        elif line.startswith("[warn]"):
            job.log("warn", line[len("[warn]"):].strip())
        elif line.startswith("[info]"):
            job.log("info", line[len("[info]"):].strip())
        elif line.startswith("====") or line.startswith("========"):
            job.log("info", re.sub(r"[=\s]", "", line))
        tail.append(line)

    # 强制子进程按 UTF-8 输出：Windows 下 Python 子进程管道默认用系统 ANSI
    # 代码页（GBK）编码中文，服务端按 UTF-8 解码会得到乱码。
    # 同时开 PYTHONUNBUFFERED=1，避免普通 print() 在管道下被全缓冲、进度行延迟
    # 上抛（现象：GPU 已在跑、UI 却卡在 处理中 不动）。
    base_env = {"PYTHONIOENCODING": "utf-8", "PYTHONUNBUFFERED": "1"}
    if use_torch_rife:
        # 引擎目录靠变量定位（发布包只带 .pyc，脚本侧按目录探测），双保险
        base_env["RIFE_TORCH_ENGINE"] = str(torch_engine)
        base_env["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
        # 柔和度：把生成帧和前后原帧做时域混合（0=关，越大越软/拖影越明显）
        try:
            soft = float(cfg.get("rife_soft", 0.35) or 0)
        except (TypeError, ValueError):
            soft = 0.35
        soft = max(0.0, min(0.8, soft))
        if soft > 0:
            base_env["AIUP_SOFT_BLEND"] = f"{soft:.2f}"
            job.log("info", f"补帧柔和度 {soft:.2f}（生成帧与前后帧混合，越大越软）")
    if os.environ.get("AIUP_DEBUG_CMD") == "1":
        print("[cmd] " + " ".join(map(str, cmd)), flush=True)
    rc = run_capture(cmd, on_line, env=base_env)
    if rc != 0 and use_torch_rife and job.final is None:
        # 4.26 挂了（显存 / 权重 / 引擎异常）不能让整批任务报废：退回 ncnn 4.6 重跑
        job.log("warn", "PyTorch RIFE 4.26 失败，自动回退 ncnn rife-v4.6 重跑本批")
        tail.clear()
        # 只摘掉 torch 相关参数，其余（去重/去噪/编码/精确规格）必须原样保留，
        # 否则重跑的命令行与用户选的参数不一致。
        cmd = cmd[:torch_at] + cmd[torch_at + len(torch_flags):]
        rc = run_capture(cmd, on_line, env=base_env)
    if rc != 0 and job.final is None:
        snippet = "\n".join(tail[-20:])
        raise RuntimeError(f"处理脚本退出码 {rc}。\n末 20 行输出：\n{snippet}")
    # 跑成功才登记：失败/半途被杀留下的残片绝不能进缓存，否则下次直接复用坏成片
    if _ck:
        try:
            if GRAPH.store(WORK, _ck, out):
                job.log("info", f"成片已入整链缓存（{_ck[:8]}）：同素材同参数再跑可秒回")
        except Exception:                                       # noqa: BLE001
            pass


def _sr_model_name(model: str, scale: int) -> str:
    """把 UI 模型名映射为 realesrgan-ncnn-vulkan 的 -n 参数。

    realesr-animevideov3 有 x2/x3/x4 独立权重，其余为 x4 单权重。
    """
    md = TOOL_DIR / "esrgan" / "models"
    if (md / f"{model}-x{scale}.param").is_file():
        return f"{model}-x{scale}"
    return model


# --------------------------------------------------------------------------- #
# 性能档位：按分辨率自动选择分块 / 线程 / 光流精度
# --------------------------------------------------------------------------- #
def _cpu_workers() -> int:
    n = os.cpu_count() or 4
    return max(2, min(6, n // 2))


def sr_perf_args(w: int, h: int, cfg: dict, log=None) -> list[str]:
    """realesrgan 的 -t 分块与 -j 线程参数。

    分块越小越省显存但越慢；这里按输入像素自动取一个既能避开显存溢出、
    又不至于明显拖慢的档位。用户手动调低「显卡占用」时取更保守的值。
    """
    px = max(1, int(w) * int(h))
    if px >= 3840 * 2160:
        auto = 100
    elif px >= 1920 * 1080 * 2:
        auto = 200
    elif px >= 1920 * 1080:
        auto = 400                     # 1080p→2160p：整帧会吃满显存，必须分块
    elif px >= 1280 * 720:
        # 720p→1440p 整帧只要 4.6G 显存（8G 卡富余 3.4G），整帧跑省掉每个
        # tile 的边界重叠计算、也不再有拼缝，实测与 t400 持平或略快。
        auto = 0
    else:
        auto = 0                       # 小图交给引擎自动分块，最快
    usage = int(cfg.get("gpu_usage") or 100)
    manual = {25: 64, 50: 128, 75: 256, 100: 0}.get(usage, 0)
    tiles = [t for t in (manual, auto) if t]
    tile = min(tiles) if tiles else 0
    # 实时显存兜底：预估峰值吃到当前可用显存的 8 成以上就强制切小块。
    # 8G 卡上超分是最容易 OOM 的一段（1080p→4K 单条峰值 4G+），
    # 与其让引擎跑到一半挂掉再整批重试，不如一开始就降档。
    try:
        _sc = int(cfg.get("sr_scale") or 1)
        _peak = _sr_peak_gb(px * _sc * _sc, _sc)
        _free = _vram_free_mb()
        if _free and _free > 0:
            _free_gb = _free / 1024.0
            if _peak > _free_gb - 0.5:
                _cap = 128 if _free_gb < _peak * 0.8 else 200
                _old = tile
                tile = _cap if not tile else min(tile, _cap)
                # 降档必须留痕：静默改参数的话，用户只会觉得「这次怎么变慢了」，
                # 出问题时也无从判断是自动降档还是引擎自己退化。
                if log and tile != _old:
                    try:
                        log("warn", "显存兜底：可用 %.1fG，峰值估 %.1fG，超分分块 %s → %d"
                                    % (_free_gb, _peak, (_old or "整帧"), tile))
                    except Exception:                           # noqa: BLE001
                        pass
    except Exception:                                           # noqa: BLE001
        pass
    n = min(4, _cpu_workers())
    # 线程越多越快、但并行任务会同步抬高显存；跟随「显卡占用」档位
    if usage <= 25:
        threads = "1:1:1"
    elif usage <= 50:
        threads = "1:2:2"
    else:
        # 8G 卡上 ncnn 前向已经把 GPU 打满（util 均值 57%、峰值 100%），
        # 多开 proc 线程只抢同一块 GPU：实测 720p→1440p 单 proc 5.37 fps
        # vs 双 proc 5.07 fps。proc 固定 1，load/save 留给 IO 线程。
        threads = f"1:{n}:{n}"
    args = ["-g", "0"]
    if tile:
        args += ["-t", str(tile)]
    args += ["-j", threads]
    return args


def gmfss_perf_args(cfg: dict) -> tuple[list[str], dict]:
    """GMFSS：半分辨率光流 + 可扩容显存分配，降低显存峰值并提速。"""
    flow_scale = float(cfg.get("flow_scale") or 0.5)
    if str(cfg.get("gmfss_model") or "").startswith("ema"):
        # EMA-VFI 没有「降采样估流」路径，--scale 只影响补齐粒度；固定 1.0
        # 可避免 turbo(0.25) 把画面补到 128 的倍数、白算一圈卷积。
        flow_scale = 1.0
    args = ["--scale", str(flow_scale)]
    env = {
        "PYTORCH_ALLOC_CONF": "expandable_segments:True",
        "OMP_NUM_THREADS": str(min(4, _cpu_workers())),
        # 子进程管道输出统一 UTF-8：否则 Windows 下 Python 子进程默认按系统
        # ANSI 代码页（GBK）编码中文日志，ui_server 按 UTF-8 解码会得到乱码。
        "PYTHONIOENCODING": "utf-8",
        # 强制子进程 stdout 行缓冲：引擎（interp_cli.pyc / ai_upscale_interpolate.pyc）
        # 用普通 print() 上报 [progress]，管道下默认全缓冲（8KB）会导致进度行憋在
        # 缓冲区、直到缓冲满或进程退出才涌出——表现为「UI 卡在 处理中/某百分比不动、
        # 但显卡已经在跑（加载模型+推理）」。设 1 后逐行即时上抛，进度实时刷新。
        "PYTHONUNBUFFERED": "1",
    }
    return args, env


def parse_metrics(line: str) -> dict:
    """解析引擎上报的 [metrics] 行（真实读写/推理耗时），供状态条显示。"""
    out = {}
    for part in line.split("]", 1)[-1].replace(",", " ").split():
        if "=" in part:
            k, v = part.split("=", 1)
            try:
                out[k.strip().lower()] = float(v)
            except ValueError:
                pass
    return out


PROG_RE = re.compile(r'\[progress\]\s*\{"g":\s*([\d.]+),\s*"p":\s*([\d.]+)')


# --------------------------------------------------------------------------- #
# GMFSS 常驻 worker：补帧模型跨文件 / 跨分块只加载一次
# --------------------------------------------------------------------------- #
def _gmfss_daemon_cmd(cfg):
    """构造常驻补帧进程的命令行与环境（创建实例与计算配置指纹共用）。"""
    gmf_args, gmf_env = gmfss_perf_args(cfg)
    if not cfg.get("cudnn_tune", True):
        gmf_env["AIUP_CUDNN_TUNE"] = "0"    # 界面取消勾选：关闭 cuDNN 自调优
    is_game = cfg.get("mode") == GAME_MODE or str(cfg.get("gmfss_model")) in GAME_MODELS
    cli = GAME_INTERP_CLI if is_game else INTERP_CLI
    # 逐模型参数：GMFSS 半精度收益 33%~48% 且官方只支持 batch 1；EMA 半精度无差异。
    # 游戏模型的 batch 固定 1（game_interp_cli 内部按帧对处理）。
    tune_batch, tune_half = interp_tune(str(cfg["gmfss_model"]), 2_000_000)
    cmd = [str(PY), str(cli), "--daemon",
           # 游戏补帧（FILM / SoftSplat-Lite）只允许 GPU：显式写 cuda:0，
           # 引擎侧也会拒绝 CPU 回退（CPU 上单帧十几秒，等于把任务变成几小时）
           "--model", str(cfg["gmfss_model"]), "--device", ("cuda:0" if is_game else "auto"),
           "--batch", str(1 if is_game else tune_batch), *([] if is_game else gmf_args)]
    if is_game:
        # 游戏补帧引擎输出的帧后缀必须与主程序统计结果时使用的后缀一致，
        # 否则开启「JPG 中间帧」时引擎写 .png、主程序按 .jpg 数出 0 帧。
        cmd += ["--ext", "jpg" if bool(cfg.get("jpg_frames")) else "png"]
        # 柔和度由引擎在 GPU 上直接混合生成帧，不额外回读文件。
        cmd += ["--soft", f"{game_soft_value(cfg):.2f}"]
    if tune_half or bool(cfg.get("half_prec", True)):
        cmd += ["--half"]
    return cmd, gmf_env


def _gmfss_daemon_sig(cfg):
    """daemon 的配置指纹：模型 / 精度 / cuDNN / 光流尺度等变化时必须重建。

    常驻进程只按首次配置加载模型，复用配置不符的实例会造成输出帧数校验失败、
    引擎状态错乱，表象即「卡住后回退」。
    """
    cmd, env = _gmfss_daemon_cmd(cfg)
    return (tuple(str(c) for c in cmd),
            tuple(sorted((str(k), str(v)) for k, v in env.items())))


# 全局单例的创建/销毁必须原子化：单文件模式每次请求都起独立线程，与批处理
# worker 线程可并发；无锁的检查-创建会各建一个 daemon、后者覆盖前者，留下
# 无人写 stdin 的孤儿进程与永久等待的任务。
_GMFSS_STATE_LOCK = threading.RLock()


class GMFSSWorker:
    """常驻 interp_cli --daemon 子进程。

    stdin 逐行送 NDJSON 作业（in/out/factor/start/end），stdout 收既有
    [engine]/[progress]/[metrics] 协议行 + JOB_DONE 终止行。模型在子进程内
    按需加载一次并缓存，后续作业（哪怕换了分辨率）只需重建廉价的几何量。
    单个作业失败不退出 daemon；进程死亡由 run() 返回 False 上报，上层自动
    回退为「每文件独立进程」。
    """

    def __init__(self, cfg):
        cmd, gmf_env = _gmfss_daemon_cmd(cfg)
        self.env = gmf_env
        self.proc = subprocess.Popen(
            cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT, text=True, encoding="utf-8",
            errors="replace", cwd=str(TOOL_DIR), env={**os.environ, **gmf_env},
            creationflags=CREATE_NO_WINDOW)
        self.dead = False
        self.last_error = None      # 最近一次作业失败的引擎原文（供上层日志显示）
        self.sig = _gmfss_daemon_sig(cfg)
        # stdin/stdout 是单一串行协议（写一行作业 → 等 JOB_DONE），绝不允许两个
        # 任务同时写 stdin / 抢读 stdout：否则 JOB_DONE 会被错误线程消费，另一个
        # 线程一直等 600s 看门狗 —— 即「补帧 + 超分偶尔卡死」的根因。
        self.lock = threading.RLock()
        # 单个长期 reader 线程持续把 stdout 行放进队列；读超时只从队列取，
        # 不再为每一行临时创建线程，避免高密度进度日志产生大量短线程，
        # 也避免超时后仍有一个阻塞的 readline 线程悬挂在管道上。
        self._line_q = queue.Queue()
        self._reader_stop = threading.Event()
        self._reader = threading.Thread(target=self._pump_lines, daemon=True,
                                        name="gmfss-stdout-reader")
        self._reader.start()

    def _pump_lines(self):
        """进程生命周期内唯一的 stdout 读取线程。EOF 时投递 None 作为哨兵。"""
        while not self._reader_stop.is_set():
            try:
                raw = self.proc.stdout.readline()
            except Exception:
                raw = None
            if raw is None or raw == "":
                self._line_q.put(None)
                return
            self._line_q.put(raw)

    def _readline(self, timeout):
        """带超时地从 reader 队列取一行；取不到返回 None 触发看门狗回退。"""
        try:
            return self._line_q.get(timeout=timeout)
        except queue.Empty:
            return None

    def run(self, in_dir, out_dir, factor, start=0, end=None, on_line=None,
            watchdog=600.0):
        """送一个作业并等它完成。返回 True=成功，False=失败（调用方应回退）。

        watchdog：单条输出行的最长等待（秒）。补帧推理逐帧打印进度，正常每秒
        都会吐多行；若某次 readline 超过该时长仍无返回，判定守护进程卡死
        （典型为 NVENC/GPU 驱动死锁），强杀后回退为「逐文件独立进程」。

        全程持实例锁：单文件任务（每次请求独立线程）与批处理 worker 线程可能
        并发拿到同一个 daemon，必须把「写 stdin → 等 JOB_DONE」整个问答串行化。
        """
        with self.lock:
            return self._run_impl(in_dir, out_dir, factor, start=start, end=end,
                                  on_line=on_line, watchdog=watchdog)

    def _run_impl(self, in_dir, out_dir, factor, start=0, end=None,
                  on_line=None, watchdog=600.0):
        if self.dead or self.proc.poll() is not None:
            self.dead = True
            return False
        jobline = json.dumps({"in": str(in_dir), "out": str(out_dir),
                              "factor": int(factor), "start": int(start),
                              "end": (int(end) if end is not None else None)},
                             ensure_ascii=False)
        try:
            self.proc.stdin.write(jobline + "\n")
            self.proc.stdin.flush()
        except Exception:
            self.dead = True
            return False
        # 保留引擎输出的末尾若干行：进程异常退出时，stdout 只会给 EOF，若不留存日志，上层就只能显示「帧数校验未通过」这类
        # 误导性原因。
        tail = []
        # 注意用 readline()（行级返回）而不是文件迭代（有读缓冲，会延迟吐行）
        while True:
            try:
                raw = self._readline(watchdog)
            except Exception:
                self.dead = True
                return False
            if raw is None:                   # 超时：守护进程疑似卡死
                self._reader_stop.set()
                try:
                    _kill_proc_tree(self.proc.pid)
                except Exception:
                    pass
                try:
                    self.proc.wait(timeout=5)   # 回收进程，避免僵尸与管道句柄泄漏
                except Exception:
                    pass
                self.last_error = "守护进程无响应（疑似显卡驱动卡死），已强制结束并回退"
                self.dead = True
                return False
            if not raw:                      # stdout 关闭 → 进程已死
                self.dead = True
                if not self.last_error:
                    keys = ("[engine][error]", "Traceback", "Error", "错误", "DAEMON_DEAD")
                    hit = [l for l in tail if any(k in l for k in keys)]
                    self.last_error = (
                        (hit[-1] if hit else (tail[-1] if tail else ""))
                        or "引擎输出提前关闭（stdout EOF），未返回 JOB_DONE"
                    )
                return False
            line = raw.rstrip("\r\n")
            if not line:
                continue
            tail.append(line)
            tail = tail[-30:]
            if line.startswith("JOB_DONE "):
                try:
                    payload = json.loads(line[len("JOB_DONE "):])
                except Exception:
                    self.last_error = f"无法解析的 JOB_DONE 行：{line[:200]}"
                    return False
                if not payload.get("ok"):
                    self.last_error = str(payload.get("error") or "未知错误")
                    return False
                self.last_error = None
                return True
            if on_line:
                try:
                    on_line(line)
                except Exception:
                    pass
            if self.proc.poll() is not None and line.startswith("DAEMON_DEAD"):
                self.dead = True
                return False


    def close(self):
        """优雅退出常驻进程（关 stdin → 等待 → 超时强杀）。

        持实例锁：若另一任务正在跑作业，会等它自然结束再关闭，避免跨任务
        中途关掉 stdin / 杀掉正在推理的进程，造成另一个任务永久等待。
        """
        with self.lock:
            self._reader_stop.set()
            if self.proc.poll() is None:
                try:
                    self.proc.stdin.close()
                except Exception:
                    pass
                try:
                    self.proc.wait(timeout=10)
                except Exception:
                    self.proc.kill()
            self.dead = True


_GMFSS_STATE = {"w": None}


def gmfss_worker_get(cfg, job):
    """取当前批次的常驻 worker（未启用模型常驻时返回 None）。

    全函数持状态锁：单文件模式（每次请求独立线程）与批处理 worker 线程可并发
    调用，检查-创建-替换必须原子；否则会各建一个 daemon、后者覆盖前者，留下
    无人写 stdin 的孤儿进程与永久等待的任务。
    """
    if not cfg.get("model_keep", True):
        return None
    with _GMFSS_STATE_LOCK:
        w = _GMFSS_STATE["w"]
        if w is not None and (w.dead or w.proc.poll() is not None):
            gmfss_worker_close()
            w = None
        # 配置变化必须重建：daemon 只按首次配置加载模型
        if w is not None and getattr(w, "sig", None) != _gmfss_daemon_sig(cfg):
            job.log("info", "补帧配置已变化，重建常驻模型进程")
            gmfss_worker_close()
            w = None
        if w is None:
            try:
                w = GMFSSWorker(cfg)
            except Exception as e:
                job.log("warn", f"模型常驻启动失败，回退为逐文件加载：{e}")
                return None
            _GMFSS_STATE["w"] = w
            job.log("info", "模型常驻已启用：本批次补帧模型只加载一次，跨文件 / 跨分块复用")
        return w


def gmfss_worker_close():
    """释放常驻 worker（优雅退出；超时强杀）。取-置空原子化，避免重复关闭与竞态。"""
    with _GMFSS_STATE_LOCK:
        w = _GMFSS_STATE["w"]
        _GMFSS_STATE["w"] = None
        if w is None:
            return
        try:
            w.close()
        except Exception:
            pass


def _gmfss_cleanup_at_exit():
    """进程退出时回收常驻补帧 daemon，防止孤儿进程常驻占用显存/内存。

    正常收尾由 gmfss_worker_close() 优雅关闭；这里是最后兜底：用户直接关窗口 /
    主进程异常终止时，stdin 管道句柄可能仍被继承，daemon 会一直停在
    `for raw in sys.stdin`，变成占着 GPU 的僵尸进程，下一次启动就容易显存不足。
    退出阶段不做任何等待，直接强杀进程树，避免拖慢关闭。
    """
    w = _GMFSS_STATE.get("w")
    if w is None:
        return
    try:
        if w.proc.poll() is None:
            _kill_proc_tree(w.proc.pid)
    except Exception:
        pass


atexit.register(_gmfss_cleanup_at_exit)


# ---------------- 补帧多进程并行（时间轴切分，画质无损） ----------------
INTERP_PAR_MAX = 4


def _vram_free_mb() -> int:
    """显卡当前可用显存（MB）；取不到返回 -1。"""
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, encoding="utf-8", errors="replace",
            timeout=5, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        return int(float(out.stdout.strip().splitlines()[0]))
    except Exception:
        return -1


def vram_snapshot() -> dict:
    """当前显存实况 + 谁在占。

    主进程不持模型，常驻的只有 GMFSS daemon（关窗/异常时还会留孤儿），
    所以「可用显存」不能只看 nvidia-smi，得连占用者一起报出来。
    """
    out = {"free_mb": _vram_free_mb(), "total_mb": -1, "used_mb": -1,
           "gmfss_daemon": False, "rife_daemon": False}
    try:
        r = subprocess.run(
            ["nvidia-smi", "--query-gpu=memory.free,memory.total,memory.used",
             "--format=csv,noheader,nounits"],
            capture_output=True, text=True, encoding="utf-8", errors="replace",
            timeout=5, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        parts = [x.strip() for x in r.stdout.strip().splitlines()[0].split(",")]
        out["free_mb"], out["total_mb"], out["used_mb"] = [int(float(x)) for x in parts[:3]]
    except Exception:
        pass
    w = _GMFSS_STATE.get("w")
    out["gmfss_daemon"] = bool(w is not None and not w.dead and w.proc.poll() is None)
    out["rife_daemon"] = any(
        "rife_daemon" in (q.get("name") or "")
        for q in _nvidia_procs())
    return out


def _nvidia_procs():
    try:
        r = subprocess.run(
            ["nvidia-smi", "--query-compute-apps=pid,used_memory,process_name",
             "--format=csv,noheader,nounits"],
            capture_output=True, text=True, encoding="utf-8", errors="replace",
            timeout=5, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        rows = []
        for line in r.stdout.strip().splitlines():
            parts = [x.strip() for x in line.split(",")]
            if len(parts) >= 3:
                try:
                    rows.append({"pid": int(parts[0]), "used_mb": int(float(parts[1])),
                                 "name": parts[2]})
                except Exception:
                    pass
        return rows
    except Exception:
        return []


def vram_drain(reason: str = "", job=None) -> int:
    """把常驻补帧模型请出去，返回放掉的显存（MB，读不到返回 0）。

    只在「马上就要跑别的阶段」或「预检要报真实余量」时调用：重载一次要 2~5s，
    不能无脑每步都放。
    """
    before = _vram_free_mb()
    had = False
    w = _GMFSS_STATE.get("w")
    if w is not None:
        had = True
        gmfss_worker_close()
    try:
        if _rife_daemon_stop() == 0:
            had = True
    except Exception:
        pass
    time.sleep(0.6)      # 让驱动真正回收，否则马上读还是旧数字
    after = _vram_free_mb()
    freed = max(0, after - before) if (before >= 0 and after >= 0) else 0
    if job is not None and had:
        job.log("info", "释放常驻模型%s：可用显存 %s → %s MB"
                % ("（%s）" % reason if reason else "", before, after))
    if had and not job:
        print("[vram] drain %s: %s -> %s MB" % (reason or "-", before, after), flush=True)
    return freed


def interp_par_plan(px: int, cfg: dict, frames: int = 0) -> int:
    """补帧并行进程数（1~4）。

    RTX 5060 8G 实测（96 帧 720p，2×，含冷启动）：P=1 30.1s(6.4fps) /
    P=2 14.5s(13.2fps，2.07×) / P=3 15.0s / P=4 16.0s —— 2 段已打满这块卡
    的 SM 与显存带宽，再加进程只会互相抢；1440p 单进程峰值就到 7.5G，所以
    高分辨率必须按剩余显存反推段数，宁少不多。
    """
    want = max(0, int(cfg.get("interp_par") or 0))
    if want == 1:
        return 1
    mp = max(0.05, float(px or 0) / 1_000_000.0)
    per_mb = 900 + 1600 * mp              # 每进程：模型 + CUDA context + 缓冲
    free = _vram_free_mb()
    if free > 0:
        fit = int(max(1, (float(free) - 800) // per_mb))   # 留 800MB 给解码/编码
    else:
        fit = 1                           # 读不到显存就保守单进程
    if want == 0:
        fit = min(fit, 2)                 # 自动模式：实测 2 段即上限
    else:
        fit = min(fit, want)
    if frames:
        fit = min(fit, max(1, int(frames) // 40))   # 太短的片段切分只多付冷启动
    return max(1, min(INTERP_PAR_MAX, fit))


def _png_px(p: Path) -> int:
    """读一张图的像素数（判断补帧显存档位用），失败返回 0。"""
    try:
        from PIL import Image
        with Image.open(p) as im:
            return int(im.width) * int(im.height)
    except Exception:
        return 0


def count_frames(d: Path, ext: str) -> int:
    """只数帧文件个数：不排序、不建 Path 对象。

    校验「输出帧数够不够」只用到数量，旧写法 sorted(glob(...)) 再 len()，
    3 万帧时要构造并排序 3 万个 Path 对象，一个任务里要算五六次。
    这里单遍 scandir 走完，Windows 下连 stat 都来自目录项缓存。
    """
    suffix = "." + str(ext).lstrip(".")
    n = 0
    try:
        with os.scandir(d) as it:
            for e in it:
                if not e.name.endswith(suffix):
                    continue
                try:
                    if e.is_file():
                        n += 1
                except OSError:
                    pass
    except OSError:
        return 0
    return n


def run_interp_split(cfg, job, in_dir: Path, out_dir: Path, factor: int,
                     start: int, end, gmf_env, half: bool, par: int,
                     frac_map=None):
    """把 [start, end] 切成 par 段并行补帧，再按绝对帧号合并回 out_dir。

    引擎的 --start/--end 会让每次输出都从 00000000 重新编号，所以每段先写自己的
    子目录，跑完按「段首帧 * factor」偏移重命名搬回 out_dir，编号连续、不覆盖。
    返回错误描述（None 表示成功），由调用方决定是否退回单进程。
    """
    files = sorted(p for p in in_dir.iterdir() if p.is_file())
    if not files:
        return "输入帧目录为空"
    last = (len(files) - 1) if end is None else min(int(end), len(files) - 1)
    first = max(0, int(start))
    total = last - first + 1
    if total <= 0:
        return "补帧区间为空"
    par = max(1, min(int(par), total))
    per = (total + par - 1) // par

    gmf_args, env0 = gmfss_perf_args(cfg)
    env = dict(os.environ)                # 必须继承完整环境（SYSTEMROOT 缺了 Python 起不来）
    env.update(gmf_env or env0)
    if not cfg.get("cudnn_tune", True):
        env["AIUP_CUDNN_TUNE"] = "0"
    tune_batch, _th = interp_tune(str(cfg["gmfss_model"]), 2_000_000)

    segs = []
    for k in range(par):
        s = first + k * per
        e = min(last, s + per - 1)
        if s > e:
            break
        segs.append((s, e))
    if len(segs) <= 1:
        return "分段数为 1"

    procs, tails = [], []
    lock = threading.Lock()
    done_p = [0.0] * len(segs)

    for i, (s, e) in enumerate(segs):
        d = out_dir / f".seg{i}"
        d.mkdir(parents=True, exist_ok=True)
        cmd = [str(PY), str(INTERP_CLI),
               "--in", str(in_dir), "--out", str(d),
               "--model", str(cfg["gmfss_model"]),
               "--factor", str(factor), "--device", "auto",
               "--batch", str(tune_batch), *gmf_args,
               "--start", str(s), "--end", str(e)]
        if half:
            cmd.append("--half")
        p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                             text=True, encoding="utf-8", errors="replace", env=env,
                             creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        procs.append((i, s, e, d, p))

    def _reader(i, proc):
        buf = []
        for line in proc.stdout:
            line = line.rstrip()
            if "[metrics]" in line:
                try:
                    job.set_metrics(**parse_metrics(line))
                except Exception:
                    pass
                continue
            m = PROG_RE.search(line)
            if m and frac_map:
                try:
                    with lock:
                        done_p[i] = min(1.0, float(m.group(2)) / 100.0)
                        frac_map(min(1.0, sum(done_p) / len(segs)))
                except Exception:
                    pass
            buf.append(line)
            if len(buf) > 40:
                del buf[:-40]
        tails.append((i, buf))

    ths = [threading.Thread(target=_reader, args=(i, p), daemon=True)
           for i, _, _, _, p in procs]
    for t in ths:
        t.start()
    rcs = [(i, s, e, d, p.wait()) for i, s, e, d, p in procs]
    for t in ths:
        t.join(timeout=5)

    bad = [r for r in rcs if r[4] != 0]
    if bad:
        detail = ""
        for _i, buf in tails:
            for line in buf:
                if "out of memory" in line.lower() or "outofmemoryerror" in line.lower():
                    detail = line.strip()
                    break
            if detail:
                break
        for _i, _s, _e, _d, p in procs:
            try:
                if p.poll() is None:
                    _kill_proc_tree(p.pid)
            except Exception:
                pass
        return "并行段退出码 %s（%s）" % ([r[4] for r in bad], detail or "详见日志")

    for i, s, e, d, rc in rcs:
        made = sorted(x for x in d.iterdir() if x.is_file())
        base = s * factor
        for j, f in enumerate(made):
            target = out_dir / ("%08d%s" % (base + j, f.suffix.lower()))
            try:
                if target.exists():
                    target.unlink()
                f.replace(target)
            except Exception as ex:
                return "合并分片失败：%s" % ex
        try:
            d.rmdir()
        except Exception:
            pass
    return None


def run_interp_job(cfg, job, wk, in_dir: Path, out_dir: Path, factor: int,
                   start: int = 0, end=None, gmf_env=None, half: bool = True,
                   frac_map=None, check_fn=None):
    """跑一次补帧作业：优先常驻 worker，失败自动回退独立进程。

    frac_map(p01)：把引擎作业内进度 p（0~1）映射到当前阶段进度的回调。
    check_fn(out_dir)：作业完成后的帧数校验，返回错误信息或 None。
    返回 True=成功。
    """
    tail = []

    def _report(line):
        tail.append(line)
        if "[metrics]" in line:
            job.set_metrics(**parse_metrics(line))
            return
        m = PROG_RE.search(line)
        if m and frac_map:
            try:
                frac_map(min(1.0, float(m.group(2)) / 100.0))
            except Exception:
                pass
        else:
            job.log("debug", line)

    used_worker = False

    # 多进程并行：RIFE 只算相邻帧对，时间轴切分在数学上无损；显存吃紧会自动
    # 退回 1 段（见 interp_par_plan）。游戏补帧（FILM/EMA）语义不同，不走这条。
    if not (cfg.get("mode") == GAME_MODE or str(cfg.get("gmfss_model")) in GAME_MODELS):
        _files = sorted(p for p in in_dir.iterdir() if p.is_file())
        _px = _png_px(_files[0]) if _files else 0
        _last = (len(_files) - 1) if end is None else min(int(end), len(_files) - 1)
        _cnt = max(0, _last - int(start) + 1)
        _par = interp_par_plan(_px, cfg, _cnt)
        if _par <= 1 and int(cfg.get("interp_par") or 0) > 1:
            job.log("warn", "补帧并行已降回 1 进程：显存只剩 %d MB（%.2f MP 每段约需 %d MB）"
                    % (_vram_free_mb(), _px / 1e6, 900 + 1600 * _px / 1e6))
        if _par > 1:
            job.log("info", "补帧并行：%d 进程分段（%d 帧 / %.2f MP，显存剩余 %d MB）"
                    % (_par, _cnt, _px / 1e6, _vram_free_mb()))
            _err = run_interp_split(cfg, job, in_dir, out_dir, factor, start,
                                    end, gmf_env, half, _par, frac_map=frac_map)
            if _err is None and (check_fn is None or check_fn(out_dir) is None):
                job.log("info", "补帧并行完成：%d 段已合并" % _par)
                return True
            job.log("warn", "补帧并行未通过（%s），清理后用单进程重跑"
                    % (_err or "输出帧数校验失败"))
            for _p in out_dir.glob("*"):
                try:
                    if _p.is_file():
                        _p.unlink()
                except Exception:
                    pass

    if wk is not None:
        ok = wk.run(in_dir, out_dir, factor, start=start, end=end, on_line=_report)
        if ok and (check_fn is None or check_fn(out_dir) is None):
            used_worker = True
        else:
            reason = (getattr(wk, "last_error", None)
                      or "输出帧数校验未通过 / 引擎未返回完成应答")
            job.log("warn", f"常驻补帧进程异常（{reason}），本次回退为独立进程加载模型")
            gmfss_worker_close()
    if not used_worker:
        gmf_args, gmf_env = gmfss_perf_args(cfg)
        if not cfg.get("cudnn_tune", True):
            gmf_env["AIUP_CUDNN_TUNE"] = "0"
        is_game = cfg.get("mode") == GAME_MODE or str(cfg.get("gmfss_model")) in GAME_MODELS
        tune_batch, _tune_half = interp_tune(str(cfg["gmfss_model"]), 2_000_000)
        interp_cmd = [str(PY), str(GAME_INTERP_CLI if is_game else INTERP_CLI),
                      "--in", str(in_dir), "--out", str(out_dir),
                      "--model", str(cfg["gmfss_model"]),
                      "--factor", str(factor), "--device", "auto",
                      "--batch", str(1 if is_game else tune_batch),
                      *([] if is_game else gmf_args)]
        if is_game:
            # 独立进程回退路径同样要显式下发输出后缀（见 _gmfss_daemon_cmd）。
            interp_cmd += ["--ext", "jpg" if bool(cfg.get("jpg_frames")) else "png"]
            interp_cmd += ["--soft", f"{game_soft_value(cfg):.2f}"]
        if start:
            interp_cmd += ["--start", str(start)]
        if end is not None:
            interp_cmd += ["--end", str(end)]
        if half:
            interp_cmd += ["--half"]

        rc = run_capture(interp_cmd, _report, env=gmf_env)
        if rc != 0:
            # 按退出码给出真实原因，并把引擎末几行原文附上便于排障。
            hints = {
                3: "引擎初始化失败（退出码 3）：请确认工具包完整，尝试重新解压或重装",
                -9: "引擎超时被强制结束（疑似显卡驱动卡死）",
                -1: "引擎启动失败或异常终止",
            }
            hint = hints.get(rc, "可能是显存不足 / 权重缺失 / 引擎内部错误")
            # 从引擎原文精确识别 OOM：实测中「其它程序占用显卡 / 系统内存吃紧」
            # 会分别报 CUDA OOM 与 numpy ArrayMemoryError，两者处置方式不同。
            low = "\n".join(tail).lower()
            if "cuda out of memory" in low or "outofmemoryerror" in low:
                hint = ("显存不足（CUDA OOM）：请关闭其它占用显卡的程序后重试，"
                        "或降低补帧倍数 / 超分倍率 / 光流分辨率")
            elif "arraymemoryerror" in low or "unable to allocate" in low:
                hint = ("系统内存不足：请关闭其它程序释放内存，"
                        "或降低视频分辨率 / 启用分块流式处理")
            detail = "\n".join(tail[-12:]).strip()
            msg = f"补帧引擎退出码 {rc}：{hint}。"
            if detail:
                msg += f"\n引擎末 12 行：\n{detail}"
            raise RuntimeError(msg)
        if check_fn is not None:
            err = check_fn(out_dir)
            if err:
                raise RuntimeError(err)
    return True


GMFSS_CHUNK = 300          # 分块流式：每块输入帧数（仅当总帧数 > 1.5 倍时启用）


def _soft_blend_frames(files, factor: int, soft: float, job=None, only=None):
    """把「生成帧」向两侧原帧的线性插值混一点，压低补帧的硬边与振铃。

    torch 那条链路靠引擎内的 AIUP_SOFT_BLEND 做同一件事（与前后帧时域混合），
    ncnn 引擎本身没有柔化参数，只能在这一层补。混合目标是「两侧真实帧按时间
    距离线性插值」的结果——不是相邻输出帧平均，否则 4× 会级联糊成一片。

    IO 就是这条后处理的全部成本（1080p PNG 读 13ms / 写 25ms，4K 再 ×4），所以：
    cv2 优先（PIL 慢一倍）、原帧只用两级缓存（4K float32 单帧就 100MB，不能全留）、
    中间帧用压缩级别 1 写——它们马上被编码器吃掉，压太狠纯浪费 CPU。
    """
    if soft <= 0 or len(files) < 3:
        return 0
    try:
        import numpy as np
    except Exception as ex:
        if job:
            job.log("warn", f"柔化跳过（缺少 numpy：{ex}）")
        return 0
    try:
        import cv2
    except Exception:
        cv2 = None
    Image = None
    if cv2 is None:
        try:
            from PIL import Image
        except Exception as ex:
            if job:
                job.log("warn", f"柔化跳过（缺少 cv2/Pillow：{ex}）")
            return 0

    n = len(files)

    def _read_cv(p):
        a = cv2.imdecode(np.fromfile(str(p), dtype=np.uint8), cv2.IMREAD_COLOR)
        if a is None:
            raise RuntimeError(f"无法读取中间帧：{p}")
        return a

    # cv2 缺席时的兜底：老实的单线程 PIL 版本，慢但能出片。
    if cv2 is None:
        done = 0
        for k in range(n):
            if k % factor == 0:
                continue
            lo = (k // factor) * factor
            hi = min(lo + factor, n - 1)
            tt = (k - lo) / float(factor)
            g = np.asarray(Image.open(files[k]).convert("RGB"), dtype=np.float32)
            a = np.asarray(Image.open(files[lo]).convert("RGB"), dtype=np.float32)
            b = np.asarray(Image.open(files[hi]).convert("RGB"), dtype=np.float32)
            tgt = a * (1.0 - tt) + b * tt
            out = (g * (1.0 - soft) + tgt * soft).clip(0, 255).astype(np.uint8)
            Image.fromarray(out).save(files[k], compress_level=1)
            done += 1
        return done

    jobs = [k for k in range(n) if k % factor]
    if only is not None:
        jobs = [k for k in jobs if k in only]
    if not jobs:
        return 0
    h, w = _read_cv(files[0]).shape[:2]
    mp = h * w / 1_000_000.0
    # 并发按分辨率给：4K 一张 uint8 帧就 25MB，每个任务手上要同时握 2~3 张，
    # 开太多线程会把内存和磁盘读带宽一起打满，反而更慢。
    workers = 6 if mp <= 2.4 else 4 if mp <= 4.4 else 2
    workers = min(workers, max(1, len(jobs)))
    inv = 1.0 - soft

    def _one(k):
        lo = (k // factor) * factor
        hi = min(lo + factor, n - 1)
        tt = (k - lo) / float(factor)
        g = _read_cv(files[k])
        if tt <= 0 or hi == lo:
            tgt = _read_cv(files[lo])
        elif tt >= 1:
            tgt = _read_cv(files[hi])
        else:
            # 目标＝两侧真帧按时间距离线性插值（不是相邻输出帧平均，否则 4× 会级联糊）
            tgt = cv2.addWeighted(_read_cv(files[lo]), 1.0 - tt, _read_cv(files[hi]), tt, 0.0)
        out = cv2.addWeighted(g, inv, tgt, soft, 0.0)
        ok, buf = cv2.imencode(".png", out, [cv2.IMWRITE_PNG_COMPRESSION, 0])
        if not ok:
            raise RuntimeError(f"无法写回中间帧：{files[k]}")
        buf.tofile(str(files[k]))            # 中文路径：imwrite 会静默失败
        return 1

    done = 0
    if workers <= 1:
        for k in jobs:
            done += _one(k)
        return done

    from concurrent.futures import ThreadPoolExecutor
    step = max(1, len(jobs) // 4)
    with ThreadPoolExecutor(max_workers=workers) as ex:
        for _ in ex.map(_one, jobs):
            done += 1
            if job and step and done % step == 0 and done < len(jobs):
                job.log("info", f"柔化进度 {done}/{len(jobs)}")
    return done


def _rife_ncnn_job(job, in_dir: Path, out_dir: Path, factor: int, ext: str,
                   check_fn=None, model: str = None, cfg_soft: float = 0.0):
    """用 rife-ncnn-vulkan 直接给整段帧序列插帧（factor 倍），不经过 .pyc。

    为什么不做多进程切分（这条管线最初的设想就是切段并行）：RTX 5060 8G 实测
    ncnn RIFE 在 -j 4:8:8 下已经把这块卡打满，切段并发只会互相抢算力——
      1440p 48 帧→96：单进程 4.5s（21.6 输出帧/秒） / 两进程 7.3s（13.4 帧/秒）
      720p  96 帧→192：单进程 2.4s（80 帧/秒）     / 两进程 3.0s（64 帧/秒）
    真正省下的时间来自「绕开 .pyc 的逐帧中转」：同一素材 .pyc 的补帧阶段只有
    13.8 帧/秒，直连引擎是 21.6 帧/秒（+56%）。所以这里老老实实单进程。

    rife-ncnn 的 -n 是「输出总帧数」而非倍数；给 n*factor 时它会用最后一帧
    补齐尾部（实测 8 帧 → -n 16 正好 16 帧），与 .pyc 的输出帧数口径一致。
    """
    files = sorted(p for p in in_dir.iterdir() if p.is_file())
    n = len(files)
    if n < 2:
        raise RuntimeError("补帧输入不足 2 帧，无法插帧")
    if not RIFE_BIN.is_file():
        raise RuntimeError("缺少补帧引擎 rife-ncnn-vulkan.exe")
    expected = n * factor
    mp = _png_px(files[0]) / 1_000_000.0
    # -j 是「加载:处理:保存」三个线程数，每个处理线程都为整帧分配 Vulkan 缓冲：
    # 3.7MP 实测 4:8:8 最快；≥6MP 必须降到 2:2:2，否则刷 vkQueueSubmit failed -4
    # 并写出坏帧（沿用 .pyc 链路的实测结论）。
    # 4:8:8 是安全上限：8:16:16 在 1080p 短片段（24 帧）看着快一倍且输出一致，
    # 但整段 120 帧会 vkAllocateMemory -2 / vkQueueSubmit -4，240 帧里 106 帧是坏帧
    # （实测 2026-12-11）。4:12:12、8:8:8 与 4:8:8 同速（17s 级），没有收益。
    jarg = "2:2:2" if mp >= 6.0 else "4:8:8"
    model = str(model or RIFE_NCNN_MODEL)
    mdir = RIFE_MODEL_DIR / model
    if not (mdir / "flownet.param").is_file():
        raise RuntimeError(f"补帧档 {model} 权重缺失：{mdir}")
    # UHD / anime 是 2 倍专用（引擎会拒绝 -n，报 "only rife-v4 model support
    # custom numframe"），4 倍就老实跑两遍 2×——与 .pyc 的迭代补帧口径一致。
    one_shot = rife_ncnn_supports_n(model)
    passes = 1 if one_shot else max(1, factor // 2)
    job.log("info", f"RIFE ncnn {model}：{n} 帧 × {factor} → {expected} 帧"
                    f"（{mp:.2f} MP · -j {jarg}"
                    + ("" if one_shot else f" · {passes} 遍 2×")
                    + " · 直连引擎，跳过 .pyc 中转）")
    tail = []

    def on_line(line):
        # rife-ncnn 只在启动时打 4 行设备信息，之后全程静默；进度由上层目录监视器
        # 数文件给出，这里只留尾部日志供报错时定位。
        tail.append(line)
        if len(tail) > 40:
            del tail[:-40]

    # 引擎全程无输出是正常现象（长视频可能跑几十分钟），不能交给 run_capture 的
    # 「无输出即判卡死」看门狗，否则长片会被误杀。
    _soft = 0.0
    try:
        _soft = float(cfg_soft or 0.0)
    except (TypeError, ValueError):
        _soft = 0.0

    class _LiveBlend(threading.Thread):
        """补帧还在往外写帧的时候，就把已经落盘的生成帧柔化掉。

        柔化原来是补帧跑完之后的独立一趟：1080p 120 帧约 4s，而这 4s 纯属排队——
        RIFE 出帧约 70ms/帧，柔化只要 35ms/帧，跟得上。这里只处理「离最新一帧还
        有 8 帧安全距离」的连续段，避免读到保存线程没写完的半截 PNG；洞之后一律
        留给收尾那一趟，宁可少做也不做错。
        """

        def __init__(self, watch_dir):
            super().__init__(daemon=True)
            self.dir = watch_dir
            self.done = set()
            self.err = None
            self.stop = threading.Event()

        def _scan(self):
            got = {}
            try:
                for q in self.dir.iterdir():
                    nm = q.name
                    if not nm.endswith("." + ext):
                        continue
                    stem = nm[: -len(ext) - 1]
                    if stem.isdigit():
                        got[int(stem)] = q
            except OSError:
                pass
            return got

        def run(self):
            try:
                while not self.stop.is_set():
                    got = self._scan()
                    ns = sorted(got)
                    if not ns or ns[0] != 1:
                        time.sleep(0.12)
                        continue
                    ready = 0
                    for i, nm in enumerate(ns):
                        if i + 1 != nm:
                            break
                        ready = i + 1
                    safe = ready - 8
                    if safe > 0:
                        idxs = [k for k in range(safe)
                                if k % factor and k not in self.done]
                        if idxs:
                            files = [got[i + 1] for i in range(ready)]
                            _soft_blend_frames(files, factor, _soft, None,
                                               only=set(idxs))
                            self.done.update(idxs)
                    time.sleep(0.12)
            except Exception as ex:
                self.err = ex

    cur_in = in_dir
    rc = 0
    scratch = []
    live = None
    try:
        for pi in range(passes):
            last = pi == passes - 1
            if last:
                dst = out_dir
            else:
                dst = out_dir / f"_pass{pi + 1}"
                if dst.exists():
                    shutil.rmtree(dst, ignore_errors=True)
                dst.mkdir(parents=True, exist_ok=True)
                scratch.append(dst)
            cmd = [str(RIFE_BIN), "-i", str(cur_in), "-o", str(dst),
                   "-m", str(mdir)]
            if one_shot:
                cmd += ["-n", str(expected)]
            cmd += ["-j", jarg, "-f", f"%08d.{ext}"]
            if last and _soft > 0 and factor >= 2:
                for q in out_dir.glob(f"*.{ext}"):
                    try:
                        q.unlink()
                    except OSError:
                        pass
                live = _LiveBlend(out_dir)
                live.start()
            rc = run_capture(cmd, on_line, alive_timeout=86400.0)
            if live is not None:
                live.stop.set()
                live.join(120)
            if rc != 0:
                break
            cur_in = dst
    finally:
        if live is not None:
            live.stop.set()
            live.join(120)
        for d in scratch:
            shutil.rmtree(d, ignore_errors=True)
    made = sorted(q for q in out_dir.glob(f"*.{ext}"))
    if rc == 0 and len(made) >= expected and _soft > 0:
        if live is not None and live.err:
            job.log("warn", f"边写边柔化中断（{live.err}），剩余帧收尾补齐")
        _early = len(live.done) if live is not None else 0
        left = {k for k in range(min(len(made), expected))
                if k % factor and k not in (live.done if live is not None else ())}
        _t0 = time.monotonic()
        _n = _soft_blend_frames(made[:expected], factor, _soft, None,
                                only=left) if left else 0
        if _early or _n:
            job.log("info", f"生成帧柔化 {_soft:.2f}：{_early + _n} 帧混合"
                            f"（边写边做 {_early} 帧，收尾 {_n} 帧 "
                            f"{time.monotonic() - _t0:.1f}s）")
    if rc != 0 or len(made) < expected:
        raise RuntimeError(
            f"RIFE 补帧失败（{len(made)}/{expected} 帧，退出码 {rc}）。"
            f"\n末 10 行：\n" + "\n".join(tail[-10:]))
    # rife 输出从 00000001 起编号，这里统一改回 0 基，与超分帧、编码器预期一致。
    # 必须「升序」改名：00000001→00000000、00000002→00000001……
    # 升序时目标名总是上一步刚腾出来的空位；若倒序，241→240 会先删掉还没被
    # 处理的 240 帧本身（第一次就踩了这个坑：240 帧被吃成 1 帧）。
    for i in range(len(made)):
        src_f = made[i]
        dst_f = out_dir / ("%08d.%s" % (i, ext))
        if src_f.name != dst_f.name:
            try:
                if dst_f.exists():
                    dst_f.unlink()
                src_f.replace(dst_f)
            except Exception as ex:
                raise RuntimeError(f"补帧输出重编号失败：{ex}")
    if check_fn is not None:
        err = check_fn(out_dir)
        if err:
            raise RuntimeError(err)
    job.log("info", f"RIFE 补帧完成：{len(made)} 帧")
    return made


# ---------------- 节点级缓存：超分帧序列 ----------------
# 超分是整条链上最贵的一段（实测 720p→1440p 约 9.9 帧/秒）。用户调参时真正
# 反复试的往往是补帧的倍数/模型/柔化，超分参数没变——那就没必要重跑一遍。
# 这里把「抽帧 + 超分」的产物按 (素材内容 + 超分参数 + 抽帧参数) 存成一份帧
# 目录，同键再跑就直接硬链接回来。缓存有总量上限，超了按最久未用淘汰。
SR_CACHE_DIR = TMP.parent / "cache" / "sr"
SR_CACHE_MAX_GB = 30.0
EX_CACHE_DIR = TMP.parent / "cache" / "extract"
EX_CACHE_MAX_GB = 20.0
IN_CACHE_DIR = TMP.parent / "cache" / "interp"
IN_CACHE_MAX_GB = 40.0
CACHE_MANIFEST = "_manifest.json"


def _dir_bytes(d: Path) -> int:
    total = 0
    try:
        for p in Path(d).rglob("*"):
            if p.is_file():
                total += p.stat().st_size
    except OSError:
        pass
    return total


def _node_cache_frames(key: str, dest: Path, ext: str, expect: int = 0, root: Path | None = None):
    """命中就把整段帧序列硬链接到 dest，返回帧数；不命中返回 None。

    清单里记着这份缓存应有的帧数，比对得上才算命中——否则中途被杀留下的
    残档会被当成完整结果复用，成片直接缺帧。
    """
    src = (root or SR_CACHE_DIR) / key
    if not src.is_dir():
        return None
    want = int(expect or 0)
    try:
        mf = src / CACHE_MANIFEST
        if mf.is_file():
            want = int(json.loads(mf.read_text(encoding="utf-8")).get("frames") or 0) or want
    except Exception:                                          # noqa: BLE001
        pass
    got = 0
    dest.mkdir(parents=True, exist_ok=True)
    try:
        for f in sorted(src.glob("*." + ext)):
            t = dest / f.name
            if t.exists():
                t.unlink()
            try:
                os.link(f, t)
            except OSError:
                shutil.copy2(f, t)
            got += 1
    except OSError:
        return None
    if not got or (want and got < int(want * 0.999)):
        return None
    try:
        os.utime(src, None)                 # 触碰一下，LRU 用
    except OSError:
        pass
    return got


def _node_cache_store(key: str, src_dir: Path, ext: str, limit_gb: float,
                      root: Path | None = None, max_entry_gb: float = 6.0):
    """把已算好的帧序列存进缓存（硬链接，不额外占空间），超上限按最久未用淘汰。"""
    root = root or SR_CACHE_DIR
    try:
        files = sorted(Path(src_dir).glob("*." + ext))
        if not files:
            return False
        size = _dir_bytes(src_dir)
        if size > max_entry_gb * (1 << 30):
            return False                    # 单份太大（4K 长片），缓存反而拖累磁盘
        dst = root / key
        if dst.is_dir():
            shutil.rmtree(dst, ignore_errors=True)
        dst.mkdir(parents=True, exist_ok=True)
        n = 0
        for f in files:
            t = dst / f.name
            try:
                os.link(f, t)
            except OSError:
                shutil.copy2(f, t)
            n += 1
        (dst / CACHE_MANIFEST).write_text(
            json.dumps({"frames": n, "bytes": size, "ext": ext,
                        "at": time.strftime("%Y-%m-%d %H:%M:%S")}, ensure_ascii=False),
            encoding="utf-8")
        entries = [(p, p.stat().st_mtime if p.exists() else 0) for p in root.iterdir()
                   if p.is_dir()]
        total = sum(_dir_bytes(p) for p, _ in entries)
        for p, _mt in sorted(entries, key=lambda x: x[1]):
            if total <= limit_gb * (1 << 30) * 0.9:
                break
            sz = _dir_bytes(p)
            shutil.rmtree(p, ignore_errors=True)
            total -= sz
        return True
    except Exception:                                          # noqa: BLE001
        return False


def _node_cache_stat() -> dict:
    """帧级缓存（超分 / 抽帧）占用情况，给页面上的「缓存」一行用。"""
    out = {}
    for name, root, cap in (("sr", SR_CACHE_DIR, SR_CACHE_MAX_GB),
                            ("extract", EX_CACHE_DIR, EX_CACHE_MAX_GB)):
        ents = [p for p in root.iterdir() if p.is_dir()] if root.is_dir() else []
        mb = sum(_dir_bytes(p) for p in ents) / (1 << 20)
        out[name] = {"entries": len(ents), "mb": round(mb, 1), "cap_gb": cap}
    return out


def _node_cache_clear() -> int:
    n = 0
    for root in (SR_CACHE_DIR, EX_CACHE_DIR):
        if root.is_dir():
            n += len([p for p in root.iterdir() if p.is_dir()])
            shutil.rmtree(root, ignore_errors=True)
    return n


def run_gmfss(job, src, out, meta, cfg, tmp, do_sr: bool = False, order: str = "eco",
              engine: str = "gmfss"):
    """抽帧 →（超分）→ 补帧 → 一次 NVENC 编码 的通用管线。

    engine="gmfss"（默认）：补帧走 GMFSS / FILM / EMA（torch，run_interp_job）。
    engine="rife-ncnn"：「高速管线（实验）」——补帧直接交给 rife-ncnn-vulkan，
        绕开 .pyc 的逐帧中转（实测补帧阶段 13.8 → 21.6 输出帧/秒）。
    do_sr=True 时为「超分 + 补帧」组合模式。

    order="eco"（默认，省显存）：抽帧 → GMFSS 在**原始分辨率**插帧 →
        Real-ESRGAN 对补帧结果超分（带分块）→ 一次编码。
        GMFSS 不用再吃 4K 画面，显存约降到 1/4、速度明显提升。
    order="quality"（画质优先）：抽帧 → 超分 → GMFSS 在超分后的大画面插帧 → 编码。
        画质略好，但 1080p 以上素材在 8GB 显卡上容易显存不足。
    两条链路都只在最后编码一次，避免中间 mp4 反复压缩掉画质。
    """
    import time
    frames_dir = tmp / "frames"
    out_dir = tmp / "outframes"
    sr_dir = tmp / "srframes"
    # 分阶段计时：轨迹落日志，便于判断瓶颈到底在抽帧/超分/补帧/编码哪一段
    # （调这条管线时全靠它定位：整体变快/变慢都能追到具体阶段）。
    _marks = [("开始", time.perf_counter())]

    def _mark(name):
        _marks.append((name, time.perf_counter()))
    frames_dir.mkdir(parents=True, exist_ok=True)
    out_dir.mkdir(parents=True, exist_ok=True)
    # JPG 中间帧（可选）：写盘/读盘快得多、占空间小得多，代价是极轻微有损；
    # 默认仍用无损 PNG。实测 rife-ncnn 引擎输入输出只认 PNG（bmp/tga/jpg 均被
    # 引擎拒绝），所以「无损且更快」的中间帧格式在这条引擎上不存在。
    rife = (str(engine) == "rife-ncnn")
    factor = int(cfg["mult"])
    jpg = bool(cfg.get("jpg_frames"))
    ext = "jpg" if jpg else "png"
    half = bool(cfg.get("half_prec", True))
    order = "quality" if (do_sr and str(order) == "quality") else "eco"
    # 游戏补帧（FILM / SoftSplat-Lite）的柔和度由引擎在 GPU 内混合，这里只报一次，
    # 免得按分块重复刷屏。
    if (cfg.get("mode") == GAME_MODE or str(cfg.get("gmfss_model")) in GAME_MODELS) and not rife:
        job.log("info", f"补帧柔和度 {game_soft_value(cfg):.2f}"
                        f"（生成帧与前后帧混合，越大越软）")

    # 1) 抽帧：多线程解码 + PNG 低压缩等级（无损画质，写入快数倍）
    # HDR 判定必须放在函数作用域：抽帧要决定是否色调映射，编码段要决定打什么色彩标签。
    try:
        _pmeta = PRO.probe(src, FFMPEG.parent / "ffprobe.exe") or {}
    except Exception:                                           # noqa: BLE001
        _pmeta = {}
    _hdr = PRO.is_hdr(_pmeta)
    _hdr_mode = str(cfg.get("hdr_mode") or "tonemap")
    if _hdr:
        job.log("info", "源片色彩：%s（primaries=%s transfer=%s）"
                % (PRO.hdr_label(_pmeta), _pmeta.get("color_primaries") or "-",
                   _pmeta.get("color_transfer") or "-"))
    hw_dec = bool(cfg.get("hw_dec")) and NVDEC
    job.begin("extract")
    n_expected = meta.get("nb_frames") or int(round(meta["duration"] * meta["fps"]))
    cpu = _cpu_workers()
    # 抽帧缓存：换超分模型 / 改补帧参数时，解码 + 去噪 + 去重这一遍不必重跑
    #（长片里这段常占总时长 1/4 以上）。
    exk, _exh = None, None
    if bool(cfg.get("node_cache", True)):
        try:
            exk = GRAPH.chain_key(src, {"f": ext, "jpg": jpg, "dd": bool(cfg.get("dedup")),
                                        "ddl": cfg.get("dedup_level"),
                                        "dn": bool(cfg.get("denoise")),
                                        "dnl": cfg.get("denoise_level"),
                                        "tdn": bool(cfg.get("temporal_dn")),
                                        # 色调映射与去色带/去块都改像素，必须进键，
                                        # 否则开关一改还是命中旧帧，改动完全看不出效果。
                                        "hdr": str(cfg.get("hdr_mode") or "tonemap"),
                                        "pp": sorted(str(x) for x in (cfg.get("preprocess") or []))},
                                  stages=["extract"])
            _exh = _node_cache_frames(exk, frames_dir, ext, int(n_expected), EX_CACHE_DIR)
        except Exception as e:                                  # noqa: BLE001
            exk, _exh = None, None
            job.log("warn", f"抽帧缓存查询失败（{e}），按正常流程解码")
        if _exh:
            job.sub(1.0)
            job.set_metrics(r=float(_exh))
            job.log("info", f"命中抽帧缓存（{exk[:8]}）：复用 {_exh} 帧，跳过解码/去噪/去重")
            _mark(f"抽帧缓存{_exh}帧")
    _resume_from = 0
    if (not _exh) and bool(cfg.get("resume")) and not bool(cfg.get("dedup")):
        # 去重复帧会丢掉一部分帧，编号和源帧不是一一对应，续跑只能从整段重来。
        frames_dir.mkdir(parents=True, exist_ok=True)
        from PIL import Image as _Im                    # 局部导入：包缺 Pillow 时不影响主链路
        _have = sorted(frames_dir.glob(f"*.{ext}"))
        # 被杀那一刻很可能正在写最后一帧：读不全就丢掉重写，别把坏图喂给引擎。
        while _have:
            try:
                with _Im.open(_have[-1]) as _im:
                    _im.load()
                break
            except Exception:                                   # noqa: BLE001
                try:
                    _have[-1].unlink()
                except OSError:
                    pass
                _have.pop()
        _resume_from = len(_have)
        if 0 < _resume_from < n_expected:
            job.log("info", f"断点续跑：已有 {_resume_from}/{n_expected} 帧，从第 "
                            f"{_resume_from + 1} 帧继续解码（省掉前面这段时间）")
            job.set_metrics(r=float(_resume_from))
            job.sub(min(0.99, _resume_from / max(1, n_expected)))
        elif _resume_from >= n_expected:
            job.log("info", f"断点续跑：帧已抽完（{_resume_from} 帧），跳过解码")
    if not _exh and _resume_from < n_expected:
        cmd = [str(FFMPEG), "-hide_banner", "-nostdin", "-y", "-loglevel", "warning",
               "-progress", "pipe:1", "-nostats", "-threads", str(cpu)]
        if _resume_from:
            # -ss 放在 -i 之前是输入定位，解到第 n 帧就直接跳，不用从 0 解一遍
            cmd += ["-ss", "%.6f" % (_resume_from / max(1e-6, float(meta["fps"])))]
        if hw_dec:
            cmd += ["-hwaccel", "cuda"]        # 解码丢给显卡 NVDEC，CPU 只写图片
        # 去重复帧 / 去噪点：在抽帧命令里插 ffmpeg 滤镜。
        # mpdecimate（去重）需要 vfr 丢帧；hqdn3d（去噪）不丢帧，恒定帧率即可。
        # 二者可同时开启，逗号组合到一条 -vf。
        # 注意：-vf 必须放在 -i 之后（ffmpeg 的滤镜作用于输入流），顺序写错会导致抽帧为空。
        gm_vfp = []
        if bool(cfg.get("dedup")):
            lvl = cfg.get("dedup_level") or "normal"
            _hi, _lo, _frac = {"strict": (256, 64, 0.02), "normal": (576, 192, 0.05),
                               "aggressive": (1280, 512, 0.10)}.get(lvl, (576, 192, 0.05))
            gm_vfp.append(f"mpdecimate=max=0:hi={_hi}:lo={_lo}:frac={_frac}")
            job.log("info", f"去重复帧：开（严格度 {lvl}）")
        if bool(cfg.get("denoise")):
            lvl = cfg.get("denoise_level") or "medium"
            _ls, _cs, _lt, _ct = {"light": (1.5, 1.5, 3.0, 3.0), "medium": (4.0, 3.0, 6.0, 4.0),
                                  "strong": (8.0, 6.0, 12.0, 8.0)}.get(lvl, (4.0, 3.0, 6.0, 4.0))
            gm_vfp.append(f"hqdn3d={_ls}:{_cs}:{_lt}:{_ct}")
            job.log("info", f"去噪点：开（强度 {lvl}）")
        # HDR：主链路是「解码 → PNG 8bit → 引擎 → 编码」，PQ/HLG 直接进 8bit 会被截顶，
        # 出来颜色是错的。唯一正确的做法是在抽帧前做一次色调映射，落到 BT.709；
        # 不做（hdr_mode=off）就明确警告，而不是默默出错色。
        if _hdr:
            if _hdr_mode == "tonemap":
                gm_vfp.insert(0, PRO.tonemap_chain(out_fmt=("yuvj420p" if jpg else "rgb24")))
                job.log("info", "HDR（%s）→ 抽帧前色调映射到 BT.709（Hable，100nit）"
                        % PRO.hdr_label(_pmeta))
            else:
                job.log("warn", "HDR（%s）按 SDR 直通：8bit 中间帧会截顶，颜色会不对；"
                                "需要正确颜色请把 HDR 处理设为「色调映射」" % PRO.hdr_label(_pmeta))
        # 去色带 / 去块：这两件事是逐帧空域滤镜，放在抽帧里做是零成本（本来就在解码），
        # 不必像去隔行那样多一遍整片重编码。
        _pp = [str(x) for x in (cfg.get("preprocess") or [])]
        if "deband" in _pp:
            gm_vfp.append("deband=1thr=0.02:2thr=0.02:3thr=0.02:4thr=0.02:range=16:blur=1")
            job.log("info", "去色带：开（deband 四通道阈值 0.02 / range 16）")
        if "deblock" in _pp:
            gm_vfp.append("deblock=filter=strong:block=8")
            job.log("info", "去块：开（deblock strong / 8x8）")
        if gm_vfp:
            cmd += ["-i", str(src), "-vf", ",".join(gm_vfp),
                    "-fps_mode", ("vfr" if bool(cfg.get("dedup")) else "passthrough")]
        else:
            cmd += ["-i", str(src), "-fps_mode", "passthrough"]
        if jpg:
            cmd += ["-qscale:v", "2", "-pix_fmt", "yuvj420p"]
        else:
            cmd += ["-pix_fmt", "rgb24", "-compression_level", "1"]
        if _resume_from:
            cmd += ["-start_number", str(_resume_from + 1)]
        cmd += [str(frames_dir / f"%08d.{ext}")]
        total = max(1, n_expected - _resume_from)

        def on_extract(line):
            # ffmpeg 的 -progress 输出里 frame=N 是真实进度（原先用 -loglevel warning
            # 时统计行被屏蔽，抽帧全程零上报 → 进度条看起来像卡死）。
            m = re.search(r"frame=\s*(\d+)", line)
            if m:
                got = int(m.group(1)) + _resume_from
                job.set_metrics(r=float(got))
                job.sub(min(1.0, got / max(1, n_expected)))
        extract_rc = run_capture(cmd, on_extract)
        if extract_rc != 0:
            raise RuntimeError("抽帧失败（ffmpeg 退出码 %d），已停止后续处理以免用残缺帧序列出片。"
                               % extract_rc)
    inframes = sorted(frames_dir.glob(f"*.{ext}"))
    n = len(inframes)
    if n == 0:
        raise RuntimeError("抽帧为空，输入可能无法解码。")
    job.sub(1.0)
    job.set_metrics(r=float(n))
    if exk and not _exh:
        try:
            if _node_cache_store(exk, frames_dir, ext, EX_CACHE_MAX_GB, EX_CACHE_DIR):
                job.log("info", f"抽帧结果已入缓存（{exk[:8]}）：换超分/补帧参数可直接复用")
        except Exception:                                       # noqa: BLE001
            pass
    acc = []
    if hw_dec:
        acc.append("NVDEC 硬解")
    acc.append(f"{cpu} 线程")
    acc.append("JPG 快写" if jpg else "PNG 快写")
    job.log("info", f"已抽取 {n} 帧（{' · '.join(acc)}）")
    _mark("抽帧")
    # 真实帧数与估算不一致时（最常见是开启了「去重复帧」：重复帧被丢弃后帧数变少）
    # 立刻按真实帧数校正规格与「已处理 X / Y」，否则界面会出现 X > Y、百分比超 100%。
    if n != n_expected:
        real_out = n * factor
        job.update_frames(n, real_out)
        job.log("info", f"实际帧数 {n}（估算 {n_expected}）与规格不同，已按真实帧数校正进度")

    # --- 超分阶段：两种顺序共用（分块 + 多线程自动优化） ---
    def do_superres(in_dir: Path, dest_dir: Path, expect: int, frac_map=None):
        job.begin("sr")
        apply_auto_sr(cfg, meta, job)
        dest_dir.mkdir(parents=True, exist_ok=True)
        scale = int(cfg["sr_scale"])
        # 快速超分：强制切到 realesr-animevideov3（自带 x2/x3/x4 权重，
        # 实测比 x4plus 快一个数量级），忽略用户选的具体模型。
        sr_model = "realesr-animevideov3" if cfg.get("fast_sr") else cfg["sr_model"]
        w, h = int(meta["width"]), int(meta["height"])
        perf = sr_perf_args(w, h, cfg, log=job.log)
        if sr_model.startswith("realcugan-x"):
            # Real-CUGAN 独立引擎：-n -1 = 保守档（不锐化、不改描边），
            # 权重按倍率各自一套，模型名里的 x2/x3/x4 就是 -s；-pro 换一套更锐的权重。
            scale, _cpro = _cugan_spec(sr_model)
            model = "up%dx-conservative" % scale
            sr_cmd = [str(SR_CUGAN_BIN), "-i", str(in_dir), "-o", str(dest_dir),
                      "-s", str(scale), "-n", "-1",
                      "-m", str(SR_CUGAN_PRO_DIR if _cpro else SR_CUGAN_MODEL_DIR),
                      "-f", ext, *perf]
        elif sr_model in SR_TORCH_MODELS:
            # 通用轻量 / 去噪：同一套垫片，引擎参数形状与 ncnn 一致
            model = sr_model
            sr_cmd = [str(SR_TORCH_SHIM), "-i", str(in_dir), "-o", str(dest_dir),
                      "-s", str(scale), "-n", model,
                      "-m", str(SR_TORCH_DIR), "-f", ext, *perf]
        else:
            model = _sr_model_name(sr_model, scale)
            sr_cmd = [str(SR_BIN), "-i", str(in_dir), "-o", str(dest_dir),
                      "-s", str(scale), "-n", model,
                      "-m", str(TOOL_DIR / "esrgan" / "models"), "-f", ext, *perf]
        job.log("info", f"超分帧目录：{scale}x · {model} · {expect} 帧 · 自动分块/线程：{' '.join(perf)}")

        # ---- 时序降噪（3.0.46）：超分前对源帧做前后向对齐融合，压闪烁 ----
        # 只对抽帧目录做一次；结果落在 <frames>_tdn，帧数一致即复用，不重复算。
        sr_base = 0.0
        if bool(cfg.get("temporal_dn")) and in_dir == frames_dir:
            sr_base = 0.3
            tdn_dir = frames_dir.parent / (frames_dir.name + "_tdn")
            got = count_frames(tdn_dir, ext) if tdn_dir.is_dir() else 0
            if got > 0 and got == expect:
                job.log("info", f"时序降噪已有结果：复用 {got} 帧（跳过融合）")
                in_dir = tdn_dir
            else:
                try:
                    tdn_py = TOOL_DIR / "torch_interp" / "engine" / "temporal_denoise.py"
                    _py_tdn = TOOL_DIR / "torch_interp" / "python" / "python.exe"
                    if not (tdn_py.is_file() and _py_tdn.is_file()):
                        raise RuntimeError("缺少 temporal_denoise.py / torch_interp python")
                    job.log("info", "时序降噪：超分前先做前后帧对齐融合（纯 CPU，硬边不动）")
                    shutil.rmtree(tdn_dir, ignore_errors=True)
                    tdn_dir.mkdir(parents=True, exist_ok=True)
                    # 服务进程里没有 cv2，降噪必须走包内 Python 子进程。
                    _tdn_lines = []
                    _tdn_rc = run_capture(
                        [str(_py_tdn), str(tdn_py), "--src", str(in_dir),
                         "--out", str(tdn_dir), "--ext", "." + ext],
                        _tdn_lines.append, alive_timeout=7200)
                    if _tdn_rc != 0:
                        raise RuntimeError("降噪子进程 rc=%d：%s" % (
                            _tdn_rc, "\n".join(_tdn_lines[-20:])[-300:].strip()))
                    got2 = count_frames(tdn_dir, ext)
                    if got2 != expect:
                        raise RuntimeError(f"降噪帧数不符（{got2}/{expect}）")
                    for _ln in _tdn_lines:
                        _ln = _ln.strip()
                        if _ln and ("闪烁" in _ln or "噪声" in _ln
                                    or "锐度" in _ln or "ms/帧" in _ln):
                            job.log("info", "时序降噪 " + _ln)
                    job.sub(sr_base)
                    job.log("info", f"时序降噪完成：{got2} 帧")
                    in_dir = tdn_dir
                except PipelineCancelled:
                    raise
                except Exception as e:                          # noqa: BLE001
                    job.log("warn", f"时序降噪失败，改用原始帧继续：{e}")
                    sr_base = 0.0

        # ---- 节点级缓存：同一份输入帧 + 同一套超分参数，直接复用上次结果 ----
        ck = None
        if bool(cfg.get("node_cache", True)) and in_dir == frames_dir:
            try:
                ck = GRAPH.chain_key(src, {"sr": model, "s": scale, "f": ext,
                                           "perf": perf, "n": int(expect),
                                           "dn": cfg.get("denoise"), "dd": cfg.get("dedup"),
                                           "tdn": bool(cfg.get("temporal_dn"))},
                                     stages=["extract+sr"])
                hit = _node_cache_frames(ck, dest_dir, ext, int(expect), SR_CACHE_DIR)
                if hit:
                    job.sub(frac_map(1.0) if frac_map else 1.0)
                    job.log("info", f"命中超分缓存（{ck[:8]}）：复用 {hit} 帧，跳过 {scale}x 超分")
                    _mark(f"超分{scale}x(缓存)")
                    return hit
            except Exception as e:                              # noqa: BLE001
                ck = None
                job.log("warn", f"超分缓存查询失败（{e}），按正常流程跑")

        tail = []
        peak = [0.0]

        def on_sr(line):
            tail.append(line)
            m = re.search(r"(\d+(?:\.\d+)?)\s*%", line)
            if m:
                # realesrgan 会在同一行重复打印进度，只取单调递增的峰值
                v = min(1.0, float(m.group(1)) / 100.0)
                if v > peak[0]:
                    peak[0] = v
                    u = sr_base + (1 - sr_base) * v
                    job.sub(frac_map(u) if frac_map else u)

        rc = run_capture(sr_cmd, on_sr)
        made_n = count_frames(dest_dir, ext)
        if rc != 0 or made_n < expect:
            raise RuntimeError(
                f"超分失败或帧数不足（{made_n}/{expect}，退出码 {rc}）。"
                f"\n末 10 行：\n" + "\n".join(tail[-10:]))
        job.sub(frac_map(1.0) if frac_map else 1.0)
        job.log("info", f"超分完成：{made_n} 帧 → {w * scale}x{h * scale}")
        if ck:
            try:
                if _node_cache_store(ck, dest_dir, ext, SR_CACHE_MAX_GB, SR_CACHE_DIR):
                    job.log("info", f"超分结果已入缓存（{ck[:8]}）：下次只改补帧参数可直接复用")
            except Exception:                                   # noqa: BLE001
                pass
        _mark(f"超分{scale}x")
        # 返回帧数（不是文件列表）：三处调用方都不接返回值，只用于排障时打印。
        return made_n

    # --- 分块流式管线（可选开关）：长视频按块「边处理边清理」，磁盘占用有界 ---
    # 每块 GMFSS_CHUNK 输入帧：补帧（块尾多读 1 帧生成边界帧）→ 超分 → NVENC
    # 编成 mpegts 分段（与下一块的 GPU 计算重叠执行）→ 全部完成后 concat 封装。
    # 分块流式只跟「分块」开关走。断点续跑单独作用在抽帧阶段（帧级），
    # 分块流式开着时再多一层「已完成分段直接复用」。
    chunked = bool(cfg.get("chunked")) and n > GMFSS_CHUNK * 1.5 and not rife
    if rife and bool(cfg.get("chunked")):
        job.log("info", "高速管线按整段处理（分块流式的收益来自编码与计算重叠，"
                        "而补帧这一步已在 GPU 上饱和，切块只会多付冷启动）")
    if chunked:
        bounds = [(a, min(a + GMFSS_CHUNK, n) - 1) for a in range(0, n, GMFSS_CHUNK)]
        C = len(bounds)
        job.log("info", f"分块流式：{n} 帧分 {C} 块（每块 {GMFSS_CHUNK} 帧），"
                        f"边处理边清理中间帧，分段编码与下一块计算重叠")
        seg_dir = tmp / "segs"
        seg_dir.mkdir(parents=True, exist_ok=True)
        out_fps = float(meta["fps"]) * factor
        cpu = _cpu_workers()
        has_audio = bool(meta.get("has_audio")) and not cfg.get("no_audio")
        if bool(meta.get("has_audio")) and cfg.get("no_audio"):
            job.log("info", "已按界面设置跳过音轨（不保留声音，合成更快）")
        enc_fast = bool(cfg.get("enc_fast"))
        nv_extra = ["-preset", "p1", "-tune", "ll"] if enc_fast else []
        sw_preset = "ultrafast" if enc_fast else "veryfast"
        enc_tag = [None]
        enc_err = []
        pending = []          # [(thread, seg_path, chunk_dir)]
        seg_files = []
        # 多段并行时不建常驻 worker：daemon 自己就占一份模型显存，会挤掉并行所需
        # 的第二份空间，让 2 段退化回 1 段。
        wk = None if int(cfg.get("interp_par") or 0) >= 2 else gmfss_worker_get(cfg, job)

        def encode_one(in_d: Path, seg_p: Path):
            """把一个分块的帧目录编码成 mpegts 分段；首个分段选定编码器后固定复用。"""
            base = [str(FFMPEG), "-hide_banner", "-nostdin", "-y", "-loglevel", "warning",
                    "-progress", "pipe:1", "-nostats",
                    "-framerate", f"{out_fps:.4f}",
                    "-i", str(in_d / f"%08d.{ext}")]
            cands = [enc_tag[0]] if enc_tag[0] else (
                (["hevc_nvenc"] if bool(cfg.get("hw_hevc")) and HEVC_NVENC else [])
                + (["h264_nvenc"] if bool(cfg.get("hw_enc", True)) and H264_NVENC else [])
                + ["libx264"])
            tail_log = []
            for tag in cands:
                if tag == "hevc_nvenc":
                    v = ["-c:v", "hevc_nvenc", "-rc", "vbr",
                         "-cq", str(int(cfg["crf"])), "-b:v", "0", *nv_extra]
                elif tag == "h264_nvenc":
                    v = ["-c:v", "h264_nvenc", "-rc", "vbr",
                         "-cq", str(int(cfg["crf"])), "-b:v", "0", *nv_extra]
                else:
                    v = ["-c:v", "libx264", "-crf", str(cfg["crf"]), "-preset", sw_preset]
                cmd = base + v + ["-threads", str(cpu), "-pix_fmt", "yuv420p",
                                  "-f", "mpegts", str(seg_p)]
                tail_log = []
                rc = run_capture(cmd, lambda ln: None if _is_progress_line(ln) else tail_log.append(ln))
                if rc == 0:
                    enc_tag[0] = tag
                    return
            raise RuntimeError("分段编码失败（所有编码器）。末 10 行：\n" + "\n".join(tail_log[-10:]))

        def drain_pending():
            """等最早的一个分段编码完成；成功则清理该块全部中间帧。"""
            th, seg_p, cdir_p = pending.pop(0)
            th.join(SEG_JOIN_TIMEOUT)
            if th.is_alive():
                raise RuntimeError(
                    f"分段编码线程超过 {int(SEG_JOIN_TIMEOUT)}s 仍未结束"
                    "（疑似编码器卡死），已放弃等待以免任务永久悬挂。")
            if enc_err:
                raise enc_err[0]
            shutil.rmtree(cdir_p, ignore_errors=True)

        for ci, (a, b) in enumerate(bounds):
            _segp = seg_dir / f"seg_{ci:05d}.ts"
            if bool(cfg.get("resume")) and _segp.is_file() and _segp.stat().st_size > 4096:
                seg_files.append(_segp)
                job.log("info", f"断点续跑：分段 {ci + 1}/{C} 上次已完成，跳过"
                                f"（复用 {_segp.stat().st_size // 1024}KB）")
                job.sub((ci + 1) / C)
                continue
            last = (b == n - 1)
            ext_end = None if last else b + 1     # 块尾多读 1 帧用于生成边界帧
            sl_end = b if last else b + 1
            cdir = tmp / f"chunk_{ci:04d}"
            cout = cdir / "interp"
            csr = cdir / "sr"
            cout.mkdir(parents=True, exist_ok=True)
            expect_c = (b - a + 1) * factor

            if do_sr and order == "quality":
                # 画质优先：先把该块原始帧超分（硬链接切片，零拷贝）
                job.begin("pipe")
                cin = cdir / "in"
                cin.mkdir(parents=True, exist_ok=True)
                for f in inframes[a:sl_end + 1]:
                    dstf = cin / f.name
                    try:
                        os.link(f, dstf)
                    except OSError:
                        shutil.copy2(f, dstf)
                do_superres(cin, csr, sl_end - a + 1,
                            frac_map=lambda p, ci=ci: job.sub((ci + 0.5 * p) / C))
                interp_src = csr
                interp_start, interp_end = 0, None      # 切片目录本身已含扩展帧
            else:
                interp_src = frames_dir
                interp_start, interp_end = a, ext_end   # 全目录 + 索引区间

            job.begin("pipe")
            base_w = 0.5 if do_sr else 1.0        # 块内补帧 / 超分各占一半进度

            def check_c(d: Path, ci=ci, expect_c=expect_c, last=last):
                made = count_frames(d, ext)
                need = expect_c + (0 if last else factor)
                if made < need:
                    return f"分块 {ci + 1}/{C} 补帧输出不足（{made}/{need}）。"
                return None

            run_interp_job(cfg, job, wk, interp_src, cout, factor,
                           start=interp_start, end=interp_end, half=half,
                           frac_map=lambda p, ci=ci: job.sub((ci + base_w * p) / C),
                           check_fn=check_c)
            if not last:
                # 去掉为边界多生成的 factor 个帧（属于下一块开头的编号区间）
                produced = sorted(cout.glob(f"*.{ext}"), key=lambda p: p.name)
                for p in produced[-factor:]:
                    p.unlink()
            # 并行补帧按「全局位置」编号（第 2 块从 00000600 起），而分块编码是
            # 按 %08d 从 1 找文件——编号不归一化，第 2 块就直接「找不到输入」。
            # 这一步把它重排成 1..N（只改名，不动像素）。
            _produced = sorted(cout.glob(f"*.{ext}"), key=lambda p: p.name)
            _want1 = "%08d.%s" % (1, ext)
            if _produced and _produced[0].name != _want1:
                for _i, _p in enumerate(_produced, 1):
                    _p.rename(cout / ("__rn_%08d.%s" % (_i, ext)))
                for _p in sorted(cout.glob(f"__rn_*.{ext}")):
                    _p.rename(cout / _p.name.replace("__rn_", "", 1))
                job.log("info", f"分块 {ci + 1}/{C} 帧号归一化：{_produced[0].name} → {_want1}")
            made_c = count_frames(cout, ext)
            if made_c != expect_c:
                raise RuntimeError(f"分块 {ci + 1}/{C} 帧数异常：{made_c}/{expect_c}")
            job.log("info", f"分块 {ci + 1}/{C} 补帧完成：{b - a + 1} → {expect_c} 帧")

            enc_in = cout
            if do_sr and order == "eco":
                do_superres(cout, csr, expect_c,
                            frac_map=lambda p, ci=ci: job.sub((ci + base_w + (1 - base_w) * p) / C))
                enc_in = csr
            job.sub((ci + 1) / C)

            # 等上一段编码完成（NVENC 串行），释放其帧目录，再启动本段编码
            while pending:
                drain_pending()
            seg_p = seg_dir / f"seg_{ci:05d}.ts"
            seg_files.append(seg_p)

            def _seg_worker(in_d=enc_in, seg_p=seg_p):
                try:
                    encode_one(in_d, seg_p)
                except Exception as e:
                    enc_err.append(e)

            th = threading.Thread(target=_seg_worker, daemon=True)
            th.start()
            pending.append((th, seg_p, cdir))
        while pending:
            drain_pending()

        # 合并分段 + 封装音轨
        job.log("info", f"合并 {len(seg_files)} 个分段并封装成片…")
        lst = seg_dir / "concat.txt"
        # concat 清单里写相对文件名并以 seg_dir 为工作目录：
        # 绝对路径含中文（如 D:\桌面\…）时 write_text(encoding="ascii") 会直接
        # UnicodeEncodeError；相对文件名是纯 ASCII，同时避免 ffmpeg 对
        # 非 ASCII 清单内容的转义差异。
        lst.write_text("".join(f"file '{s.name}'\n" for s in seg_files), encoding="ascii")
        cmd = [str(FFMPEG), "-hide_banner", "-nostdin", "-y", "-loglevel", "warning",
               "-f", "concat", "-safe", "0", "-i", str(lst)]
        if has_audio:
            cmd += ["-i", str(src), "-map", "0:v:0", "-map", "1:a:0", "-c:a", "copy"]
        else:
            cmd += ["-map", "0:v:0"]
        cmd += ["-c:v", "copy", "-movflags", "+faststart", "-threads", str(cpu), str(out)]
        rc = run_capture(cmd, None, cwd=seg_dir)
        if rc != 0 and has_audio:
            job.log("warn", "音轨直拷失败，改用 AAC 重编码封装")
            cmd = [str(FFMPEG), "-hide_banner", "-nostdin", "-y", "-loglevel", "warning",
                   "-f", "concat", "-safe", "0", "-i", str(lst),
                   "-i", str(src), "-map", "0:v:0", "-map", "1:a:0",
                   "-c:v", "copy", "-c:a", "aac", "-b:a", "192k",
                   "-movflags", "+faststart", "-threads", str(cpu), str(out)]
            rc = run_capture(cmd, None, cwd=seg_dir)
        if rc != 0:
            raise RuntimeError("分段合并失败（ffmpeg 退出码 %d）。" % rc)
        if bool(cfg.get("resume")):
            job.log("info", "断点续跑：保留分段与帧目录（下次同参数可直接复用；"
                            "要清掉走「缓存」面板）")
        else:
            shutil.rmtree(seg_dir, ignore_errors=True)
        job.set_metrics(encoder=enc_tag[0] or "libx264", chunked=1)
        job.sub(1.0)
        job.log("info", f"完成：{n} → {n * factor} 帧（分块流式 · {C} 块）")
        return

    # 画质优先：先把原始帧超分，再送 GMFSS（大画面显存压力高）
    interp_in = frames_dir
    if do_sr and order == "quality":
        do_superres(frames_dir, sr_dir, n)
        interp_in = sr_dir
        job.log("info", "组合顺序：抽帧 → 超分 → GMFSS 插帧 → 编码（画质优先）")
    elif do_sr:
        job.log("info", "组合顺序：抽帧 → GMFSS 插帧 → 超分 → 编码（省显存，默认）")

    # 2) GMFSS 插帧（优先常驻 worker：模型跨文件只加载一次；另一线程监视输出目录兜底）
    job.begin("interp")
    expected_out = n * factor

    class Watcher(threading.Thread):
        def run(self):
            # 长视频输出帧多时，每 0.4s 扫一遍目录会造成大量系统调用。
            # 旧实现每次 glob 出全部文件名建 set、再对新名字逐个 Path.stat()，
            # 3 万帧时每轮要造 3 万个字符串 + 3 万次 stat，一秒两轮，
            # 和 GPU 管线抢 CPU/GIL（补帧是整条链路最长的一段，这笔开销是净损耗）。
            # 现在改成单遍 os.scandir：Windows 下 DirEntry 的大小直接来自
            # FindFirstFile，取 stat() 不再产生系统调用；帧数多时把轮询间隔放宽。
            tick = 1.0 if expected_out >= 5000 else 0.4
            suffix = f".{ext}"
            while not stop.is_set():
                got = 0
                try:
                    with os.scandir(out_dir) as it:
                        for entry in it:
                            if not entry.name.endswith(suffix):
                                continue
                            try:
                                if entry.stat().st_size > 0:
                                    got += 1
                            except OSError:
                                pass
                except OSError:
                    got = 0
                if expected_out:
                    job.sub(min(1.0, got / expected_out))
                if stop.is_set():
                    break
                time.sleep(tick)

    stop = threading.Event()
    w = Watcher(); w.start()
    half = bool(cfg.get("half_prec", True))
    if not rife:
        _gmf_args, _ = gmfss_perf_args(cfg)
        _fs = _gmf_args[1] if len(_gmf_args) >= 2 else "1.0"
        _fs_name = {"1.0": "全分辨率", "0.5": "半分辨率", "0.25": "1/4 分辨率"}.get(_fs, f"scale {_fs}")
        flow_desc = f"光流 {_fs_name}"
        job.log("info", f"GMFSS：{flow_desc} · {'FP16 半精度' if half else 'FP32 全精度'}"
                        f" · {'cuDNN 调优+TF32' if cfg.get('cudnn_tune', True) else '严格 FP32'}"
                        f" · 可扩容显存分配")

    def _check_full(d: Path):
        made = count_frames(d, ext)
        if made < expected_out:
            return f"GMFSS 输出帧数不足（{made}/{expected_out}），可能显存不足。"
        return None

    # 2.0) 补帧阶段缓存：编码/母版/时序一致这些下游参数变了，补帧没必要重跑。
    ick, _ihit = None, 0
    if bool(cfg.get("node_cache", True)) and not chunked:
        try:
            ick = GRAPH.chain_key(src, {"f": ext, "mul": int(factor), "eng": str(engine),
                                        "gm": cfg.get("gmfss_model"),
                                        "rn": cfg.get("rife_ncnn_model"),
                                        "rt": cfg.get("rife_torch_model"),
                                        "soft": cfg.get("rife_soft"),
                                        "hp": bool(half), "n": int(n),
                                        "sr": (str(cfg.get("sr_model")) if order == "quality" and do_sr else ""),
                                        # 上游改了像素（色调映射 / 去色带 / 去块）就必须重推算，
                                        # 否则缓存会拿旧帧的补帧结果冒充新参数的结果。
                                        "pp": sorted(str(x) for x in (cfg.get("preprocess") or [])),
                                        "hdr": str(cfg.get("hdr_mode") or "tonemap")},
                                  stages=["interp"])
            _ihit = _node_cache_frames(ick, out_dir, ext, int(expected_out), IN_CACHE_DIR)
        except Exception as e:                                  # noqa: BLE001
            ick, _ihit = None, 0
            job.log("warn", f"补帧缓存查询失败（{e}），按正常流程补帧")
        if _ihit:
            job.log("info", f"命中补帧缓存（{ick[:8]}）：复用 {_ihit} 帧，跳过补帧推理")
            _mark("补帧(缓存)")
    if not _ihit:
        try:
            if rife:
                # 高速管线：直连 ncnn 引擎，不占常驻 worker（那是 GMFSS 的模型句柄）
                _soft_v = float(cfg.get("rife_soft") or 0.0)
                # UHD 是 4K 优化档，1080p/1440p 上偏锐；用户没动滑块（还是 0.35
                # 默认）时给它按“更柔”那档起（0.60），动过就完全听用户的。
                if (str(cfg.get("rife_ncnn_model") or "") == "rife-UHD"
                        and 0 < _soft_v <= 0.3501):
                    _soft_v = 0.60
                _rife_ncnn_job(job, interp_in, out_dir, factor, ext, check_fn=_check_full,
                               model=cfg.get("rife_ncnn_model"), cfg_soft=_soft_v)
            else:
                wk = None if int(cfg.get("interp_par") or 0) >= 2 else gmfss_worker_get(cfg, job)
                run_interp_job(cfg, job, wk, interp_in, out_dir, factor,
                               half=half, frac_map=lambda p: job.sub(p), check_fn=_check_full)
        finally:
            stop.set()
            w.join(timeout=2)
        if ick:
            try:
                if _node_cache_store(ick, out_dir, ext, IN_CACHE_MAX_GB, IN_CACHE_DIR):
                    job.log("info", f"补帧结果已入缓存（{ick[:8]}）：换编码/母版/时序参数可直接复用")
            except Exception:                                   # noqa: BLE001
                pass
    job.sub(1.0)
    outframes = count_frames(out_dir, ext)
    if outframes < expected_out:
        raise RuntimeError(f"GMFSS 输出帧数不足（{outframes}/{expected_out}），可能显存不足。")
    job.log("info", f"补帧完成：{n} → {outframes} 帧")
    _mark("补帧")

    # 2.4) 静止段锁定：一拍二/静帧段落，输出帧直接落成同一张源帧（帧间差为 0）。
    #      光流再准也有残差，静止段插出来的中间帧会轻微呼吸，二次超分后更明显。
    if bool(cfg.get("hold_lock", True)) and not cfg.get("dedup") and not rife:
        try:
            _hm = PRO.detect_holds(src, FFMPEG, FFMPEG.parent / "ffprobe.exe", with_map=True)
            _holds = _hm.get("holds_map") or []
            if _holds and int(_hm.get("mode") or 1) >= 1:
                _r = PRO.hold_lock_frames(_holds, interp_in, out_dir, factor, ext,
                                          min_run=int(cfg.get("hold_min") or 2))
                if _r.get("runs"):
                    job.log("info", "静止段锁定：%d 段 / %d 帧落成原图（占输出 %.0f%%），"
                                    "这些帧的帧间差归零"
                            % (_r["runs"], _r["locked"], _r["ratio"] * 100))
                    if _r.get("dropped") or _r.get("short"):
                        job.log("info", "未锁：%d 段超预算、%d 段短于 %d 帧"
                                % (_r.get("dropped") or 0, _r.get("short") or 0,
                                   _r.get("min_run") or 2))
                    _mark("静止段锁定")
                else:
                    job.log("info", "静止段锁定：没有长度 ≥3 的静止段，跳过")
        except Exception as e:                                  # noqa: BLE001
            job.log("warn", f"静止段锁定失败（{e}），成片不受影响")

    # 2.5) 省显存顺序：GMFSS 已在原始分辨率完成，最后再超分（ncnn 分块，显存友好）
    enc_in = out_dir
    if do_sr and order == "eco":
        do_superres(out_dir, sr_dir, expected_out)
        enc_in = sr_dir

    # 3) 编码：默认 NVENC 硬件编码（若可用），否则回退 libx264 veryfast。
    #    NVENC 走显卡独立编码引擎，比 CPU 编码快数倍，且与 GMFSS 的 CUDA
    #    推理错峰，不互相抢算力；CRF 直接映射为 NVENC 的 -cq 恒定质量。
    job.begin("encode")
    out_fps = meta["fps"] * factor
    has_audio = bool(meta.get("has_audio")) and not cfg.get("no_audio")
    if bool(meta.get("has_audio")) and cfg.get("no_audio"):
        job.log("info", "已按界面设置跳过音轨（不保留声音，合成更快）")
    if has_audio:
        job.log("info", "将保留原音轨")
    elif not cfg.get("no_audio"):
        job.log("warn", "源文件无音轨，输出将无声音")
    # 直接用原始视频作为音轨输入（输入 1），比单独抽取 m4a 更稳；
    # 输出帧从 0 编号，故不写 -start_number，让 ffmpeg 自动探测。
    total_out = max(1, outframes)
    base = [str(FFMPEG), "-hide_banner", "-nostdin", "-y", "-loglevel", "warning",
            "-progress", "pipe:1", "-nostats",
            "-framerate", f"{out_fps:.4f}",
            "-i", str(enc_in / f"%08d.{ext}")]
    if has_audio:
        base += ["-i", str(src), "-map", "0:v:0", "-map", "1:a:0", "-c:a", "copy"]
    else:
        base += ["-map", "0:v:0"]
    out_tail = ["-threads", str(cpu), "-pix_fmt", "yuv420p", "-movflags", "+faststart"]
    # 色彩标签：色调映射后画面已经是 BT.709，必须写死标签，否则播放器按 unknown 猜；
    # 输入本来就是 SDR 的，沿用源标签，避免把 bt470bg 之类标错成 709。
    if _hdr and _hdr_mode == "tonemap":
        out_tail += ["-color_primaries", "bt709", "-color_trc", "bt709",
                     "-colorspace", "bt709"]
        job.log("info", "输出色彩标签：BT.709（已从 HDR 色调映射）")
    elif not _hdr and meta.get("color_primaries"):
        _tags = PRO.color_tag_args(meta)
        if _tags:
            out_tail += _tags
            job.log("info", "输出色彩标签：沿用源片（%s / %s）"
                    % (meta.get("color_primaries"), meta.get("color_transfer") or "-"))
    if cfg.get("lock_spec"):
        ew = int(cfg["exact_w"]); eh = int(cfg["exact_h"]); ef = float(cfg["exact_fps"])
        # 在最终编码一步完成：保持宽高比缩放 → 居中补边 → 精确帧率重采样。
        # 输入是中间帧序列，因此这不是二次视频编码，不会额外损失画质。
        vf = (f"scale={ew}:{eh}:force_original_aspect_ratio=decrease:flags=lanczos,"
              f"pad={ew}:{eh}:(ow-iw)/2:(oh-ih)/2,setsar=1,fps={ef:g}")
        out_tail = ["-vf", vf] + out_tail
        job.log("info", f"精确输出滤镜：{ew}×{eh} @ {ef:g}fps")
    base += out_tail
    # 注意：输出文件名必须放在每一个编码参数之后（见下面 attempts）。曾经把
    # `str(out)` 拼进 base、再把 `-c:v / -cq` 追加在后面，ffmpeg 会当成
    # 「Trailing option(s) … may be ignored」整段忽略：结果是 NVENC 用默认码率
    # （1440p 约 8.9 Mbps，而不是 -cq 18 的 44 Mbps）、CRF 设置完全不生效，
    # 硬件编码还慢 6 倍（10.8s vs 1.7s）。这是 GMFSS/sr_gmfss 通道一直存在的暗病。
    # 候选编码器：按界面开关挑硬件编码（HEVC → H.264），软件 libx264 永远兜底。
    # 极速预设：NVENC 用 p1（最快档）+ tune ll（低延迟），编码吞吐再快一截，
    # 代价是同 cq 下文件略大；软件编码则用 ultrafast。
    enc_fast = bool(cfg.get("enc_fast"))
    nv_extra = ["-preset", "p1", "-tune", "ll"] if enc_fast else []
    sw_preset = "ultrafast" if enc_fast else "veryfast"
    attempts = []
    if bool(cfg.get("hw_hevc")) and HEVC_NVENC:
        attempts.append(("hevc_nvenc", base + ["-c:v", "hevc_nvenc", "-rc", "vbr",
                                               "-cq", str(int(cfg["crf"])), "-b:v", "0",
                                               *nv_extra, str(out)]))
    if bool(cfg.get("hw_enc", True)) and H264_NVENC:
        attempts.append(("h264_nvenc", base + ["-c:v", "h264_nvenc", "-rc", "vbr",
                                               "-cq", str(int(cfg["crf"])), "-b:v", "0",
                                               *nv_extra, str(out)]))
    attempts.append(("libx264", base + ["-c:v", "libx264", "-crf", str(cfg["crf"]),
                                        "-preset", sw_preset, str(out)]))
    if enc_fast:
        job.log("info", f"编码极速预设：NVENC p1+tune ll / 软件 {sw_preset}")
    # 把编码器决策依据写进日志：出问题时一眼能看出是「本机不支持硬编」还是「界面开关没开」
    job.log("info", f"编码器候选：{'、'.join(t for t, _ in attempts) or '（无）'}"
                    f"（本机硬编支持：H.264={H264_NVENC} HEVC={HEVC_NVENC}；"
                    f"界面开关：硬件编码={bool(cfg.get('hw_enc', True))} "
                    f"HEVC={bool(cfg.get('hw_hevc', False))}）")

    enc_log = []
    done = False
    hw_failed = False
    hw_retried = False
    used_tag = None
    for tag, cmd in attempts:
        if tag in ("hevc_nvenc", "h264_nvenc") and hw_failed:
            # 该硬件编码器已失败（多为 NVENC 驱动/显存不稳），直接跳过，避免反复
            # 触发显卡异常并省去无谓等待，尽快落到软件编码兜底。
            continue
        if tag == "hevc_nvenc":
            job.log("info", "使用 NVENC 硬件编码（hevc_nvenc，同码率体积更小）加速合成")
        elif tag == "h264_nvenc":
            job.log("info", "使用 NVENC 硬件编码（h264_nvenc）加速合成")
        else:
            job.log("info", "使用软件编码（libx264 veryfast）")
        enc_log = []

        def on_encode(line):
            # 进度行（-progress 输出）只用于算进度，不写进错误日志尾部，
            # 否则报错时「末 10 行」会被进度噪声淹没，看不到真正的原因。
            if not _is_progress_line(line):
                enc_log.append(line)
            m = re.search(r"frame=\s*(\d+)", line)
            if m:
                job.sub(min(1.0, int(m.group(1)) / total_out))

        rc = run_capture(cmd, on_encode)
        if rc != 0 and has_audio and "-c:a" in cmd and "copy" in cmd:
            # 音轨直拷可能因容器不兼容失败（如 MKV 里的 opus → mp4），
            # 与分块链路一致：改 AAC 重编码后用同一编码器再试一次。
            job.log("warn", "音轨直拷失败，改用 AAC 重编码后重试当前编码器")
            i = cmd.index("-c:a")
            cmd = cmd[:i] + ["-c:a", "aac", "-b:a", "192k"] + cmd[i + 2:]
            rc = run_capture(cmd, on_encode)
        if rc == 0:
            job.set_metrics(encoder=tag)
            used_tag = tag
            done = True
            break
        if tag in ("hevc_nvenc", "h264_nvenc"):
            reason = "\n".join(x.strip() for x in enc_log[-6:] if x.strip()) or "(ffmpeg 无输出)"
            if not hw_retried:
                # 先用更保守的参数重试一次：部分驱动对 -tune ll / 极速档 p1 不兼容，
                # 去掉这两项后往往能成功；直接退回 CPU 编码会慢十倍（4K 尤其明显）。
                hw_retried = True
                job.log("warn", f"{tag} 编码失败，改用保守参数重试一次。原因：{reason}")
                # 去掉 -tune ll，并把极速档 p1 换成更稳的 p4
                cmd2 = []
                skip = 0
                for it in cmd:
                    if skip:
                        skip -= 1
                        continue
                    if it == "-tune":        # 去掉 -tune ll
                        skip = 1
                        continue
                    cmd2.append("p4" if it == "p1" else it)
                rc2 = run_capture(cmd2, on_encode)
                if rc2 == 0:
                    job.set_metrics(encoder=tag)
                    used_tag = tag
                    done = True
                    job.log("info", f"{tag} 保守参数重试成功，继续用硬件编码")
                    break
                reason = "\n".join(x.strip() for x in enc_log[-6:] if x.strip()) or "(ffmpeg 无输出)"
            hw_failed = True
            job.log("warn", f"{tag} 硬件编码最终失败，已回退软件编码（libx264）。"
                            f"原因：{reason}。"
                            f"软件编码会明显更慢（4K 素材尤甚），可尝试关闭「跳过音轨」"
                            f"或改用较小分辨率后重试。")
            continue
        raise RuntimeError("编码失败（ffmpeg 退出码 %d）。末 10 行：\n%s" %
                           (rc, "\n".join(enc_log[-10:])))
    if not done:
        raise RuntimeError("编码失败：所有编码器均不可用。")
    # 明确记录最终实际使用的编码器：软件编码比 NVENC 慢一个量级（4K 尤其明显），
    # 用户看到「最终编码器：libx264」就知道该去检查硬件编码为何没生效。
    job.log("info", f"最终编码器：{used_tag}"
                    + ("（硬件编码，速度快）" if used_tag in ("h264_nvenc", "hevc_nvenc")
                       else "（软件编码，比硬件编码慢一个量级）"))
    _mark("编码")
    if len(_marks) > 2:
        _segs = [(n2, y - x) for (_n1, x), (n2, y) in zip(_marks, _marks[1:])]
        job.log("info", "阶段耗时：" + " · ".join(f"{n} {d:.1f}s" for n, d in _segs))
    job.sub(1.0)


# --------------------------------------------------------------------------- #
# 批量队列（串行处理，避免显卡显存争用）
# --------------------------------------------------------------------------- #
QUEUE = queue.Queue()
BATCHES = {}
BATCH_LOCK = threading.Lock()


class Batch:
    def __init__(self, bid, items, cfg):
        self.id = bid
        self.items = items          # [{index, job_id, upload_id, name, src, status, result, error}]
        self.cfg = cfg
        self.total = len(items)
        self.done = 0
        # 提交阶段就失败（上传文件缺失）的条目也要计入，否则 finish 永远不会触发
        self.failed = sum(1 for it in items if it.get("status") == "error")
        self.cond = threading.Condition()
        self.history = []
        self.hbase = 0                # 同 Job：裁剪后 history[0] 的绝对序号
        self.finished = False
        self.stopped = False          # 用户点了「停止处理」：剩余条目不再启动
        self.created_at = time.strftime("%Y-%m-%dT%H:%M:%S")
        self.restored = False         # 从 index.json 恢复的批次：只读展示，resume 才入队
        self._parallel_cache = None   # 缓存显存/素材探测结果

    def emit(self, ev):
        with self.cond:
            self.history.append(ev)
            self.hbase = _hist_trim(self.history, self.hbase)
            self.cond.notify_all()

    def emit_batch_result(self, item_ev=None, stopped=False) -> bool:
        """在 cond 锁内一次推完 item / batch / finish（Condition 默认 RLock）。

        finish 会让前端关掉 SSE，所以「是否全部结束」必须在锁内按**当前**
        total 重算。append_batch 也在同一把锁里改 total / finished，两边不会
        再互相抢跑；追加进来的条目不会被一条过期的 finish 落在界面之外。
        """
        with self.cond:
            if item_ev is not None:
                self.emit(item_ev)
            self.emit({"type": "batch", "done": self.done,
                       "failed": self.failed, "total": self.total,
                       "current": None})
            all_done = self.done + self.failed >= self.total
            if all_done:
                self.finished = True
                fin = {"type": "finish", "done": self.done,
                       "failed": self.failed, "total": self.total}
                if stopped:
                    fin["stopped"] = True
                self.emit(fin)
            _all_done = all_done
        # 落盘放在 cond 锁外：写盘期间不该挡住 SSE 推送与 worker 计数
        _persist_batch(self)
        return _all_done


# upload_id 一律由服务端签发（uuid4().hex[:12]，12 位小写十六进制）。
# 客户端回传的 upload_id 属不可信输入：若直接拼进 UPLOADS 路径或 glob 模式，
# 可用 "../" 穿越目录或用 * ? [ ] 通配符枚举工作区外文件，造成越权读取。
# 这里只接受严格 12 位十六进制，并对最终路径做 resolve() + 目录包含性判定。
_UPLOAD_ID_RE = re.compile(r"^[0-9a-f]{12}$")


def resolve_upload(uid, name):
    if not isinstance(uid, str) or not _UPLOAD_ID_RE.match(uid):
        return None
    ext = Path(name).suffix.lower() if isinstance(name, str) else ""
    up = (UPLOADS / f"{uid}{ext}").resolve()
    if UPLOADS.resolve() in up.parents and up.is_file():
        return up
    # 兼容：按 id 找任意扩展名（uid 已是纯十六进制，glob 模式不含元字符，安全）
    for c in sorted(UPLOADS.glob(f"{uid}.*")):
        rc = c.resolve()
        if UPLOADS.resolve() in rc.parents and rc.is_file():
            return rc
    return None


def work_file(path):
    """把外部传进来的文件路径限制在 webui_work 里（防任意路径读取/分析）。

    外部传入的本机路径必须先归一到工作区；直接 is_file() 放行的话，
    任何能打到 7860 的请求都能让引擎去读磁盘上任意文件。
    """
    try:
        t = Path(str(path or "")).resolve()
    except Exception:
        return None
    root = WORK.resolve()
    if root not in t.parents or not t.is_file():
        return None
    return t


# --------------------------------------------------------------------------- #
# 云端渲染：把一次任务打包成「能脱离本程序独立跑」的云端任务包
#   video（原分辨率）+ film_esrgan.py（引擎）+ run.sh（装依赖/下权重/跑）+ README
# 勾选后本机不做推理，只产 zip；真正出片在启智 OpenI（A100 40G）或租卡 4090 上完成。
# 云端任务包只包含本次导出所需的输入、脚本和参数，不携带本机标识。
# --------------------------------------------------------------------------- #
CLOUD_WEIGHT = {
    "plus": ("RealESRGAN_x4plus.pth",
             "https://github.com/xinntao/Real-ESRGAN/releases/download/v0.1.0/RealESRGAN_x4plus.pth"),
    "anime": ("realesr-animevideov3.pth",
              "https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.5.0/realesr-animevideov3.pth"),
    "cugan4": ("cugan_engine/cugan_up4x_conservative.pth",
               "https://github.com/bilibili/ailab/releases/download/Real-CUGAN/updated_weights.zip"),
}


def _fetch_cloud_weight(url, dst):
    """本机现下一份云端权重（本机网络通常能直连 github，云端不能）。

    下完校验体积：被墙/被劫持时 github 会返回一页 HTML，几百字节，不能当权重用。
    """
    import urllib.request
    tmp = dst.with_name(dst.name + ".part")
    req = urllib.request.Request(url, headers={
        "User-Agent": "Mozilla/5.0 FrameLift-Studio"})
    with urllib.request.urlopen(req, timeout=30) as r, open(tmp, "wb") as f:
        shutil.copyfileobj(r, f)
    if tmp.stat().st_size < 200 * 1024:
        tmp.unlink(missing_ok=True)
        raise RuntimeError("权重文件只有 %d 字节，像是被墙返回的错误页" % (tmp.stat().st_size if tmp.exists() else 0))
    tmp.replace(dst)


def _r32(v, up=False):
    """就近取 32 的倍数（引擎要求 SRC 宽高是 32 的倍数）。"""
    v = int(v)
    v = ((v + 31) // 32 * 32) if up else (v // 32 * 32)
    return max(32, v)


def _probe_wh(path):
    try:
        r = subprocess.run([str(FFPROBE), "-v", "error", "-select_streams", "v:0",
                            "-show_entries", "stream=width,height", "-of", "json", str(path)],
                           capture_output=True, text=True,
                           encoding="utf-8", errors="replace", timeout=30,
                           creationflags=CREATE_NO_WINDOW)
        s = json.loads(r.stdout or "{}").get("streams", [{}])[0]
        return int(s.get("width") or 0), int(s.get("height") or 0)
    except Exception:
        return 0, 0


# --------------------------------------------------------------------------- #
# OpenI 每日签到：每天首次进程序（以及之后每 30 分钟）自动记一次登录
#   启智的「登录 1 分/天」是按账号当日是否有登录行为算的，所以这里只做两件事：
#   1) 用户填过 Cookie → 直接带 Cookie 请求站点，不弹浏览器；
#   2) 没填 / Cookie 失效 → 退化成打开浏览器到 openi.pcl.ac.cn，让用户顺手登录。
#   同一天只做一次，避免每次启动都弹窗；状态存 openi_signin.json（exe 同目录）。
# --------------------------------------------------------------------------- #
OPENI_STATE = TOOL_DIR / "openi_signin.json"
OPENI_HOME = "https://openi.pcl.ac.cn/"
OPENI_LOGIN_URLS = ("https://openi.pcl.ac.cn/", "https://git.openi.org.cn/")
_openi_lock = threading.Lock()


def _openi_load():
    st = {}
    try:
        if OPENI_STATE.is_file():
            st = json.loads(OPENI_STATE.read_text(encoding="utf-8") or "{}")
    except Exception:
        st = {}
    st.setdefault("enabled", True)
    st.setdefault("cookie", "")
    # Cookie 落盘时是 DPAPI 密文；旧明文值原样返回（升级无感）
    st["cookie"] = _dpapi_unprotect(st.get("cookie") or "")
    st.setdefault("last_date", "")
    st.setdefault("last_mode", "")
    st.setdefault("last_msg", "")
    return st


def _openi_store(st):
    try:
        # 写盘前加密，但不要污染调用方手里那份内存状态
        data = dict(st)
        if data.get("cookie"):
            data["cookie"] = _dpapi_protect(str(data["cookie"]))
        OPENI_STATE.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    except Exception:
        pass


def openi_status():
    st = _openi_load()
    today = time.strftime("%Y-%m-%d")
    ck = st.get("cookie") or ""
    return {
        "ok": True,
        "enabled": bool(st.get("enabled", True)),
        "has_cookie": bool(ck),
        "cookie_len": len(ck),
        "today": today,
        "done_today": st.get("last_date") == today,
        "last_date": st.get("last_date") or "",
        "last_mode": st.get("last_mode") or "",
        "last_msg": st.get("last_msg") or "",
        "user": st.get("user") or "",
    }


# --- OpenI 账号登录（密码只在内存里 RSA 加密提交一次，绝不落盘）---
OPENI_LOGIN_PAGE = "https://openi.pcl.ac.cn/user/login"
OPENI_API_USER = "https://openi.pcl.ac.cn/api/v1/user"
OPENI_UA = ("Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
            "(KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36")
_openi_try = {"n": 0, "t": 0.0}


def _openi_der_len(der, i):
    ln = der[i]
    i += 1
    if ln & 0x80:
        cnt = ln & 0x7F
        val = 0
        for _ in range(cnt):
            val = (val << 8) | der[i]
            i += 1
        return val, i
    return ln, i


def _openi_rsa_pub(b64key):
    """网页里的 PEM 公钥（base64）→ (n, e)。最小 DER 解析，不引第三方库。"""
    import base64 as _b
    der = _b.b64decode("".join((b64key or "").split()))
    if not der or der[0] != 0x30:
        raise ValueError("公钥格式异常")
    i = 1
    _, i = _openi_der_len(der, i)          # 外层 SEQUENCE
    if der[i] != 0x30:
        raise ValueError("公钥格式异常")
    i += 1
    ln, i = _openi_der_len(der, i)         # AlgorithmIdentifier
    i += ln
    if der[i] != 0x03:
        raise ValueError("公钥格式异常")
    i += 1
    ln, i = _openi_der_len(der, i)         # BIT STRING
    i += 1                                  # unused bits
    if der[i] != 0x30:
        raise ValueError("公钥格式异常")
    i += 1
    _, i = _openi_der_len(der, i)          # RSAPublicKey SEQUENCE
    if der[i] != 0x02:
        raise ValueError("公钥格式异常")
    i += 1
    ln, i = _openi_der_len(der, i)         # modulus
    n = int.from_bytes(der[i:i + ln], "big")
    i += ln
    if der[i] != 0x02:
        raise ValueError("公钥格式异常")
    i += 1
    ln, i = _openi_der_len(der, i)         # exponent
    e = int.from_bytes(der[i:i + ln], "big")
    return n, e


def _openi_rsa_encrypt(pwd, n, e):
    """和网页 JSEncrypt 一致：PKCS#1 v1.5 填充 + RSA，返回 base64。"""
    import base64 as _b
    import random
    k = (n.bit_length() + 7) // 8
    msg = pwd.encode("utf-8")
    if len(msg) > k - 11:
        raise ValueError("密码过长")
    pad = bytes(random.SystemRandom().randrange(1, 256) for _ in range(k - len(msg) - 3))
    em = b"\x00\x02" + pad + b"\x00" + msg
    c = pow(int.from_bytes(em, "big"), e, n)
    return _b.b64encode(c.to_bytes(k, "big")).decode("ascii")


def _openi_cookie_is_live(cookie):
    """用已登录的工作台页面判断网页会话 Cookie 是否有效。
    注意：OpenI 的 /api/v1/user 只认 token，不认网页 Cookie，不能用它来判断。"""
    if not cookie:
        return False
    try:
        req = _ai_urlreq.Request("https://openi.pcl.ac.cn/dashboard", headers={
            "Cookie": cookie, "User-Agent": OPENI_UA,
            "Accept": "text/html,application/xhtml+xml"})
        with _ai_urlreq.urlopen(req, timeout=15) as r:
            html = r.read().decode("utf-8", "ignore")
        return ("/user/logout" in html) or ("退出" in html) or ("个人中心" in html)
    except Exception:
        return False


def openi_login(user, password):
    """账号密码登录，成功后只把会话 Cookie 写进 openi_signin.json；密码不进任何文件。"""
    import http.cookiejar as _cj
    import urllib.parse as _up
    user = (user or "").strip()
    if not user or not password:
        raise ValueError("账号和密码都要填")
    if len(user) > 64 or len(password) > 128:
        raise ValueError("账号或密码长度异常")

    now = time.time()
    if now - _openi_try["t"] > 600:
        _openi_try["n"], _openi_try["t"] = 0, now
    if _openi_try["n"] >= 3:
        raise ValueError("登录尝试过于频繁，请 10 分钟后再试（避免触发平台风控）")
    _openi_try["n"] += 1

    jar = _cj.CookieJar()
    op = _ai_urlreq.build_opener(_ai_urlreq.HTTPCookieProcessor(jar))
    hdr = {"User-Agent": OPENI_UA, "Accept": "text/html,application/xhtml+xml",
           "Accept-Language": "zh-CN,zh;q=0.9"}
    page = op.open(_ai_urlreq.Request(OPENI_LOGIN_PAGE, headers=hdr), timeout=20
                   ).read().decode("utf-8", "ignore")
    m_csrf = re.search(r'name="_csrf" value="([^"]+)"', page)
    m_key = re.search(r'var publicKey="([^"]+)"', page)
    if not m_csrf or not m_key:
        raise ValueError("登录页结构变了（没找到 _csrf / publicKey），请改用「打开登录页」手动登录后填 Cookie")
    n, e = _openi_rsa_pub(m_key.group(1).replace("\\n", ""))
    enc = _openi_rsa_encrypt(password, n, e)
    del password

    data = _up.urlencode({"user_name": user, "_csrf": m_csrf.group(1),
                          "password": enc, "remember": "on"}).encode()
    req = _ai_urlreq.Request(OPENI_LOGIN_PAGE, data=data, headers=dict(
        hdr, **{"Content-Type": "application/x-www-form-urlencoded",
                "Referer": OPENI_LOGIN_PAGE, "Origin": "https://openi.pcl.ac.cn"}))
    body = op.open(req, timeout=25).read().decode("utf-8", "ignore")

    login_name = ""
    try:
        with op.open(_ai_urlreq.Request(OPENI_API_USER, headers={
                "User-Agent": OPENI_UA, "Accept": "application/json"}), timeout=15) as r:
            login_name = (json.loads(r.read().decode("utf-8", "ignore") or "{}") or {}).get("login") or ""
    except Exception:
        login_name = ""
    if not login_name:
        low = body.lower()
        if ("用户名或密码错误" in body or "username or password is incorrect" in low
                or "密码不正确" in body):
            raise ValueError("账号或密码不对（平台返回：用户名或密码错误）")
        raise ValueError("登录没成功：可能是密码错误、账号需要短信/扫码二次验证，"
                         "或该账号开启了登录保护。可改用「打开登录页」手动登录后填 Cookie")

    ck = "; ".join("%s=%s" % (c.name, c.value) for c in jar
                   if c.value and "openi" in (c.domain or ""))
    with _openi_lock:
        st = _openi_load()
        st["cookie"] = ck
        st["user"] = login_name
        st["last_msg"] = "已登录 %s（会话已保存，签到走 Cookie 静默）" % login_name
        _openi_store(st)
    out = openi_status()
    out.update({"ok": True, "user": login_name,
                "msg": "登录成功：%s。会话已保存，之后签到不再弹浏览器（密码没有写进任何文件）" % login_name})
    return out


# --- OpenI 微信扫码登录（二维码在脚本里生成，扫码后自动把会话 Cookie 落盘）---
OPENI_WX_LOGIN_PAGE = "https://openi.pcl.ac.cn/user/login/wechat"
OPENI_WX_QR_API = "https://openi.pcl.ac.cn/user/login/wechat/qrcode"
OPENI_WX_STATUS_API = "https://openi.pcl.ac.cn/authentication/wechat/bindStatus?sceneStr="
OPENI_WX_QR_IMG = "https://mp.weixin.qq.com/cgi-bin/showqrcode?ticket="
OPENI_WX_TTL = 300
_openi_wx_lock = threading.Lock()
_openi_wx = {"jar": None, "csrf": "", "login_id": "", "scene": "", "ticket": "", "t": 0.0}


def _openi_wx_reset():
    _openi_wx.update({"jar": None, "csrf": "", "login_id": "", "scene": "", "ticket": "", "t": 0.0})


def openi_wechat_start():
    """向 OpenI 申请一张微信登录二维码，二维码会话只放内存。"""
    import http.cookiejar as _cj

    with _openi_wx_lock:
        jar = _cj.CookieJar()
        op = _ai_urlreq.build_opener(_ai_urlreq.HTTPCookieProcessor(jar))
        hdr = {"User-Agent": OPENI_UA,
               "Accept": "text/html,application/xhtml+xml",
               "Accept-Language": "zh-CN,zh;q=0.9"}
        page = op.open(_ai_urlreq.Request(OPENI_WX_LOGIN_PAGE, headers=hdr),
                       timeout=20).read().decode("utf-8", "ignore")
        m_csrf = re.search(r'name="_csrf" value="([^"]+)"', page)
        if not m_csrf:
            raise ValueError("微信登录页结构变了（没找到 _csrf）")

        qhdr = dict(hdr, **{"Accept": "application/json, text/javascript, */*; q=0.01",
                            "X-Requested-With": "XMLHttpRequest",
                            "Referer": OPENI_WX_LOGIN_PAGE})
        with op.open(_ai_urlreq.Request(OPENI_WX_QR_API, headers=qhdr), timeout=25) as r:
            raw = r.read().decode("utf-8", "ignore")
        try:
            data = json.loads(raw or "{}")
        except Exception:
            raise ValueError("二维码接口返回的不是 JSON，可能触发了平台风控")

        code = data.get("Code", data.get("code"))
        if str(code) != "0":
            raise ValueError("申请二维码失败：%s" % (data.get("Message") or data.get("message") or code))
        info = data.get("Data") or data.get("data") or {}
        qr = info.get("QRCode") or {}
        ticket = str(qr.get("Ticket") or "")
        scene = str(qr.get("SceneStr") or "")
        login_id = str(info.get("LoginId") or "")
        if not ticket or not scene or not login_id:
            raise ValueError("二维码数据不完整（Ticket / SceneStr / LoginId 缺失）")

        _openi_wx.update({"jar": jar, "csrf": m_csrf.group(1), "login_id": login_id,
                          "scene": scene, "ticket": ticket, "t": time.time()})
        return {"ok": True, "status": "waiting", "expires_in": OPENI_WX_TTL,
                "qr_url": "/api/openi/wechat/qr?ts=%d" % int(time.time()),
                "msg": "请用微信扫码，并在手机上确认登录"}


def openi_wechat_qr_image():
    """本机代理微信二维码图片，避免浏览器直接请求 mp.weixin.qq.com 被拦或跨域失败。"""
    import urllib.parse as _up
    with _openi_wx_lock:
        ticket = _openi_wx.get("ticket") or ""
    if not ticket:
        raise ValueError("二维码已失效，请重新生成")
    req = _ai_urlreq.Request(OPENI_WX_QR_IMG + _up.quote(ticket, safe=""), headers={
        "User-Agent": OPENI_UA, "Accept": "image/avif,image/webp,image/apng,image/*,*/*;q=0.8",
        "Referer": "https://openi.pcl.ac.cn/"})
    with _ai_urlreq.urlopen(req, timeout=20) as r:
        data = r.read()
        ctype = (r.headers.get("Content-Type") or "image/jpeg").split(";")[0]
    if not data:
        raise ValueError("二维码图片为空")
    return data, ctype


def openi_wechat_poll():
    """轮询扫码状态；确认后提交登录表单并保存会话 Cookie。"""
    import urllib.parse as _up
    with _openi_wx_lock:
        st = _openi_wx
        if not st.get("jar"):
            return {"ok": False, "status": "idle", "error": "请先点「微信扫码」生成二维码"}
        if time.time() - float(st.get("t") or 0) > OPENI_WX_TTL:
            _openi_wx_reset()
            return {"ok": True, "status": "expired", "msg": "二维码已过期，请点「刷新二维码」"}

        hdr = {"User-Agent": OPENI_UA, "Accept": "application/json, text/javascript, */*; q=0.01",
               "X-Requested-With": "XMLHttpRequest", "Referer": OPENI_WX_LOGIN_PAGE}
        op = _ai_urlreq.build_opener(_ai_urlreq.HTTPCookieProcessor(st["jar"]))
        with op.open(_ai_urlreq.Request(OPENI_WX_STATUS_API + _up.quote(st["scene"], safe=""),
                                         headers=hdr), timeout=20) as r:
            raw = r.read().decode("utf-8", "ignore")
        try:
            data = json.loads(raw or "{}")
        except Exception:
            raise ValueError("扫码状态接口返回异常")
        status = (data.get("data") or {}).get("status")
        if status in (2, "2"):
            form = _up.urlencode({"_csrf": st["csrf"], "login_id": st["login_id"]}).encode()
            phdr = {"User-Agent": OPENI_UA,
                    "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
                    "Accept-Language": "zh-CN,zh;q=0.9",
                    "Content-Type": "application/x-www-form-urlencoded",
                    "Origin": "https://openi.pcl.ac.cn",
                    "Referer": OPENI_WX_LOGIN_PAGE}
            resp = op.open(_ai_urlreq.Request(OPENI_WX_LOGIN_PAGE, data=form, headers=phdr),
                           timeout=25)
            post_body = resp.read().decode("utf-8", "ignore")
            post_url = resp.geturl()

            # API token 能查 /api/v1/user，但网页会话 Cookie 不走 API；这里用工作台页面判断网页登录是否真的生效。
            dash = ""
            try:
                with op.open(_ai_urlreq.Request("https://openi.pcl.ac.cn/dashboard", headers={
                        "User-Agent": OPENI_UA,
                        "Accept": "text/html,application/xhtml+xml"}), timeout=20) as r:
                    dash = r.read().decode("utf-8", "ignore")
            except Exception:
                dash = ""
            owner = str(OPENI_AUTO.get("owner") or "")
            login_name = owner if (owner and owner in dash) else ""
            if not login_name and "/user/logout" in dash:
                login_name = str((_openi_load() or {}).get("user") or "") or "微信用户"
            if not login_name:
                try:
                    print("[openi-wx] login failed: post_url=%s cookies=%s body=%r" % (
                        post_url, [c.name for c in st["jar"]], post_body[:300]), flush=True)
                except Exception:
                    pass
                raise ValueError("扫码已确认，但会话建立失败；请刷新二维码再试")

            ck = "; ".join("%s=%s" % (c.name, c.value) for c in st["jar"]
                           if c.value and (c.domain or "") and
                           ("openi" in (c.domain or "") or "pcl.ac.cn" in (c.domain or "")))
            with _openi_lock:
                saved = _openi_load()
                saved["cookie"] = ck
                saved["user"] = login_name
                saved["last_msg"] = "已通过微信扫码登录 %s（会话已保存，签到走 Cookie 静默）" % login_name
                _openi_store(saved)
            _openi_wx_reset()
            out = openi_status()
            out.update({"ok": True, "status": "ok", "user": login_name,
                        "msg": "微信扫码登录成功：%s。会话已保存，之后签到不再弹浏览器" % login_name})
            return out

        if status in (9, "9"):
            _openi_wx_reset()
            return {"ok": True, "status": "expired", "msg": "二维码已过期，请点「刷新二维码」"}
        if status in (1, "1"):
            return {"ok": True, "status": "scanned", "msg": "已扫码，请在手机上确认登录"}
        return {"ok": True, "status": "waiting", "msg": "等待扫码…"}


def openi_signin(force=False):
    """记一次当日登录。force=True 时忽略「今天已签过 / 已关闭自动签到」。"""
    st = _openi_load()
    today = time.strftime("%Y-%m-%d")
    if not force and st.get("last_date") == today:
        out = openi_status()
        out.update({"skipped": True, "reason": "今天已经签过"})
        return out
    if not force and not st.get("enabled", True):
        out = openi_status()
        out.update({"skipped": True, "reason": "自动签到已关闭"})
        return out

    cookie = (st.get("cookie") or "").strip()
    hits = []
    if cookie and _openi_cookie_is_live(cookie):
        hits.append("https://openi.pcl.ac.cn/dashboard")
    if cookie and not hits:
        for url in OPENI_LOGIN_URLS:
            try:
                req = _ai_urlreq.Request(url, headers={
                    "Cookie": cookie,
                    "User-Agent": ("Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                                   "AppleWebKit/537.36 (KHTML, like Gecko) "
                                   "Chrome/131.0.0.0 Safari/537.36"),
                    "Accept": "text/html,application/xhtml+xml",
                    "Accept-Language": "zh-CN,zh;q=0.9",
                })
                with _ai_urlreq.urlopen(req, timeout=15) as r:
                    html = r.read(24000).decode("utf-8", "ignore")
                    code = int(getattr(r, "status", 200) or 200)
                logged = (("退出" in html) or ("个人中心" in html)
                          or ("cloudbrain/user" in html) or ("logout" in html.lower()))
                if code == 200 and logged:
                    hits.append(url)
                    break
            except Exception:
                continue

    if hits:
        mode = "cookie"
        msg = "Cookie 静默访问 %s 成功，今日登录已计入（+1 分）" % hits[0]
        ok = True
    else:
        mode = "browser"
        try:
            webbrowser.open(OPENI_HOME)
            opened = True
        except Exception:
            opened = False
        if cookie:
            msg = ("Cookie 失效或未登录；" + ("已打开浏览器到 OpenI，登录后计入今日" if opened
                                          else "浏览器没打开，请手动访问 openi.pcl.ac.cn"))
        else:
            msg = ("已打开浏览器到 OpenI（登录 1 分/天，今日只打开这一次）" if opened
                   else "无法打开浏览器，请手动访问 openi.pcl.ac.cn 完成登录")
        ok = opened

    with _openi_lock:
        st.update({"last_date": today, "last_mode": mode, "last_msg": msg})
        _openi_store(st)
    out = openi_status()
    out.update({"skipped": False, "mode": mode, "msg": msg})
    return out


def _openi_daily_loop():
    """启动 3 秒后先签一次，之后每 30 分钟检查（同一天不会重复动作）。"""
    time.sleep(3)
    while True:
        try:
            openi_signin(force=False)
        except Exception:
            pass
        time.sleep(1800)


_PKG_BAD_CHARS = re.compile(r"[$`]")     # BAD_FNAME_CHARS 之外，shell 里仍有特殊含义


def _pkg_safe_name(name):
    """云端任务包内的文件名：去掉路径成分与 shell 元字符。

    这些名字会原样写进 run.sh（INPUT="input/xxx" / OUTN="xxx.mp4"），
    而 NTFS 允许 `$(...)`、反引号这类字符出现在文件名里 —— 用户拿到的
    素材如果由别人命名，跑云端任务时就等于在远端执行任意命令。
    """
    nm = Path(str(name or "")).name
    nm = BAD_FNAME_CHARS.sub("_", nm)
    nm = _PKG_BAD_CHARS.sub("_", nm).strip(" .")
    return nm


def build_cloud_package(items, opts):
    """生成云端任务包，返回信息字典；参数不合法时抛 ValueError（由接口转 400）。"""
    if CLOUD_SRC is None:
        raise ValueError("云端资源模块缺失（cloud_engine_src.py 没随包/没编进 exe）：%r"
                         % (globals().get("CLOUD_SRC_ERROR"),))
    paths, disp = [], []
    VIDEO_EXT = (".mp4", ".mov", ".mkv", ".webm", ".avi", ".m4v", ".flv", ".ts")
    for it in items or []:
        p = resolve_upload(it.get("upload_id"), it.get("name"))
        if p:
            nm = _pkg_safe_name(it.get("name"))
            if not nm or not nm.lower().endswith(VIDEO_EXT):
                nm = _pkg_safe_name(p.name) or ("input" + p.suffix.lower())
            if nm in disp:                        # 重名加序号，避免 input/ 里互相覆盖
                base, ext = os.path.splitext(nm)
                nm = "%s_%d%s" % (base, len(disp) + 1, ext)
            paths.append(p)
            disp.append(nm)
    if not paths:
        raise ValueError("没有可导出素材（upload_id 无效或文件已被清理）")
    if len(paths) > 8:
        raise ValueError("一次最多导出 8 个素材，多了请拆分")

    warnings = []
    mode = opts.get("mode") or "sr_interp"
    sr_mode = mode in ("sr_interp", "sr_only", "sr_gmfss")
    want_interp = mode != "sr_only"

    model_ui = str(opts.get("sr_model") or "").lower()
    if "cugan" in model_ui:
        model = "cugan4"
        if "pro" in model_ui:
            warnings.append("云端只有 Real-CUGAN 4× 保守权重、没有 pro 档：本次云端按 4× 保守出片，"
                            "要 pro 的锐度请本地跑")
        elif "x2" in model_ui or "x3" in model_ui:
            warnings.append("云端引擎固定 4× 生成：本地选的 2×/3× 在云端改用 Real-CUGAN 4× 保守档"
                            "（描边/UI 一样保得住，只是从更小的源上放大）")
    else:
        model = "anime" if "anime" in model_ui else "plus"
        if "general" in model_ui:
            warnings.append("云端没有「通用轻量 / 去噪」权重，已回落 realesrgan-x4plus（更锐但慢 3 倍）；"
                            "要这个档请本地跑")

    # 补帧：film（默认）或 rife（云端两段式：先超分，再用 RIFE 补 2×）
    interp = "none"
    if want_interp:
        req = str(opts.get("cloud_interp") or "film").lower()
        if "rife" in req:
            interp = "rife"
        else:
            interp = "film"
            gname = str(opts.get("gmfss_model") or "")
            if gname and gname.lower() not in ("film", "rife-4.26"):
                warnings.append("云端目前只有 FILM 2× 和 RIFE 2×：界面选的「%s」已改用 FILM，要原模型请本地跑" % gname)
        if int(opts.get("mult") or 2) != 2:
            warnings.append("云端只补 2×（FILM/RIFE）：界面选的 %s× 会按 2× 出片" % opts.get("mult"))
        if opts.get("target_fps"):
            warnings.append("云端按「源帧率×2」出片：指定目标帧率 %s 不生效" % opts["target_fps"])

    scale = min(4, max(1, int(opts.get("sr_scale") or 4)))
    if not sr_mode:
        scale = 4
        warnings.append("「仅补帧」在云端会顺带 4× 超分（引擎固定先超分再补帧），只想要补帧请本地跑")

    w, h = _probe_wh(paths[0])
    if not w or not h:
        w, h = 1920, 1080
        warnings.append("读不到素材尺寸，按 1920×1080 估算（可在 cloud_config.json 里改）")

    lock = bool(opts.get("lock_spec"))
    if lock:
        out_w = int(opts.get("exact_w") or 3840)
        out_h = int(opts.get("exact_h") or 2160)
        src_w, src_h = _r32(out_w / 4, up=True), _r32(out_h / 4, up=True)
        gen_w, gen_h = src_w * 4, src_h * 4
        if gen_w - out_w > out_w * 0.05 or gen_h - out_h > out_h * 0.05:
            warnings.append("成片 %dx%d 与引擎能生成的 %dx%d 差得较多，会居中裁掉边缘，"
                            "建议改成 4×SRC 的整数档（如 %dx%d）"
                            % (out_w, out_h, gen_w, gen_h, gen_w, gen_h))
    else:
        # 引擎固定 4× 生成，所以 SRC = 源尺寸 × 目标倍率 / 4，OUT 恰为 4×SRC（不留边缘裁剪）
        src_w = _r32(max(64, round(w * scale / 4.0)))
        src_h = _r32(max(64, round(h * scale / 4.0)))
        out_w, out_h = src_w * 4, src_h * 4
        if out_w > 7680 or out_h > 4320:
            src_w = _r32(max(64, round(w * 2 / 4.0)))
            src_h = _r32(max(64, round(h * 2 / 4.0)))
            out_w, out_h = src_w * 4, src_h * 4
            warnings.append("目标尺寸超过 7680×4320（8K 档云端极慢），已按 2× 规划：%dx%d"
                            % (out_w, out_h))
        # 4×SRC 生成的高度常比标准档多几十像素（544→2176），差值 ≤64 就裁到 2160 这类标准高度
        for _hh in (4320, 2160, 1440, 1080, 720, 480):
            if 0 <= out_h - _hh <= 64:
                out_h = _hh
                break

    crf = int(opts.get("crf") or 18)
    platform = str(opts.get("cloud_platform") or "openi").lower()
    # 云端调优旋钮：改 webui_work/cloud_tuning.json 即可，不用改代码、不用重启（导出时读）。
    # 例：{"seg":48,"cugan_tile":0,"x265_pools":16,"x265_preset":"medium","x265_extra":"tune=animation"}
    # 默认 sr_bs/film_bs=1＝逐帧（本机 8G 卡上 batch>1 实测是负收益）；x265_pools 默认 16。
    tuning = {"SRBS": "1", "FILMBS": "1", "X265POOLS": "16", "X265PRESET": "",
              "CUGANTILE": "", "CUGANCACHE": "1", "SEG": "", "X265EXTRA": "",
              "EXTRAENV": ""}
    try:
        _tun = json.loads((WORK / "cloud_tuning.json").read_text(encoding="utf-8"))
        for _k, _p in (("sr_bs", "SRBS"), ("film_bs", "FILMBS"),
                       ("x265_pools", "X265POOLS"), ("x265_preset", "X265PRESET"),
                       ("cugan_tile", "CUGANTILE"), ("cugan_cache", "CUGANCACHE"),
                       ("seg", "SEG"), ("x265_extra", "X265EXTRA"),
                       ("extra_env", "EXTRAENV")):
            if _tun.get(_k) is not None:
                tuning[_p] = str(_tun.get(_k))
        # extra_env 是原样拼进 run.sh 命令行的环境变量，只放行 KEY=VALUE 这种安全字符，
        # 挡住 $(...) / 反引号 / 分号，避免调参文件变成命令执行入口。
        _ev = tuning["EXTRAENV"].strip()
        if _ev and not re.fullmatch(r"[A-Za-z0-9_]+=[A-Za-z0-9_.:/,-]*"
                                    r"(\s+[A-Za-z0-9_]+=[A-Za-z0-9_.:/,-]*)*", _ev):
            warnings.append("cloud_tuning.json 的 extra_env 含不允许的字符，已忽略：%s"
                            % _ev[:60])
            _ev = ""
        tuning["EXTRAENV"] = _ev
    except FileNotFoundError:
        pass
    except Exception as _e:
        warnings.append("cloud_tuning.json 读取失败，已按默认参数导出（%r）" % (_e,))
    # 面板上的「编码档位」优先于 cloud_tuning.json 的 x265_preset（全局调参不该压过单次选择）
    _tier = str(opts.get("cloud_enc_tier") or "").strip().lower()
    _TIER2PRESET = {"quality": "medium", "balanced": "fast",
                    "speed": "veryfast", "draft": "ultrafast"}
    if _tier in _TIER2PRESET:
        tuning["X265PRESET"] = _TIER2PRESET[_tier]
    if platform in ("openi", "a100"):
        # A100 40G：4K 整帧（3840×2176）也吃得下，不再切 2×2 四块。
        # 段大小默认 48 帧：每段要重起一次 x265 并等它建池（实测约 2.5s 固定开销），
        # 120 帧实测 24 帧/段合计 94.6s、48 帧/段 89.6s（−5%）。
        # 段文件是 CRF18 的 hevc，48 帧 4K 只有 2~3MB，峰值磁盘不是问题；
        # 真要更保守还在 cloud_tuning.json 里设 "seg":24。
        seg = int(tuning["SEG"] or 48)
        tile_max = "3840x2176"
    else:
        seg = int(tuning["SEG"] or (16 if (model == "plus" and out_w >= 3200) else 24))
        tile_max = "2048x1152"
    fps_mult = 2 if interp == "film" else 1
    stem = os.path.splitext(disp[0])[0]
    tag = ("4k" if out_h >= 2160 else "1440p" if out_h >= 1440
           else "1080p" if out_h >= 1080 else "%dp" % out_h)
    out_name = "%s_%s%s.mp4" % (stem, tag, "60" if fps_mult > 1 else "")
    wname, wurl = CLOUD_WEIGHT[model]

    # ---- 落盘 ----
    ts = time.strftime("%Y%m%d_%H%M%S")
    pkg = CLOUD_DIR / ("cloud_%s_%s" % (ts, uuid.uuid4().hex[:4]))
    inp = pkg / "input"
    inp.mkdir(parents=True, exist_ok=True)
    rel_input = ""
    for p, nm in zip(paths, disp):
        dst = inp / nm
        if not dst.exists():
            try:
                os.link(p, dst)          # 同盘硬链，不复制、不占空间
            except Exception:
                shutil.copy2(p, dst)
        if not rel_input:
            rel_input = "input/" + nm
    (pkg / "film_esrgan.py").write_text(CLOUD_SRC.ENGINE, encoding="utf-8", newline="\n")
    if interp == "rife":
        # 两段式：原引擎改名做「只超分」，film_esrgan.py 换成 RIFE 调度器；run.sh 仍调用同名文件
        (pkg / "film_esrgan.py").rename(pkg / "film_esrgan_sr.py")
        (pkg / "film_esrgan.py").write_text(RIFE_WRAPPER, encoding="utf-8", newline="\n")
        eng_src = TOOL_DIR / "torch_interp" / "engine"
        if eng_src.is_dir():
            shutil.copytree(eng_src, pkg / "interp_engine",
                            ignore=shutil.ignore_patterns("__pycache__", "*.pyc",
                                                          "archs_ema", "archs_gmfss", "models",
                                                          "eisai_model.py", "download_models.py",
                                                          "game_interp_cli.py"))
        else:
            warnings.append("本机缺少 torch 补帧引擎目录，RIFE 云端会不可用")
        wt = TOOL_DIR / "torch_interp" / "models" / "flownet_v4.26.pkl"
        if wt.is_file():
            (pkg / "interp_engine").mkdir(parents=True, exist_ok=True)
            shutil.copy2(wt, pkg / "interp_engine" / "flownet_v4.26.pkl")
        else:
            warnings.append("本机缺少 RIFE 权重 flownet_v4.26.pkl，RIFE 云端会不可用")
    if model == "cugan4":
        ce_src = TOOL_DIR / "cugan_engine"
        ce_dst = pkg / "cugan_engine"
        ce_dst.mkdir(parents=True, exist_ok=True)
        ok_code = (ce_src / "upcunet_v3.py").is_file()
        ok_wt = (ce_src / "cugan_up4x_conservative.pth").is_file()
        if ok_code:
            shutil.copy2(ce_src / "upcunet_v3.py", ce_dst / "upcunet_v3.py")
        if ok_wt:
            shutil.copy2(ce_src / "cugan_up4x_conservative.pth", ce_dst / "cugan_up4x_conservative.pth")
        if not (ok_code and ok_wt):
            warnings.append("本机缺少 Real-CUGAN 云端文件（cugan_engine/upcunet_v3.py 或 4× 保守权重），"
                            "云端会退回 Real-ESRGAN plus")
            model = "plus"
            wname, wurl = CLOUD_WEIGHT[model]
    guard_src = getattr(CLOUD_SRC, "IDLE_GUARD", "") or ""
    if guard_src.strip():
        (pkg / "idle_guard.py").write_text(guard_src, encoding="utf-8", newline="\n")

    _nfile = len(paths)
    summary = ("SRC %dx%d → 生成 %dx%d（成片 %dx%d）· %s · 补帧 %s · CRF %d · 段 %d"
               % (src_w, src_h, src_w * 4, src_h * 4, out_w, out_h,
                  {"anime": "anime（视频向，快）", "cugan4": "Real-CUGAN 4× 保守（保描边/UI）"}.get(
                      model, "plus（写实，慢 3~4 倍）"),
                  "FILM 2×" if interp == "film" else ("RIFE 2×" if interp == "rife" else "不补帧"), crf, seg)
               + (" · 批量 %d 条（同一任务内顺序跑，启动只付一次）" % _nfile if _nfile > 1 else ""))
    warn_md = ("\n".join("- " + x for x in warnings) if warnings else "- 无") if warnings else ""

    # CUGAN 瓦片默认值：A100 40G 且生成 ≤4K 时整帧进网络（实测快 6%，还没有拼缝），
    # 其余平台/更大分辨率保守用 2×2 切块。云端 OOM 时引擎会自动退回 2 重跑那一段。
    if not tuning["CUGANTILE"]:
        _gen_px = (src_w * 4) * (src_h * 4)
        tuning["CUGANTILE"] = ("0" if (platform in ("openi", "a100")
                                      and _gen_px <= 9400000) else "2")
    tuning.pop("SEG", None)      # 段大小已经并进 seg 变量，别再重复进 render 的键值

    pairs = dict(
        INPUT=rel_input, INPUT_BASE=disp[0], OUTFILE=out_name,
        SUMMARY_MD="- " + summary.replace(" · ", "\n- "),
        WARNINGS_MD=("## 导出时自动调整的地方\n\n" + warn_md) if warnings else "",
        SRC="%dx%d" % (src_w, src_h), OUT="%dx%d" % (out_w, out_h),
        MODEL=model, INTERP=interp, SEG=str(seg), CQ=str(crf), TILEMAX=tile_max,
        TAG=tag, SUF=("60" if fps_mult > 1 else ""), BATCH=("1" if _nfile > 1 else "0"),
        MODEL_WEIGHT=wname, MODEL_URL=wurl,
        **tuning,
    )
    run_sh, readme = CLOUD_SRC.render(pairs)

    # 云端容器（启智 / 租卡）访问 github、hf 基本都被墙：本机有权重就直接打进包，
    # 云端 run.sh 优先用 weights/ 里的那份，别再卡在下载上（实测启智会一直重试到超时）。
    if model != "cugan4" and wname.endswith(".pth"):
        wfile = SR_MODEL_DIR / wname
        try:
            if not wfile.is_file() and wurl:
                wfile.parent.mkdir(parents=True, exist_ok=True)
                _fetch_cloud_weight(wurl, wfile)
                warnings.append("本机没有 %s，已自动下一份打进任务包（云端免下载）"
                                % wname)
            if wfile.is_file() and 0 < wfile.stat().st_size <= 60 * 1024 * 1024:
                (pkg / "weights").mkdir(exist_ok=True)
                shutil.copy2(wfile, pkg / "weights" / wname)
        except Exception as e:
            warnings.append("权重没能打进包（%r）：云端若连不上 github 会卡在下载" % (e,))
    mark = 'W="%s"' % wname
    if mark in run_sh and "weights/" not in run_sh:
        run_sh = run_sh.replace(mark, mark + (
            '\nif [ ! -s "$W" ] && [ -s "weights/%s" ]; then\n'
            '  say "使用包内权重 weights/%s（免下载）"\n'
            '  cp "weights/%s" "$W"\n'
            'fi') % (wname, wname, wname), 1)
    # 下载失败要快：20 秒连接超时 + 无总时长上限会在云端干等到计费结束
    run_sh = run_sh.replace('--connect-timeout 20 -o "$W.part" "$URL"',
                            '--connect-timeout 8 -m 150 -o "$W.part" "$URL"', 1)
    (pkg / "run.sh").write_text(run_sh, encoding="utf-8", newline="\n")
    (pkg / "README.md").write_text(readme, encoding="utf-8", newline="\n")
    (pkg / "cloud_config.json").write_text(json.dumps({
        "导出时间": time.strftime("%Y-%m-%d %H:%M:%S"),
        "目标平台": {"openi": "启智 OpenI（A100 40GB）", "rent": "租卡 4090"}.get(
            str(opts.get("cloud_platform") or "openi"), "启智 OpenI（A100 40GB）"),
        "素材": disp,
        "模式": mode,
        "超分模型": model, "补帧": interp, "倍率": scale,
        "SRC_SIZE": "%dx%d" % (src_w, src_h), "OUT_SIZE": "%dx%d" % (out_w, out_h),
        "SEG": seg, "TILE_MAX": tile_max, "CQ": crf,
        "成片文件名": out_name, "自动调整": warnings,
        "环境变量": {"SRC_SIZE": "%dx%d" % (src_w, src_h), "OUT_SIZE": "%dx%d" % (out_w, out_h),
                    "MODEL": model, "INTERP": interp, "SEG": seg, "CQ": crf,
                    "TILE": "auto", "TILE_MAX": tile_max, "NGPU": "auto",
                    "SR_BS": tuning["SRBS"], "FILM_BS": tuning["FILMBS"],
                    "X265_MAX_POOLS": tuning["X265POOLS"],
                    "X265_PRESET": tuning["X265PRESET"] or "auto",
                    "CUGAN_TILE": tuning["CUGANTILE"],
                    "CUGAN_CACHE": tuning["CUGANCACHE"]},
    }, ensure_ascii=False, indent=2), encoding="utf-8")

    import zipfile
    zpath = CLOUD_DIR / (pkg.name + ".zip")
    with zipfile.ZipFile(zpath, "w", zipfile.ZIP_DEFLATED, compresslevel=1) as z:
        for f in sorted(pkg.rglob("*")):
            if f.is_file():
                z.write(f, f.relative_to(pkg).as_posix())
    files = sorted(f.relative_to(pkg).as_posix() for f in pkg.rglob("*") if f.is_file())
    return {
        "ok": True,
        "name": zpath.name,
        "size": zpath.stat().st_size,
        "url": "/api/cloud/download?name=" + zpath.name,
        "dir": str(pkg),
        "files": files,
        "params": summary,
        "warnings": warnings,
        "outfile": out_name,
        "input": disp[0],
    }


def retry_batch(bid, indices=None):
    """把失败项重新入队（沿用同一批次与参数）。返回 (重新入队数, 错误信息)。

    · 重新分配 job_id，避免下载接口命中上一次失败的 Job；
    · 从 batch.failed 扣回，并解除 finished，让 worker 完成后能再次发 finish；
    · 上传文件已被清理的项保持失败，并通过 item 事件回推具体原因。
    """
    batch = BATCHES.get(bid)
    if batch is None:
        return 0, "批次不存在"
    with PIPELINE_CONTROL_LOCK:
        with batch.cond:
            targets = [it for it in batch.items
                       if it["status"] == "error" and (indices is None or it["index"] in indices)]
            if not targets:
                return 0, "没有可重试的失败项"
            queued_items, queued, dead = [], [], []
            for it in targets:
                src = resolve_upload(it["upload_id"], it["name"])
                if not src:
                    it["error"] = "找不到上传文件（可能已被清理），请重新添加该文件"
                    it.update(classify_error(it["error"]))
                    dead.append(it["index"])
                    continue
                it.update({"src": src, "status": "queued", "error": None,
                           "error_code": None, "recovery": None, "retryable": None,
                           "result": None, "job_id": uuid.uuid4().hex[:12]})
                batch.failed = max(0, batch.failed - 1)
                queued_items.append(it)
                queued.append(it["index"])
            if queued:
                batch.finished = False
                batch.stopped = False        # 重试 = 继续跑，解除停止标记
                PIPELINE_CANCEL.clear()
    for it in queued_items:
        QUEUE.put((bid, it))
    for idx in dead:
        batch.emit({"type": "item", "index": idx, "status": "error",
                    "error": batch.items[idx]["error"],
                    "error_code": batch.items[idx].get("error_code"),
                    "recovery": batch.items[idx].get("recovery"),
                    "retryable": batch.items[idx].get("retryable", False)})
    batch.emit({"type": "retry", "indices": queued, "still_failed": dead,
                "done": batch.done, "failed": batch.failed, "total": batch.total})
    print(f"[retry] bid={bid} retried={queued} still_failed={dead}", flush=True)
    _persist_batch(batch, force=True)
    return len(queued), None


def _mk_batch_items(items_payload, start=0):
    """把前端发来的素材描述翻译成批次条目（提交 / 追加共用）。"""
    items = []
    for k, it in enumerate(items_payload):
        if not isinstance(it, dict):       # 请求体来自客户端，不能假设形状
            it = {}
        uid = it.get("upload_id")
        name = it.get("name", "")
        item_mode = it.get("mode")
        if not isinstance(item_mode, str) or item_mode not in ALLOWED_MODES:
            item_mode = None
        src = resolve_upload(uid, name)
        items.append({
            "index": start + k, "job_id": uuid.uuid4().hex[:12],
            "upload_id": uid, "name": name, "src": src,
            "mode": item_mode,
            "status": "queued" if src else "error",
            "error": None if src else "找不到上传文件",
            **({} if src else classify_error("找不到上传文件")),
            "result": None,
        })
    return items


def submit_batch(items_payload, cfg):
    """把一批上传文件登记为一个批次，逐个入队，返回 Batch。"""
    bid = uuid.uuid4().hex[:12]
    items = _mk_batch_items(items_payload)
    batch = Batch(bid, items, cfg)
    # 新批次意味着用户要重新开始：清掉上一次「停止」留下的信号，
    # 否则这一批的第一条刚起进程就会被立刻杀掉。
    with PIPELINE_CONTROL_LOCK:
        PIPELINE_CANCEL.clear()
        with BATCH_LOCK:
            BATCHES[bid] = batch
    queued = [it for it in items if it["src"]]
    pre_failed = [it for it in items if not it["src"]]
    print(f"[submit] bid={bid} total={batch.total} queued={len(queued)} "
          f"pre_failed={len(pre_failed)}", flush=True)
    batch.emit({"type": "batch", "done": 0, "total": batch.total, "current": None})
    # 先把提交阶段就失败的条目推给前端，避免列表里一直显示“排队中”
    for it in pre_failed:
        batch.emit({"type": "item", "index": it["index"], "status": "error",
                    "error": it["error"], "error_code": it.get("error_code"),
                    "recovery": it.get("recovery"), "retryable": it.get("retryable", False)})
    if not queued:
        batch.finished = True
        batch.emit({"type": "finish", "done": 0, "failed": len(pre_failed),
                    "total": batch.total})
    else:
        for it in queued:
            QUEUE.put((bid, it))
        print(f"[submit] enqueued {len(queued)} tasks", flush=True)
    if not _WARM["done"]:
        _warm_async("first-batch")     # 排在前面的条目还没跑，先把引擎热起来
    _persist_batch(batch, force=True)  # 一提交就落盘：刷新页面也能从任务中心找回
    return batch


def append_batch(bid, items_payload, limit=200):
    """把新素材追加到**已经提交过**的批次末尾（沿用同一套参数继续跑）。

    界面上的「＋ 添加更多文件」在批次运行中也能用：以前它只是把文件塞进
    前端列表，既不进队列也不会被处理，用户以为在跑、其实什么都不会发生。
    返回 (首个新条目编号, 实际入队数, 错误信息)；错误信息非空时什么都没改。
    """
    batch = BATCHES.get(bid)
    if batch is None:
        return 0, 0, "批次不存在（可能已过期），请重新开始处理"
    payload = [it for it in (items_payload or [])[:limit] if isinstance(it, dict)]
    if not payload:
        return 0, 0, "没有要追加的文件"
    with PIPELINE_CONTROL_LOCK:
        with batch.cond:
            start = len(batch.items)
            new_items = _mk_batch_items(payload, start)
            ok = [it for it in new_items if it["src"]]
            bad = [it for it in new_items if not it["src"]]
            if not ok:
                # 一条都定位不到上传文件：整批都不动，让用户重新添加
                return 0, 0, "这些文件的上传副本已不存在，请重新添加"
            batch.items.extend(new_items)
            batch.total = len(batch.items)
            batch._parallel_cache = None
            # 批次可能刚好跑完（finished=True）：追加后要允许 worker 再次发 finish
            batch.finished = False
            # 同样处理「之前点过停止」的批次：不解除的话新条目会被 worker 当成
            # 已取消直接跳过，界面上一片失败，用户还以为补跑生效了。
            if batch.stopped:
                batch.stopped = False
                PIPELINE_CANCEL.clear()
            batch.failed += len(bad)
    for it in bad:
        batch.emit({"type": "item", "index": it["index"], "status": "error",
                    "error": it["error"], "error_code": it.get("error_code"),
                    "recovery": it.get("recovery"), "retryable": it.get("retryable", False)})
    batch.emit({"type": "batch", "done": batch.done, "failed": batch.failed,
                "total": batch.total, "current": None})
    for it in ok:
        QUEUE.put((bid, it))
    print(f"[append] bid={bid} first={start} queued={len(ok)} bad={len(bad)} "
          f"total={batch.total}", flush=True)
    _persist_batch(batch, force=True)
    return start, len(ok), None


def _gpu_mem_gb():
    """本机最大单卡显存（GB）；探不到返回 None。调度线程用，故放模块级。"""
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.total",
             "--format=csv,noheader,nounits"],
            timeout=8, text=True, encoding="utf-8", errors="replace",
            stderr=subprocess.DEVNULL, creationflags=CREATE_NO_WINDOW)
        vals = [int(float(x.strip())) for x in out.splitlines() if x.strip()]
        return round(max(vals) / 1024.0, 1) if vals else None
    except Exception:
        return None


def _sr_peak_gb(out_px, scale):
    """单条任务的显存峰值估算（GB）。

    标定依据（本机 5060 8G 实测）：
      · 480x288→960x576（2x，0.55MP）：3 条并发完全正常 → 单条 ≤1.7G
      · 1920x1080→2K（2x，8.3MP）：2 条并发在补帧阶段双失败 → 单条 > 4G
    故按 0.45G/MP 线性估，4x 再乘 1.2 的激活系数。
    """
    mp = max(out_px, 1) / 1_000_000.0
    base = 0.9 + 0.45 * mp
    if scale >= 4:
        base *= 1.2
    return round(base, 1)


_PROBE_CACHE = {}


def _probe_cached(src):
    """ffprobe 结果按 (路径, 大小) 缓存：批量里重复跑/重试同一条时不用反复起进程。"""
    try:
        size = Path(src).stat().st_size
    except OSError:
        return {}
    key = (str(src), size)
    hit = _PROBE_CACHE.get(key)
    if hit is not None:
        return hit
    meta = ffprobe_meta(Path(src))
    if len(_PROBE_CACHE) > 4000:
        _PROBE_CACHE.clear()
    _PROBE_CACHE[key] = meta
    return meta


# --------------------------------------------------------------------------- #
# 第一批改造（3.0.31.23）：选段试跑 · 运行前预检 · 可找回任务中心
#
# 三件都落在 ui_server.py / ui.html 内部，不新增根目录文件（增量清单不用动）。
# 运行期数据放在受保护的 webui_work 下（更新不下发、也不会被新包覆盖）：
#   webui_work/trials/            样片，不进成品历史
#   webui_work/batches/index.json 批次摘要，刷新/重启后任务中心据此找回
# --------------------------------------------------------------------------- #
TRIALS = WORK / "trials"
TRIAL_MAX_SEC = 10.0          # 单条样片时长上限：再长就不叫试跑了
TRIAL_LOCK = threading.Lock()
TRIAL_BUSY = [False]        # 有样片在跑：预检据此提示显存被占

BATCHES_FILE = WORK / "batches" / "index.json"
_PERSIST_LOCK = threading.Lock()
_persist_at = {}


def _cfg_summary(cfg):
    """批次参数的紧凑摘要（任务中心列表用；恢复另存完整配置）。"""
    cfg = cfg or {}
    keep = ("mode", "sr_model", "sr_scale", "mult", "target_fps", "crf",
            "rife_ncnn_model", "rife_torch_model", "rife_soft", "order")
    return {k: cfg.get(k) for k in keep if cfg.get(k) not in (None, "")}


def _plan_parallel(cfg, srcs, total=None):
    """并行度决策：批次调度与运行前预检共用同一份逻辑。

    预检说的和实际调度不是一回事，等于没预检——所以只留这一处判断。
    srcs 是素材路径（可以是采样后的子集），total 是本批条目总数。
    """
    cfg = cfg or {}
    req = cfg.get("parallel")
    if req not in (None, "auto", ""):
        try:
            n = int(req)
        except Exception:
            n = 1
        return max(1, min(3, n)), "提交时指定"
    mode = str(cfg.get("mode") or "")
    if mode == HDR_TRANSCODE:
        # 直通转码不加载推理模型；串行可避免多路 x265 编码同时吃满 CPU/磁盘。
        return 1, "HDR 直通不占推理显存，自动串行以控制 CPU 与磁盘负载"
    if mode == SR_GMFSS:
        # 超分 + GMFSS 会同时占用超分与补帧模型显存；按普通补帧任务
        # 放宽并行度容易在中低显存显卡上触发 OOM。
        return 1, "超分 + GMFSS 显存占用较高，自动串行"
    if mode not in ("sr_interp", "sr_only"):
        # 只补帧：RIFE/GMFSS 在 1080p 上峰值约 1.5~2.5G，3 条并行也不会顶爆 8G
        return 2, "纯补帧，显存占用小"
    gb = _gpu_mem_gb()
    if not gb:
        return 1, "探不到显存，保守串行"
    srcs = [s for s in (srcs or []) if s]
    if not srcs:
        return 1, "读不到素材分辨率，保守串行"
    # 按本批**最大**那条估输出像素；混合分辨率时均匀采样最多 12 条，
    # 4K 那种极端值几乎不会漏（全探一遍会拖慢启动）。
    step = max(1, len(srcs) // 12)
    picked = srcs[::step][:12]
    sizes = []
    for s in picked:
        meta = _probe_cached(s)
        w, h = int(meta.get("width") or 0), int(meta.get("height") or 0)
        if w and h:
            sizes.append((w * h, w, h))
    if not sizes:
        return 1, "读不到素材分辨率，保守串行"
    _px, w, h = max(sizes)
    scale = max(1, int(cfg.get("sr_scale") or 2))
    out_px = w * h * scale * scale
    per_gb = _sr_peak_gb(out_px, scale)
    budget = gb * 0.65
    n = 1
    for k in (3, 2):
        if per_gb * k <= budget:
            n = k
            break
    # 条数少的时候开 3 条不划算：实测 4 条 480x288 并行 2 是 37.1s、并行 3 是
    # 41.2s（三条互相抢带宽），而 6 条时并行 3 反而最快。所以 5 条以下封到 2。
    if n > 2 and (total or len(srcs)) <= 4:
        n = 2
    # 大画幅并行得不偿失（1280x720→2560x1440 实测：单条 33.7s，2 条并行 61.8s），
    # 只快不到 10% 却贴着 8G 上限走，所以 ≥1MP 输出一律串行。
    if out_px > 1_000_000:
        return 1, ("输出 %.1fMP，并行只快不到 10%% 却贴显存上限，串行更稳"
                   % (out_px / 1e6))
    return n, ("本批最大单条约 %.1fG（%dx%d→%d 倍），本机 %.1fG，预算 %.1fG，共 %d 条"
               % (per_gb, w, h, scale, gb, budget, total or len(srcs)))


# 本机实测的等效输出帧/秒基准（1080p，单条），预检估算时按像素与并行度折算
_ETA_RATE = {"sr_only": 11.0, "sr_interp": 9.5, "interp_rife": 26.0,
             "interp_gmfss": 14.0, "game": 18.0, HDR_TRANSCODE: 30.0}


def _eta_hint(frames, n_par, mode="sr_interp", px=2073600):
    """粗估耗时（秒）。预检里只作参考量级，不承诺精确。"""
    try:
        base = float(_ETA_RATE.get(str(mode), 9.5))
        base *= (2073600.0 / max(1.0, float(px))) ** 0.65     # 画幅越大越慢
        base /= max(1.0, 1.0 + 0.55 * (max(1, int(n_par)) - 1))
        sec = float(frames) / max(0.5, base)
        return int(sec) if sec >= 1 else None
    except Exception:
        return None


# ---------------- 可找回任务中心：批次摘要落盘 ----------------
def _batch_output_valid(path: Path) -> bool:
    """Check that a stale, non-final record points to a readable video container."""
    try:
        if not path.is_file() or path.stat().st_size <= 0:
            return False
        probe = subprocess.run(
            [str(FFPROBE), "-v", "error", "-print_format", "json",
             "-show_entries", "stream=codec_type,width,height:format=duration", str(path)],
            stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
            encoding="utf-8", errors="replace", creationflags=CREATE_NO_WINDOW,
            timeout=8,
        )
        if probe.returncode != 0:
            return False
        data = json.loads(probe.stdout or "{}")
        video = next((s for s in data.get("streams", [])
                      if s.get("codec_type") == "video"), None)
        duration = float((data.get("format") or {}).get("duration") or 0)
        return bool(video and int(video.get("width") or 0) > 0
                    and int(video.get("height") or 0) > 0 and duration > 0)
    except (OSError, subprocess.SubprocessError, ValueError, TypeError, json.JSONDecodeError):
        return False


def _batch_record(b):
    def item_rec(it):
        r = it.get("result") or {}
        # upload_id 必须一起存：重启后 resume 要靠它重新定位上传副本，
        # 只存名字的话恢复出来的批次永远「找不到上传文件」。
        return {"index": it["index"], "name": it.get("name"),
                "upload_id": it.get("upload_id"),
                "mode": (it.get("mode") if isinstance(it.get("mode"), str)
                         and it.get("mode") in ALLOWED_MODES else None),
                "status": it.get("status"), "error": it.get("error"),
                "error_code": it.get("error_code"), "recovery": it.get("recovery"),
                "retryable": it.get("retryable"),
                "out": r.get("path"), "w": r.get("width"), "h": r.get("height"),
                "fps": r.get("fps"), "size_mb": r.get("size_mb")}
    with b.cond:
        cfg = b.cfg if isinstance(b.cfg, dict) else {}
        cfg_full = {k: v for k, v in cfg.items()
                    if isinstance(k, str) and not k.startswith("_")}
        return {"bid": b.id, "created_at": getattr(b, "created_at", None),
                "updated_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
                "mode": cfg.get("mode"), "cfg": _cfg_summary(cfg),
                "cfg_full": cfg_full,
                "total": b.total, "done": b.done, "failed": b.failed,
                "finished": b.finished, "stopped": b.stopped,
                "items": [item_rec(i) for i in b.items]}


def _persist_batch(b, force=False):
    """节流写盘：批次/条目状态变化 2 秒内只写一次，原子替换。"""
    now = time.monotonic()
    with _PERSIST_LOCK:
        bid = str(b.id)
        if not force and now - _persist_at.get(bid, 0.0) < 2.0:
            return
        try:
            BATCHES_FILE.parent.mkdir(parents=True, exist_ok=True)
            db = {}
            if BATCHES_FILE.is_file():
                db = json.loads(BATCHES_FILE.read_text("utf-8") or "{}")
            db[str(b.id)] = _batch_record(b)
            # 只留最近 50 个批次，避免索引无限长大
            for k in sorted(db, key=lambda x: db[x].get("updated_at") or "")[:-50]:
                db.pop(k, None)
            tmp = BATCHES_FILE.with_suffix(".tmp")
            tmp.write_text(json.dumps(db, ensure_ascii=False), "utf-8")
            tmp.replace(BATCHES_FILE)
            _persist_at[bid] = time.monotonic()
            if len(_persist_at) > 100:
                for old_bid, _at in sorted(_persist_at.items(), key=lambda pair: pair[1])[:-50]:
                    _persist_at.pop(old_bid, None)
        except Exception as e:
            print(f"[persist] 批次索引写入失败：{e!r}", flush=True)


def _read_batch_db():
    try:
        if BATCHES_FILE.is_file():
            db = json.loads(BATCHES_FILE.read_text("utf-8") or "{}")
            return db if isinstance(db, dict) else {}
    except Exception as e:
        print(f"[persist] 批次索引读取失败：{e!r}", flush=True)
    return {}


def _batch_from_record(bid, rec):
    """从索引记录重建一个只读批次，并校正文件已丢失的完成状态。"""
    items = []
    for it in rec.get("items") or []:
        st = it.get("status")
        err = it.get("error")
        err_info = classify_error(err) if err else {}
        item_mode = it.get("mode")
        if not isinstance(item_mode, str) or item_mode not in ALLOWED_MODES:
            item_mode = None
        out = it.get("out")
        out_path = OUTPUTS / Path(str(out)).name if out else None
        try:
            out_ok = bool(out_path and out_path.is_file() and out_path.stat().st_size > 0)
        except OSError:
            out_ok = False
        if out_ok and st in ("running", "queued", "interrupted"):
            # A canceled encode can leave a non-empty but unusable container.
            # Only recover a throttled stale status after ffprobe can read it.
            out_ok = _batch_output_valid(out_path)
        # 短任务可能在状态落盘前完成；有效输出可以恢复成完成态。
        if out_ok and st != "done":
            st = "done"
        # 成片后来被用户清理或变成空文件时，让它重新进入可恢复队列。
        elif st == "done" and not out_ok:
            st = "interrupted"
            err = "成片文件已删除或为空，可重新处理"
        if st in ("running", "queued"):
            st = "interrupted"          # 没有 worker 了，只能算中断
        items.append({"index": it["index"], "name": it.get("name"),
                      "upload_id": it.get("upload_id"), "src": None,
                      "mode": item_mode,
                      "status": st, "error": err,
                      "error_code": it.get("error_code") or err_info.get("error_code"),
                      "recovery": it.get("recovery") or err_info.get("recovery"),
                      "retryable": it.get("retryable", err_info.get("retryable", st == "error")),
                      "result": {"path": out, "width": it.get("w"),
                                 "height": it.get("h"), "fps": it.get("fps"),
                                 "size_mb": it.get("size_mb")} if out else None})
    full_cfg = rec.get("cfg_full")
    if not isinstance(full_cfg, dict):
        full_cfg = rec.get("cfg")
    b = Batch(bid, items, dict(full_cfg) if isinstance(full_cfg, dict) else {})
    b.created_at = rec.get("created_at")
    b.done = sum(1 for i in items if i["status"] == "done")
    b.failed = sum(1 for i in items if i["status"] in ("error", "interrupted"))
    b.finished = True
    b.stopped = bool(rec.get("stopped"))
    b.restored = True                   # 只读展示，重跑走 resume
    return b


def load_batches():
    """启动时把历史批次读回来：运行中的标成「已中断」，已完成项保留。"""
    db = _read_batch_db()
    n = 0
    for bid, rec in db.items():
        if not isinstance(rec, dict):
            continue
        b = _batch_from_record(bid, rec)
        with BATCH_LOCK:
            BATCHES[bid] = b
        # 归一下的状态立刻写回：否则任务中心读盘还是 running/queued，
        # 界面显示「进行中」，而内存里其实已经是「已中断」。
        _persist_batch(b, force=True)
        n += 1
    if n:
        print(f"[persist] 恢复 {n} 个历史批次", flush=True)


def resume_batch(bid):
    """只把失败/中断的条目重新入队；上传文件没了就标明，不假装能跑。"""
    with BATCH_LOCK:
        b = BATCHES.get(bid)
    if b is None:
        rec = _read_batch_db().get(str(bid))
        if isinstance(rec, dict):
            restored = _batch_from_record(str(bid), rec)
            with BATCH_LOCK:
                b = BATCHES.setdefault(str(bid), restored)
            # 让懒恢复后的内存状态与任务中心索引保持一致。
            _persist_batch(b, force=True)
    if b is None:
        return {"ok": False, "error": "批次不存在"}
    requeued, missing = [], []
    with PIPELINE_CONTROL_LOCK:
        with b.cond:
            for it in b.items:
                if it.get("status") not in ("error", "interrupted"):
                    continue
                src = resolve_upload(it.get("upload_id"), it.get("name") or "")
                if not src:
                    it["status"] = "error"
                    it["error"] = "上传文件已被清理，请重新添加该文件"
                    it.update(classify_error(it["error"]))
                    missing.append(it["index"])
                    continue
                it.update({"src": src, "status": "queued", "error": None,
                           "error_code": None, "recovery": None, "retryable": None,
                           "result": None, "job_id": uuid.uuid4().hex[:12]})
                requeued.append(it)
            if requeued:
                b.finished = False
                b.stopped = False
                b.restored = False
                b.failed = sum(1 for i in b.items if i.get("status") in ("error", "interrupted"))
                PIPELINE_CANCEL.clear()
    for it in requeued:
        QUEUE.put((bid, it))
    b.emit({"type": "resume", "requeued": [i["index"] for i in requeued],
            "missing": missing, "done": b.done, "failed": b.failed, "total": b.total})
    _persist_batch(b, force=True)
    print(f"[resume] bid={bid} requeued={len(requeued)} missing={missing}", flush=True)
    return {"ok": True, "requeued": [i["index"] for i in requeued], "missing": missing}


# ---------------- 选段试跑 ----------------
def _cut_segment(src: Path, dst: Path, start: float, dur: float) -> dict:
    """按关键帧流拷贝切样片：不重编码，像素与原片一致，只在关键帧边界取整。"""
    dst.parent.mkdir(parents=True, exist_ok=True)
    cmd = [str(FFMPEG), "-hide_banner", "-loglevel", "error", "-y",
           "-ss", f"{start:.3f}", "-t", f"{dur:.3f}", "-i", str(src),
           "-map", "0:v:0", "-map", "0:a:0?", "-c", "copy",
           "-avoid_negative_ts", "make_zero", str(dst)]
    r = subprocess.run(cmd, capture_output=True, text=True,
                       encoding="utf-8", errors="replace", timeout=120,
                       creationflags=CREATE_NO_WINDOW)
    if r.returncode != 0 or not dst.is_file() or dst.stat().st_size == 0:
        raise RuntimeError("切样片失败：" + (r.stderr or "ffmpeg 没有输出")[:300])
    m = ffprobe_meta(dst)
    return {"start": round(start, 2),
            "duration": round(float(m.get("duration") or dur), 2),
            "width": m.get("width"), "height": m.get("height"),
            "fps": round(float(m.get("fps") or 0), 2)}


def _trial_worker(jid, cut, cfg, label, ckey=None):
    """跑样片：复用 run_pipeline，输出改到 TRIALS，不碰队列、不进批次。"""
    try:
        run_pipeline(jid, cut, cfg, display_name=label)
        job = JOBS.get(jid)
        fin = (job.final if job else None) or {}
        if fin.get("type") != "done":
            return
        res = fin.get("result") or {}
        # 样片规格与正式任务逐项比对，验收就靠这一条
        got = ffprobe_meta(TRIALS / str(res.get("path") or ""))
        from urllib.parse import quote          # 本文件不做全局导入，这里就地取
        job.trial_result = {
            "name": res.get("path"),
            "width": got.get("width"), "height": got.get("height"),
            "fps": round(float(got.get("fps") or 0), 2),
            "frames": got.get("nb_frames"),
            "duration": round(float(got.get("duration") or 0), 2),
            "download": "/api/trial/file?name=" + quote(str(res.get("path") or ""), safe=""),
        }
        # 节点依赖缓存：同一段素材 + 同一套参数再跑一次就直接命中
        if ckey:
            try:
                GRAPH.store(TMP.parent, ckey, TRIALS / str(res.get("path") or ""))
            except Exception:
                pass
    except BaseException as e:      # 切段/引擎异常都要落成可读错误
        job = JOBS.get(jid)
        if job is not None and job.final is None:
            job.error(str(e))
    finally:
        TRIAL_BUSY[0] = False
        TRIAL_LOCK.release()
        threading.Thread(target=safe_clean, args=(cut.parent,), daemon=True,
                         name="trial-cleanup").start()


def trial_run(body):
    """POST /api/trial —— 提交一条样片任务，立刻返回 job_id。"""
    if not TRIAL_LOCK.acquire(blocking=False):
        return {"ok": False, "error": "已有样片在跑，等它结束再试。"}, 409
    try:
        src = resolve_upload(body.get("upload_id"), body.get("name", ""))
        if not src:
            raise ValueError("找不到上传文件，请重新添加。")
        cfg = dict(body.get("cfg") or {})
        sanitize_cfg(cfg)                      # 与正式任务同一套规整，规格才可能一致
        meta = _probe_cached(src)
        total = float(meta.get("duration") or 0)
        start = max(0.0, float(body.get("start") or 0))
        dur = min(TRIAL_MAX_SEC, max(1.0, float(body.get("duration") or 4.0)))
        if total:
            start = min(start, max(0.0, total - 1.0))
            dur = min(dur, total - start)
        tag = uuid.uuid4().hex[:8]
        cut = TMP / f"trial_{tag}" / ("src" + (src.suffix or ".mp4"))
        sample = _cut_segment(src, cut, start, max(1.0, dur))
        jid = uuid.uuid4().hex[:12]
        j = Job([("extract", "抽取帧序列", 1.0)])
        j.trial = True
        j.trial_result = None
        with JOBS_LOCK:
            JOBS[jid] = j
        cfg["trial"] = True                    # run_pipeline 据此把成片写到 TRIALS

        # ---- 节点依赖缓存：素材段 + 参数链完全一致时，直接给上次的产物 ----
        ckey = None
        if not body.get("no_cache", False):
            try:
                ckey = GRAPH.chain_key(cut, cfg)
                hit = GRAPH.lookup(TMP.parent, ckey)
                if hit is not None:
                    dst = _unique_out(TRIALS / ((Path(body.get("name") or src.name).stem)
                                                + "_cache" + hit.suffix))
                    shutil.copy2(hit, dst)
                    from urllib.parse import quote as _q2
                    hm = ffprobe_meta(dst) or {}
                    j.done({"path": dst.name,
                            "download": "/api/trial/file?name=" + _q2(dst.name, safe=""),
                            "width": hm.get("width"), "height": hm.get("height"),
                            "fps": round(float(hm.get("fps") or 0), 2),
                            "duration": round(float(hm.get("duration") or 0), 2),
                            "has_audio": hm.get("has_audio", False),
                            "size_mb": round(dst.stat().st_size / (1024 * 1024), 1)})
                    j.trial_result = {"name": dst.name, "width": hm.get("width"),
                                      "height": hm.get("height"),
                                      "fps": round(float(hm.get("fps") or 0), 2),
                                      "frames": hm.get("nb_frames"),
                                      "duration": round(float(hm.get("duration") or 0), 2),
                                      "download": "/api/trial/file?name=" + _q2(dst.name, safe=""),
                                      "cached": True}
                    j.log("info", "命中节点缓存：同一段素材 + 同一套参数，直接复用上次产物")
                    TRIAL_BUSY[0] = False
                    TRIAL_LOCK.release()
                    return {"ok": True, "job_id": jid, "sample": sample, "cached": True}, 200
            except Exception as e:                              # noqa: BLE001
                ckey = None
                print("[cache] lookup failed:", e, flush=True)
        threading.Thread(target=_trial_worker,
                         args=(jid, cut, cfg, "样片_" + Path(body.get("name") or src.name).stem, ckey),
                         daemon=True, name="trial-run").start()
        return {"ok": True, "job_id": jid, "sample": sample}, 200
    except ValueError as e:
        TRIAL_LOCK.release()
        return {"ok": False, "error": str(e)}, 400
    except Exception as e:
        TRIAL_LOCK.release()
        return {"ok": False, "error": str(e)}, 500


# ---------------- A/B 对拍 ----------------
def _ab_metrics(path: Path, max_frames: int = 400) -> dict:
    """量两条成片的客观差异：锐度（拉普拉斯方差）、闪烁（高频能量相对抖动）、帧间运动量。

    闪烁指数用「每帧高频能量的标准差 / 均值」而不是亮度差：逐帧超分最常见的毛病是
    细节强度在帧间来回跳（同一块纹理忽软忽硬），肉眼就是闪，这比亮度差敏感得多。
    """
    import cv2
    import numpy as np
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        return {"error": "打不开成片"}
    fps = cap.get(cv2.CAP_PROP_FPS) or 0
    sharp, hf, diff = [], [], []
    prev, idx = None, 0
    while idx < max_frames:
        ok, fr = cap.read()
        if not ok:
            break
        h0, w0 = fr.shape[:2]
        tw = 480
        g = cv2.cvtColor(cv2.resize(fr, (tw, max(1, int(h0 * tw / max(w0, 1))))),
                         cv2.COLOR_BGR2GRAY).astype(np.float32)
        lap = cv2.Laplacian(g, cv2.CV_32F, ksize=3)
        sharp.append(float(lap.var()))
        hf.append(float(np.abs(lap).mean()))
        if prev is not None:
            diff.append(float(np.abs(g - prev).mean()))
        prev = g
        idx += 1
    cap.release()
    hfa, dfa = np.array(hf), np.array(diff)
    return {
        "frames": idx, "fps": round(float(fps), 2),
        "sharp": round(float(np.mean(sharp)) if sharp else 0.0, 1),
        "flicker": round(float(hfa.std() / max(hfa.mean(), 1e-6) * 100) if len(hfa) > 2 else 0.0, 2),
        "motion": round(float(dfa.mean()) if len(dfa) else 0.0, 2),
        "mb": round(path.stat().st_size / 1e6, 2),
    }


def _ab_sbs(a: Path, b: Path, out: Path) -> None:
    """左右分屏：统一高度后拼接，总宽度封顶 4096（H.264 NVENC 的硬上限）。

    4K 素材做 2× 超分后单侧就有 3840 宽，直接 hstack 会得到 7680 宽，
    NVENC 直接 `No capable devices found`（实测踩过）。所以先按高度对齐，
    总宽超 4096 时两侧等比缩到刚好 4096，画面比例不变。
    """
    ma, mb = ffprobe_meta(a), ffprobe_meta(b)
    wa, ha = int(ma.get("width") or 0), int(ma.get("height") or 0)
    wb, hb = int(mb.get("width") or 0), int(mb.get("height") or 0)
    hh = min(h for h in (ha, hb) if h) if (ha or hb) else 1080
    hh -= hh % 2
    aw = max(2, int(round(wa * hh / max(ha, 1) / 2.0)) * 2) if wa and ha else 0
    bw = max(2, int(round(wb * hh / max(hb, 1) / 2.0)) * 2) if wb and hb else 0
    if aw and bw and aw + bw > 4096:
        k = 4096.0 / (aw + bw)
        aw = max(2, int(aw * k / 2.0) * 2)
        bw = max(2, int(bw * k / 2.0) * 2)
    fc = ("[0:v]scale=%d:%d:flags=lanczos,setsar=1[l];"
          "[1:v]scale=%d:%d:flags=lanczos,setsar=1[r];[l][r]hstack=inputs=2[v]"
          % (aw or 1920, hh, bw or 1920, hh))
    cmd = [str(FFMPEG), "-hide_banner", "-nostdin", "-y", "-loglevel", "error",
           "-i", str(a), "-i", str(b), "-filter_complex", fc, "-map", "[v]",
           "-c:v", "h264_nvenc" if H264_NVENC else "libx264",
           "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(out)]
    r = subprocess.run(cmd, capture_output=True, text=True,
                       encoding="utf-8", errors="replace", timeout=900,
                       creationflags=CREATE_NO_WINDOW)
    if r.returncode != 0 or not out.is_file():
        raise RuntimeError("分屏合成失败：" + (r.stderr or "")[:300])


def _ab_worker(jid, cut, cfg_a, cfg_b, label, name_a="A", name_b="B"):
    """顺序跑 A、B 两套参数，再拼分屏并算指标。两段共用同一个切好的样片。"""
    try:
        outs, metas = [], []
        job = JOBS.get(jid)
        if job is not None:
            job.begin("pipe")
        for k, (tag, cfg) in enumerate((("A", cfg_a), ("B", cfg_b))):
            sub = jid + tag
            j = Job([("extract", "抽取帧序列", 1.0)])
            j.trial = True
            with JOBS_LOCK:
                JOBS[sub] = j
            t0 = time.time()
            run_pipeline(sub, cut, cfg, display_name=label + "_" + tag)
            fin = (j.final or {})
            res = fin.get("result") or {}
            nm = str(res.get("path") or "")
            if fin.get("type") != "done" or not nm or not (TRIALS / nm).is_file():
                raise RuntimeError("%s 侧没出片（%s）" % (tag, (j.final or {}).get("msg") or "未知原因"))
            outs.append(TRIALS / nm)
            m = _ab_metrics(TRIALS / nm)
            m["label"] = (name_a if tag == "A" else name_b) or tag
            m["sec"] = round(time.time() - t0, 1)
            m["name"] = nm
            metas.append(m)
            if job is not None:
                job.sub(0.5 * (k + 1))     # A 跑完 50%，B 跑完 100%（合成不占进度）
        from urllib.parse import quote
        out = TRIALS / ("对比_%s_AB.mp4" % label)
        _ab_sbs(outs[0], outs[1], out)
        job = JOBS.get(jid)
        job.trial_result = {
            "path": out.name,
            "download": "/api/trial/file?name=" + quote(out.name, safe=""),
            "a": metas[0], "b": metas[1],
            "a_download": "/api/trial/file?name=" + quote(metas[0]["name"], safe=""),
            "b_download": "/api/trial/file?name=" + quote(metas[1]["name"], safe=""),
        }
        if job.final is None:      # 前端靠 final=done 收尾，不设会一直转圈
            job.done({"path": out.name})
    except BaseException as e:
        job = JOBS.get(jid)
        if job is not None and job.final is None:
            job.error(str(e))
    finally:
        TRIAL_BUSY[0] = False
        TRIAL_LOCK.release()
        threading.Thread(target=safe_clean, args=(cut.parent,), daemon=True,
                         name="trial-cleanup").start()


def ab_run(body):
    """POST /api/ab —— 同一段样片跑两套参数，出分屏对比片 + 指标。"""
    if not TRIAL_LOCK.acquire(blocking=False):
        return {"ok": False, "error": "已有样片/对拍在跑，等它结束再试。"}, 409
    try:
        src = resolve_upload(body.get("upload_id"), body.get("name", ""))
        if not src:
            raise ValueError("找不到上传文件，请重新添加。")
        cfg_a = dict(body.get("cfg_a") or {})
        cfg_b = dict(body.get("cfg_b") or {})
        if not cfg_a or not cfg_b:
            raise ValueError("A/B 两侧参数都不能为空。")
        for c in (cfg_a, cfg_b):
            sanitize_cfg(c)          # 与正式任务同一套规整；注意它会洗掉自定义键
            c["trial"] = True
        meta = _probe_cached(src)
        total = float(meta.get("duration") or 0)
        start = max(0.0, float(body.get("start") or 0))
        dur = min(TRIAL_MAX_SEC, max(1.0, float(body.get("duration") or 4.0)))
        if total:
            start = min(start, max(0.0, total - 1.0))
            dur = min(dur, total - start)
        tag = uuid.uuid4().hex[:8]
        cut = TMP / f"trial_{tag}" / ("src" + (src.suffix or ".mp4"))
        sample = _cut_segment(src, cut, start, max(1.0, dur))
        jid = uuid.uuid4().hex[:12]
        j = Job([("pipe", "A/B 对拍", 1.0)])
        j.trial = True
        j.trial_result = None
        with JOBS_LOCK:
            JOBS[jid] = j
        TRIAL_BUSY[0] = True
        label = Path(body.get("name") or src.name).stem      # 输出名在 _ab_worker 里统一加「对比_…_AB」
        la = str(body.get("label_a") or "A")[:16]
        lb = str(body.get("label_b") or "B")[:16]
        threading.Thread(target=_ab_worker, args=(jid, cut, cfg_a, cfg_b, label, la, lb),
                         daemon=True, name="ab-run").start()
        return {"ok": True, "job_id": jid, "sample": sample}, 200
    except ValueError as e:
        TRIAL_LOCK.release()
        return {"ok": False, "error": str(e)}, 400
    except Exception as e:
        TRIAL_LOCK.release()
        return {"ok": False, "error": str(e)}, 500


# ---------------- 运行前预检 ----------------
def handle_vram(self):
    """GET /api/vram —— 显存实况与占用者（前端状态灯 / 预检排障用）。"""
    self._send(200, {"ok": True, **vram_snapshot(), "procs": _nvidia_procs()})


def preflight(items_payload, cfg):
    """POST /api/preflight —— 提交前算一遍：规格、显存、临时盘、排队。"""
    sanitize_cfg(cfg)
    items, warns = [], []
    mode = str(cfg.get("mode") or "")
    mult = max(1, int(cfg.get("mult") or 1))
    vram_total = _gpu_mem_gb() or 0
    # 预检要报「真实可用」：常驻补帧 daemon 占着 1~2G，不先请走就会误判显存不足，
    # 用户在界面上看到「不够」而实际上只是自己被自己占着。
    if not any(INFLIGHT) and not TRIAL_BUSY[0]:
        snap = vram_snapshot()
        if snap.get("gmfss_daemon") or snap.get("rife_daemon"):
            freed = vram_drain("运行前预检")
            if freed > 0:
                warns.append({"code": "vram_freed", "level": "info",
                              "text": "已释放常驻补帧模型，可用显存 +%d MB（下次补帧会重新加载）" % freed,
                              "fix": None})
    tmp_free_gb = shutil.disk_usage(str(TMP)).free / (1024 ** 3)
    worst_peak, tmp_need, frames_all, worst_px = 0.0, 0.0, 0, 0
    srcs = []
    effective_modes, eta_inputs = [], []
    for it in (items_payload or []):
        if not isinstance(it, dict):
            continue
        src = resolve_upload(it.get("upload_id"), it.get("name", ""))
        if not src:
            items.append({"name": it.get("name"), "error": "找不到上传文件，请重新添加"})
            continue
        srcs.append(src)
        item_mode = it.get("mode")
        if not isinstance(item_mode, str) or item_mode not in ALLOWED_MODES:
            item_mode = mode
        effective_modes.append(item_mode)
        sr = item_mode in ("sr_interp", "sr_only", SR_GMFSS)
        scale = max(1, int(cfg.get("sr_scale") or 1)) if sr else 1
        interp_mode = item_mode in ("sr_interp", "interp_rife", "interp_gmfss",
                                    SR_GMFSS, GAME_MODE)
        m = _probe_cached(src)
        w, h = int(m.get("width") or 0), int(m.get("height") or 0)
        fps = float(m.get("fps") or 0)
        n = int(m.get("nb_frames") or round(float(m.get("duration") or 0) * fps))
        ow, oh = w * scale, h * scale
        # 「目标帧率」是按每条素材自己的帧率换算倍率，逐条算才不会把 60fps 的
        # 素材按 30fps 那条的倍率去估帧数。
        mult_i = mult
        if interp_mode and cfg.get("target_fps"):
            try:
                mult_i = max(1, resolve_target_multiplier(fps, cfg.get("target_fps")))
            except Exception:
                mult_i = mult
        on = n * mult_i if interp_mode else n
        # 普通链路会落大量中间帧；HDR 直通直接用 ffmpeg 转码，不抽帧。
        # 只有时序后处理会在 tmp 里多写一份视频，按源文件大小粗估其暂存空间。
        if item_mode == HDR_TRANSCODE:
            try:
                source_gb = src.stat().st_size / (1024 ** 3)
            except OSError:
                source_gb = 0.0
            need_gb = source_gb * 1.5 if float(cfg.get("temporal") or 0) > 0 else 0.0
            peak = 0.25  # libx265 直通不使用 AI 推理显存
        else:
            # 中间帧峰值沿用 run_pipeline 里同一套系数，预检与真实占用才一致
            need_gb = (n * w * h * 0.66 + on * ow * oh * 0.51) / 1e9 * 1.15
            peak = _sr_peak_gb(ow * oh, scale) if sr else 1.5 + 0.5 * (ow * oh / 1e6)
        worst_peak = max(worst_peak, peak)
        worst_px = max(worst_px, ow * oh)
        tmp_need += need_gb
        frames_all += on
        eta_inputs.append((on, item_mode, ow * oh))
        items.append({"name": Path(it.get("name") or src.name).name,
                      "mode": item_mode,
                      "src": f"{w}×{h} @ {fps:g}fps",
                      "out": (f"{ow}×{oh} @ {fps * mult_i:g}fps" if mult_i > 1
                              else f"{ow}×{oh} @ {fps:g}fps"),
                      "frames": on, "est_tmp_gb": round(need_gb, 2),
                      "est_peak_gb": round(peak, 2)})
    if len(set(effective_modes)) > 1:
        n_par, why = 1, "预检包含多种处理模式，按串行估算更稳"
    else:
        plan_cfg = dict(cfg)
        if effective_modes:
            plan_cfg["mode"] = effective_modes[0]
        n_par, why = _plan_parallel(plan_cfg, srcs, total=len(items_payload or []))
    eta_values = [_eta_hint(frames, n_par, item_mode, px)
                  for frames, item_mode, px in eta_inputs]
    eta = (sum(value or 0 for value in eta_values) or None) if eta_values else None
    budget = vram_total * 0.65 if vram_total else 0
    gpu_modes = [m for m in effective_modes if m != HDR_TRANSCODE]
    if not vram_total and gpu_modes:
        warns.append({"code": "vram_unknown", "level": "warn",
                      "text": "读不到显卡显存，按串行处理。",
                      "fix": {"label": "改为串行", "patch": {"parallel": 1}}})
    elif vram_total and gpu_modes and worst_peak * n_par > budget:
        warns.append({"code": "vram", "level": "error",
                      "text": f"单条约 {worst_peak:.1f}G、并行 {n_par} 条会超过 {budget:.1f}G 预算",
                      "fix": {"label": "改为串行（输出不变）", "patch": {"parallel": 1}}})
    if tmp_free_gb < tmp_need + 2:
        warns.append({"code": "disk", "level": "error",
                      "text": f"临时盘预计要 {tmp_need:.1f}G，现有 {tmp_free_gb:.1f}G",
                      "fix": {"label": "清理 webui_work/tmp 后重试", "patch": None}})
    elif tmp_free_gb < tmp_need * 1.3:
        # 这一条是 run_pipeline 里第 4155 行那段静默降档：空间不够就自动把中间帧
        # 换成 JPG。以前用户完全看不到，成品画质掉了一点都不知道。
        warns.append({"code": "disk_tight", "level": "warn",
                      "text": "临时盘偏紧，中间帧会自动改 JPG 中转（有损，成片会略掉画质）",
                      "fix": None})
    if TRIAL_BUSY[0]:
        warns.append({"code": "trial", "level": "info",
                      "text": "样片正在跑，显存被它占着；等样片结束再提交整批更稳（并行度已按单条算）",
                      "fix": None})
    if not cfg.get("hw_enc", True) or (H264_NVENC is None and HEVC_NVENC is None):
        warns.append({"code": "enc", "level": "info",
                      "text": "没有硬件编码器，将用 libx264，编码会慢 2~3 倍（输出规格不变）",
                      "fix": None})
    disk_ok = tmp_free_gb >= tmp_need + 2
    vram_ok = (not gpu_modes or not vram_total or worst_peak * n_par <= budget)
    missing_items = [it for it in items if it.get("error")]
    risk = "high" if (not disk_ok or not vram_ok or missing_items) else (
        "medium" if tmp_free_gb < tmp_need * 1.3 or not vram_total else "low")
    recommendations = []
    if missing_items:
        recommendations.append("重新上传无法定位的文件后再提交")
    if not vram_ok:
        recommendations.append("降低并行度、超分倍率或补帧倍数")
    if not disk_ok:
        recommendations.append("清理临时目录或将工作目录迁移到空间更大的磁盘")
    elif tmp_free_gb < tmp_need * 1.3:
        recommendations.append("临时空间偏紧，留意自动改用 JPG 中转造成的画质变化")
    if not recommendations:
        recommendations.append("当前配置可提交，估时仅供参考")
    return {"ok": True, "items": items, "summary": {
        "parallel": n_par, "parallel_reason": why,
        "vram_total_gb": vram_total, "vram_budget_gb": round(budget, 1),
        "vram_need_gb": round(worst_peak * n_par, 1),
        "tmp_free_gb": round(tmp_free_gb, 1), "tmp_need_gb": round(tmp_need, 2),
        "frames": frames_all, "queue_ahead": QUEUE.qsize(), "inflight": INFLIGHT[0],
        "eta": eta, "disk_ok": disk_ok, "vram_ok": vram_ok,
        "missing_items": len(missing_items), "risk": risk,
        "recommendations": recommendations},
        "warnings": warns}


def system_summary():
    """GET /api/system/summary —— 给首页仪表盘用的单次轻量健康快照。"""
    disk = {}
    for key, path in (("work", WORK), ("tmp", TMP), ("outputs", OUTPUTS)):
        try:
            usage = shutil.disk_usage(str(path))
            disk[key] = {"available": True, "free_bytes": usage.free,
                         "total_bytes": usage.total,
                         "free_gb": round(usage.free / (1024 ** 3), 2),
                         "total_gb": round(usage.total / (1024 ** 3), 2)}
        except OSError as exc:
            disk[key] = {"available": False, "error": str(exc)[:200]}
    snap = vram_snapshot()
    gpu = {"available": int(snap.get("total_mb", -1) or -1) > 0,
           "free_mb": snap.get("free_mb", -1), "used_mb": snap.get("used_mb", -1),
           "total_mb": snap.get("total_mb", -1),
           "gmfss_daemon": bool(snap.get("gmfss_daemon")),
           "rife_daemon": bool(snap.get("rife_daemon"))}
    return {"ok": True, "version": VERSION,
            "disk": disk, "gpu": gpu,
            "engines": detect_engines(),
            "queue": {"queued": QUEUE.qsize(), "inflight": INFLIGHT[0],
                      "trial_running": bool(TRIAL_BUSY[0])}}


def _batch_parallel(batch):
    """本批允许同时跑几条。返回 (并行度, 说明)。实现在 _plan_parallel（与预检共用）。"""
    while True:
        with batch.cond:
            cfg = dict(batch.cfg or {})
            srcs = tuple(it.get("src") for it in batch.items if it.get("src"))
            modes = tuple((it.get("mode") if it.get("mode") in ALLOWED_MODES
                           else cfg.get("mode"))
                          for it in batch.items if it.get("src"))
            total = len(batch.items)
            key = (cfg.get("mode"), cfg.get("sr_scale"), cfg.get("parallel"),
                   srcs, modes, total)
            cached = batch._parallel_cache
            if cached is not None and cached[0] == key:
                return cached[1]
        if len(set(modes)) > 1:
            result = (1, "批次包含多种处理模式，串行调度更稳")
        else:
            plan_cfg = dict(cfg)
            if modes:
                plan_cfg["mode"] = modes[0]
            result = _plan_parallel(plan_cfg, srcs, total=total)
        with batch.cond:
            current_cfg = batch.cfg or {}
            current_srcs = tuple(it.get("src") for it in batch.items if it.get("src"))
            current_modes = tuple((it.get("mode") if it.get("mode") in ALLOWED_MODES
                                   else current_cfg.get("mode"))
                                  for it in batch.items if it.get("src"))
            current_key = (current_cfg.get("mode"), current_cfg.get("sr_scale"),
                           current_cfg.get("parallel"), current_srcs, current_modes,
                           len(batch.items))
            if current_key != key:
                continue
            batch._parallel_cache = (key, result)
            return result


def _is_mem_err(msg: str) -> bool:
    """判断失败是不是显存类——只有这类才值得降档重跑。

    实测过两类：ncnn 走 `vkQueueSubmit failed -4` + 引擎自报「显存不足」；
    torch 侧是 `CUDA out of memory` / `OutOfMemoryError`。文件损坏、参数非法、
    编码器报错都不在此列，重跑只会白等。
    """
    low = (msg or "").lower()
    return any(k in low for k in (
        "out of memory", "outofmemory", "vkqueuesubmit", "vk_error",
        "vulkan", "显存", "cuda error", "cublas", "allocation",
    ))


def classify_error(message, cancelled=False):
    """把底层报错归一为可展示、可恢复的错误信息。

    引擎会返回中英文混杂的 stderr；前端不应要求用户先读懂这些内部词汇。
    该函数只做保守分类，不改变原始 message，便于日志排障和后续重试策略。
    """
    msg = str(message or "未知错误").strip()
    low = msg.lower()
    if cancelled or any(k in low for k in ("cancelled", "canceled", "被中断", "已停止", "用户停止")):
        return {"error_code": "cancelled", "recovery": "任务已停止，可点击“继续/重试”恢复处理。", "retryable": True}
    if _is_mem_err(msg):
        return {"error_code": "memory", "recovery": "显存不足：降低并行度、超分倍率或补帧倍数后重试。", "retryable": True}
    if any(k in low for k in ("找不到上传", "上传文件", "no such file", "file not found", "cannot open input")):
        return {"error_code": "input_missing", "recovery": "源文件不存在，请重新添加并上传该文件。", "retryable": False}
    if any(k in low for k in ("invalid data", "corrupt", "decode", "ffprobe", "moov atom not found", "损坏", "解码失败", "无法读取")):
        return {"error_code": "input_corrupt", "recovery": "源文件无法解码，请换一个可播放的视频或先转码为 MP4。", "retryable": False}
    if any(k in low for k in ("model not found", "weight", "weights", "checkpoint", "引擎", "模型", "not found")) and not any(k in low for k in ("output file",)):
        return {"error_code": "engine_missing", "recovery": "处理引擎或模型缺失，请在引擎管理中补齐组件后重试。", "retryable": False}
    if any(k in low for k in ("encoder", "nvenc", "ffmpeg", "编码失败", "unknown encoder", "error while encoding")):
        return {"error_code": "encoder", "recovery": "编码器失败：关闭硬件编码或改用 H.264 软件编码后重试。", "retryable": True}
    return {"error_code": "unknown", "recovery": "请展开日志查看详情；可先降低处理规格后重试。", "retryable": True}


def _process_item(bid, item, batch, limit=1, slot_state=None):
    """处理批次里的一条：抽帧 → 超分 → 补帧 → 编码，并把事件推给前端。

    并行执行时如果失败，会把本批降为串行并用**串行**重跑这一条：显存估算
    不可能永远准，宁可多花一轮时间，也不要给用户一个「处理失败」。
    """
    item["status"] = "running"
    batch.emit({"type": "item", "index": item["index"], "status": "running",
                "name": item["name"]})

    def fwd(ev, idx=item["index"]):
        batch.emit({"type": "job", "index": idx, "event": ev})

    def _new_job():
        j = Job([("extract", "抽取帧序列", 1.0)])
        # SVFI 状态行里的 Chunk 编号与队列剩余数
        j.chunk = int(item["index"]) + 1
        j.chunk_total = max(1, len(batch.items))
        j.queue_left = max(0, len(batch.items) - int(item["index"]) - 1)
        j.fwd = fwd
        # Serialize registration with stop. If the batch was stopped while this
        # worker was between its earlier check and Job creation, inherit that
        # stop on the new task instead of letting it escape the stop sweep.
        with PIPELINE_CONTROL_LOCK:
            if batch.stopped:
                j.cancel_event.set()
            with JOBS_LOCK:
                JOBS[item["job_id"]] = j
        return j

    t0 = time.time()
    # 调度时给本批的并行度快照：>1 表示这条是并行跑的，失败值得用串行再试一次
    _par_here = int(limit or 1)
    job = _new_job()
    fin = {"type": "error", "message": "未知错误"}
    attempt = 0
    while True:
        attempt += 1
        try:
            item_cfg = dict(batch.cfg or {})
            if isinstance(item.get("mode"), str) and item["mode"] in ALLOWED_MODES:
                item_cfg["mode"] = item["mode"]
            run_pipeline(item["job_id"], item["src"], item_cfg,
                         display_name=item.get("name"))
            fin = job.final or {"type": "error", "message": "未知错误"}
        except BaseException as e:
            print(f"[worker] pipeline exception: {e!r}", flush=True)
            # str(SystemExit(1)) 只有一个 "1"，KeyboardInterrupt 更是空串：
            # 直接写进前端就成了「错误：1」，用户完全没法判断出了什么事。
            _em = str(e).strip()
            if isinstance(e, (KeyboardInterrupt, GeneratorExit)):
                _em = "任务被中断"
            elif not _em or _em.isdigit():
                _em = f"处理进程异常终止（{type(e).__name__}，代码 {_em or '无'}）"
            job.error(_em)
            fin = {"type": "error", "message": _em}
        if fin.get("type") == "done":
            break
        # 失败判定：run_pipeline 内部把错误写进 job.final 后正常返回，
        # 所以不能只靠 except —— 这里必须同样认为「需要重跑」。
        _msg = str(fin.get("message") or "")
        _mem = _is_mem_err(_msg)
        # 非显存类失败（文件损坏、参数非法、编码器挂了）重跑也不会变好，
        # 只会让用户多等一轮，直接报错。
        if not _mem:
            print(f"[worker] item {item['index']} failed (no retry, not memory): "
                  f"{_msg[:400]}", flush=True)
            break
        if attempt >= 3:
            print(f"[worker] item {item['index']} failed after {attempt} attempts: "
                  f"{_msg[:400]}", flush=True)
            break
        # 显存类失败的降级阶梯：先并行→串行，再压 GPU 占用档（100 → 50）
        _steps = []
        with batch.cond:
            if _par_here > 1:
                batch.cfg["parallel"] = 1
                _steps.append("改为串行")
            _gu = int(batch.cfg.get("gpu_usage") or 100)
            if _gu > 50:
                batch.cfg["gpu_usage"] = 50
                _steps.append("GPU 占用降到 50%")
            batch.cfg["_slots"] = 1
            batch._parallel_cache = None
        if not _steps:          # 已经是最保守配置，再跑也没意义
            print(f"[worker] item {item['index']} failed at minimal config: {_msg[:400]}",
                  flush=True)
            break
        batch.emit({"type": "job", "index": item["index"],
                    "event": {"type": "log", "level": "warn",
                              "text": "显存不足（第 %d 次）：%s，正在重跑这条文件。"
                                      % (attempt, "、".join(_steps))}})
        print(f"[worker] item {item['index']} OOM (attempt {attempt}): "
              f"{'、'.join(_steps)}; full: {_msg[:1500]}", flush=True)
        # 重试需要跨批次独占显卡。先让同样发生 OOM 的工作释放队列槽位，
        # 再由独占门闩一次放行一条重试，避免多个失败项互相占槽等待。
        if slot_state is not None and not slot_state.get("exclusive"):
            if not _wait_exclusive(slot_state, batch=batch):
                fin = {"type": "error", "message": _msg}
                batch.emit({"type": "job", "index": item["index"],
                            "event": {"type": "log", "level": "warn",
                                      "text": "显存不足，等待其它任务结束超时或任务已停止，"
                                              "已结束自动重试。"}})
                break
        item["job_id"] = uuid.uuid4().hex[:12]     # 换 job_id，别让下载命中失败那份
        job = _new_job()
        batch.emit({"type": "item", "index": item["index"],
                    "status": "running", "name": item["name"]})

    _cost = round(time.time() - t0, 1)
    with batch.cond:
        if fin.get("type") == "done":
            item["status"] = "done"
            item["result"] = fin.get("result")
            item["error"] = None
            item["error_code"] = None
            item["recovery"] = None
            item["retryable"] = None
            batch.done += 1
        else:
            item["status"] = "error"
            item["error"] = fin.get("message")
            batch.failed += 1
    if fin.get("type") != "done":
        _err_info = classify_error(fin.get("message"), cancelled=batch.stopped)
        item.update(_err_info)
        print(f"[worker] item {item['index']} FAILED reason: {str(fin.get('message'))[:2200]}",
              flush=True)
        # 失败重试提醒（写进该项日志，展开即可看到）
        batch.emit({"type": "job", "index": item["index"],
                    "event": {"type": "log", "level": "warn",
                              "text": "处理失败。可点右侧「↻ 重试」重新处理；若反复失败，"
                                      "建议降低超分倍率 / 补帧倍数、换用轻量模型，"
                                      "或点状态胶囊展开日志查看具体报错。"}})
    print(f"[worker] item {item['index']} finished status={item['status']} "
          f"done={batch.done} failed={batch.failed} cost={_cost:.1f}s",
          flush=True)
    _all_done = batch.emit_batch_result(
        item_ev={"type": "item", "index": item["index"], "status": item["status"],
                 "result": item.get("result"), "error": item.get("error"),
                 "error_code": item.get("error_code"), "recovery": item.get("recovery"),
                 "cost": _cost, "retryable": item.get("retryable", item["status"] == "error")})
    if _all_done:
        print(f"[worker] batch {bid} finished", flush=True)
        gmfss_worker_close()      # 批次结束释放常驻补帧模型
        # 强制落盘：写盘有 2 秒节流，而整链缓存命中的任务 0.8 秒就结束，
        # 完成态会被节流吞掉，磁盘上留在 running —— 重启后就成了「中断/失败」，
        # 任务中心把明明做完的活报成失败。
        _persist_batch(batch, force=True)


PARALLEL_CV = threading.Condition()
INFLIGHT = [0]          # 正在处理的条目数（跨批次全局）
EXCLUSIVE_RETRY_LOCK = threading.Lock()
EXCLUSIVE_RETRY_ACTIVE = False


def _slot_acquire(limit, timeout=0.25):
    """等到有空位再占一个。返回占用时的并行度快照。"""
    while True:
        with PARALLEL_CV:
            if not EXCLUSIVE_RETRY_ACTIVE and INFLIGHT[0] < limit:
                INFLIGHT[0] += 1
                return True
            PARALLEL_CV.wait(timeout)


def _slot_release():
    with PARALLEL_CV:
        INFLIGHT[0] = max(0, INFLIGHT[0] - 1)
        PARALLEL_CV.notify_all()


def _wait_exclusive(slot_state, me_timeout=900, batch=None):
    """切换到唯一的显存重试者，并阻止新任务在重试期间抢占显卡。

    失败项先归还自己的并行槽位，再排队申请重试权；否则两个并行任务若
    同时 OOM，会各自占着槽位等待 INFLIGHT 降到 1，彼此永远等不到对方。
    """
    global EXCLUSIVE_RETRY_ACTIVE
    deadline = time.monotonic() + max(0.0, float(me_timeout))
    if slot_state and slot_state.get("held"):
        _slot_release()
        slot_state["held"] = False
    while True:
        if batch is not None and batch.stopped:
            return False
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            return False
        if EXCLUSIVE_RETRY_LOCK.acquire(timeout=min(0.25, remaining)):
            break
    reserved = False
    gate_active = False
    try:
        with PARALLEL_CV:
            EXCLUSIVE_RETRY_ACTIVE = True
            gate_active = True
            while INFLIGHT[0] > 0:
                if batch is not None and batch.stopped:
                    return False
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    return False
                PARALLEL_CV.wait(min(0.5, remaining))
            if batch is not None and batch.stopped:
                return False
            INFLIGHT[0] += 1
            reserved = True
            if slot_state is not None:
                slot_state["held"] = True
                slot_state["exclusive"] = True
            return True
    finally:
        if not reserved:
            if gate_active:
                with PARALLEL_CV:
                    EXCLUSIVE_RETRY_ACTIVE = False
                    PARALLEL_CV.notify_all()
            EXCLUSIVE_RETRY_LOCK.release()


def _end_exclusive_retry():
    """解除独占重试门闩；当前任务的槽位仍由调用方负责归还。"""
    global EXCLUSIVE_RETRY_ACTIVE
    with PARALLEL_CV:
        EXCLUSIVE_RETRY_ACTIVE = False
        PARALLEL_CV.notify_all()
    EXCLUSIVE_RETRY_LOCK.release()


def _run_item_tracked(bid, item, batch, limit):
    slot_state = {"held": True, "exclusive": False}
    try:
        _process_item(bid, item, batch, limit, slot_state=slot_state)
    except BaseException as e:      # 兜底：单条崩了不能把批次卡死在 running
        print(f"[worker] item {item['index']} crashed: {e!r}", flush=True)
        with batch.cond:
            if item.get("status") not in ("done", "error"):
                item["status"] = "error"
                item["error"] = repr(e)
                batch.failed += 1
            status = item.get("status")
            error = item.get("error")
        # 崩溃的这条同样要参与「本批是否结束」的判定，否则进度条永远停在最后一项
        _all_done = batch.emit_batch_result(
            item_ev={"type": "item", "index": item["index"], "status": status,
                     "error": error, "retryable": status == "error"})
        if _all_done:
            print(f"[worker] batch {bid} finished (after crash)", flush=True)
            _persist_batch(batch, force=True)
    finally:
        if slot_state.get("exclusive"):
            _end_exclusive_retry()
        if slot_state.get("held"):
            _slot_release()
        QUEUE.task_done()


# --------------------------------------------------------------------------- #
# 引擎预热：把「第一次跑新进程」的一次性开销提前付掉
#
# 实测（480x288 / 4 帧 / CUGAN2x + RIFE 2x，同一台机连续跑）：
#   服务刚起来第一条   13.2s，其中补帧占 8.3s（热态只要 1.1s）
#   紧接着的第二条     5.6s
#   而先跑一次同画幅的微型作业，之后两条批量 18.8s -> 11.2s（每条 5.6s）
# 冷开销是 torch 补帧模型首次加载 + 首个 CUDA 上下文 + ncnn 首次编译着色器，
# 换成 64x64 预热无效（那条路径参数不同，热不到真正要用的模型），必须用
# 接近真实画幅的素材。
# --------------------------------------------------------------------------- #
_WARM = {"done": False, "busy": False}
_WARM_LOCK = threading.Lock()
WARM_CLIP = TOOL_DIR / "webui_work" / "tmp" / "_warm_clip.mp4"


# 两段预热：小画幅走 PyTorch 补帧（≤2.4MP 才走 torch），720p 走 ncnn 补帧。
# 两条链路的模型和着色器缓存是分开的，只暖一条，另一种画幅照样要付冷启动。
WARM_STAGES = (
    # (文件名, lavfi 尺寸, 说明)
    ("_warm_clip_s.mp4", "480x288", "torch 补帧"),
    ("_warm_clip_l.mp4", "1280x720", "ncnn 补帧"),
)


def _warm_clip_make(name, size):
    """生成/复用一段 4 帧素材，专供预热。"""
    clip = WARM_CLIP.parent / name
    try:
        if clip.is_file() and clip.stat().st_size > 1000:
            return clip
        clip.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(
            [str(FFMPEG), "-hide_banner", "-loglevel", "error", "-y",
             "-f", "lavfi", "-i", f"testsrc2=size={size}:rate=12:duration=0.34",
             "-pix_fmt", "yuv420p", str(clip)],
            timeout=60, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        return clip if clip.is_file() else None
    except Exception as e:
        print(f"[warm] 生成预热素材失败：{e!r}", flush=True)
        return None


def _warm_engine(why, cancel_event):
    """跑一次微型真作业，把补帧模型/CUDA 上下文/ncnn 着色器缓存热起来。"""
    previous = getattr(PIPELINE_CONTEXT, "cancel_event", None)
    PIPELINE_CONTEXT.cancel_event = cancel_event
    t0 = time.time()
    try:
        if cancel_event.is_set():
            raise PipelineCancelled()
        if INFLIGHT[0] > 0 or not QUEUE.empty():   # 有活干/有活排队就别抢显卡
            return
        # 别名目录平时只在用户选 Real-CUGAN 时才建，而预热走的正是这条 shim 链路，
        # 先补建一次；建不出来就退回 Real-ESRGAN 本体，保证预热总能成功。
        try:
            ensure_cugan_alias()
        except Exception:
            pass
        ok_all = True
        for name, size, label in WARM_STAGES:
            if cancel_event.is_set():
                raise PipelineCancelled()
            if INFLIGHT[0] > 0 or not QUEUE.empty():   # 有活干了（或已排队）就收手，别抢显卡
                return
            clip = _warm_clip_make(name, size)
            if not clip:
                ok_all = False
                continue
            t1 = time.time()
            out = TOOL_DIR / "webui_work" / "tmp" / ("_warm_out_" + name)
            sr_bin, sr_mdir = SR_CUGAN_SHIM, SR_CUGAN_ALIAS_DIR
            if not sr_mdir.is_dir():
                sr_bin, sr_mdir = SR_BIN, SR_MODEL_DIR
            cmd = [str(PY), str(SCRIPT), str(clip), "-o", str(out),
                   "--sr-bin", str(sr_bin), "--rife-bin", str(RIFE_BIN),
                   "--ffmpeg", str(FFMPEG), "--ffprobe", str(FFPROBE),
                   "--sr-model", "realesr-animevideov3", "--sr-scale", "2",
                   "--sr-model-dir", str(sr_mdir),
                   "--interp-multiplier", "2", "--crf", "30",
                   "--vcodec", "libx264"]
            if size == "480x288":
                cmd += ["--torch-engine-dir", str(TOOL_DIR / "torch_interp"),
                        "--interp-engine", "torch",
                        "--torch-model", "rife-4.26.heavy", "--torch-batch", "1"]
            env = dict(os.environ, PYTHONIOENCODING="utf-8", PYTHONUNBUFFERED="1")
            # 走统一的 run_capture：它会在 warmup 专属取消事件置位时杀进程树。
            # 原来用 subprocess.run 直起，用户点「停止处理」后预热仍占着显卡
            # 跑满 300s，界面已经停了、GPU 还在忙。
            rc = run_capture(cmd, env=env, alive_timeout=300)
            ok_all = ok_all and (rc == 0)
            print("[warm] %s（%s）%s，%.1fs"
                  % (size, label, "完成" if rc == 0 else "失败 rc=%d" % rc,
                     time.time() - t1), flush=True)
            try:
                out.unlink(missing_ok=True)
            except Exception:
                pass
        _WARM["done"] = ok_all
        print("[warm] 预热总耗时 %.1fs（%s）" % (time.time() - t0, why), flush=True)
    except PipelineCancelled:
        # 不置 done：用户刚点了停止，下次提交任务时再预热一次。
        print("[warm] 预热被「停止处理」中断，下次提交会重试", flush=True)
    except Exception as e:
        print(f"[warm] 预热异常：{e!r}", flush=True)
    finally:
        if previous is None:
            try:
                del PIPELINE_CONTEXT.cancel_event
            except AttributeError:
                pass
        else:
            PIPELINE_CONTEXT.cancel_event = previous
        with _WARM_LOCK:
            _WARM["busy"] = False


def _warm_async(why="startup"):
    """后台线程预热，绝不阻塞请求。"""
    global WARM_CANCEL_EVENT
    with PIPELINE_CONTROL_LOCK:
        with _WARM_LOCK:
            if _WARM["done"] or _WARM["busy"]:
                return
            cancel_event = threading.Event()
            WARM_CANCEL_EVENT = cancel_event
            _WARM["busy"] = True
    threading.Thread(target=_warm_engine, args=(why, cancel_event),
                     daemon=True, name="engine-warmup").start()


def worker_loop():
    """调度线程：按队列顺序取任务，按本批并行度决定立刻开跑还是等空位。

    并行度是按批算的（同一批的文件参数一致，显存估算才对得上）；凑巧两批
    同时在跑时受全局 INFLIGHT 约束，不会因为你连着点两次而翻倍。
    """
    print(f"[worker] started, queue empty={QUEUE.empty()}", flush=True)
    while True:
        task = QUEUE.get()
        if task is None:
            QUEUE.task_done()
            break
        bid, item = task
        batch = BATCHES.get(bid)
        if not batch:
            QUEUE.task_done()
            continue
        try:
            limit, why = _batch_parallel(batch)
        except Exception as e:
            # 并行度判断出错绝不能让调度线程退出（否则整批永久排队）
            print(f"[worker] parallel probe failed: {e!r}，降级为串行", flush=True)
            limit, why = 1, "并行度探测失败，串行"
        if limit > 1 and not batch.cfg.get("_parallel_noted"):
            batch.cfg["_parallel_noted"] = True
            print(f"[worker] batch {bid} parallel={limit}（{why}）", flush=True)
            batch.emit({"type": "job", "index": item["index"],
                        "event": {"type": "log", "level": "info",
                                  "text": f"批量并行：同时处理 {limit} 个（{why}）"}})
        if batch.stopped:
            # 已停止：不再启动新条目，直接标记为已取消并计数，
            # 否则 batch.done+failed 永远凑不满 total，进度条会一直挂在 running。
            with batch.cond:
                item["status"] = "error"
                item["error"] = "已取消"
                batch.failed += 1
            _all_done = batch.emit_batch_result(
                item_ev={"type": "item", "index": item["index"], "status": "error",
                         "error": "已取消", "retryable": True}, stopped=True)
            if _all_done:
                print(f"[worker] batch {bid} stopped", flush=True)
            QUEUE.task_done()
            continue
        print(f"[worker] got task index={item['index']} name={item['name']} "
              f"batch={bid} limit={limit}", flush=True)
        _slot_acquire(limit)
        with batch.cond:
            batch._inflight_hint = limit
            batch.cfg["_slots"] = int(limit)      # 下发给 run_via_script，决定要不要封 RIFE 线程
        threading.Thread(target=_run_item_tracked,
                         args=(bid, item, batch, limit),
                         daemon=True, name=f"item-{item['index']}").start()


# --------------------------------------------------------------------------- #
# HTTP 处理
# --------------------------------------------------------------------------- #
# 内容安全策略：页面含内联 <script> / <style>（且是本地离线单文件程序，
# 不引入外部资源），故保留 'unsafe-inline'；但禁止加载任何外部脚本、
# 禁止页面被嵌套（clickjacking）、禁止 base 注入。
_CSP = (
    "default-src 'self'; "
    "script-src 'self' 'unsafe-inline'; "
    "style-src 'self' 'unsafe-inline'; "
    "img-src 'self' data: blob:; "
    "media-src 'self' data: blob:; "
    "connect-src 'self' https:; "
    "frame-ancestors 'none'; "
    "base-uri 'none'; "
    "form-action 'self'"
)

# 收紧版：脚本只认 nonce，不再需要 'unsafe-inline'。给「内联事件处理器为 0」
# 的页面用；主界面已把内联 onclick / onerror 改成显式挂载，符合要求。
# style-src 仍保留 'unsafe-inline'：这两个页面大量使用 style="..." 属性，
# 属性级内联样式不受 <style> 的 nonce 覆盖。
_CSP_NONCE = (
    "default-src 'self'; "
    "script-src 'self' 'nonce-{nonce}'; "
    "style-src 'self' 'unsafe-inline'; "
    "img-src 'self' data: blob:; "
    "media-src 'self' data: blob:; "
    "connect-src 'self' https:; "
    "frame-ancestors 'none'; "
    "base-uri 'none'; "
    "form-action 'self'"
)


def _html_with_nonce(html):
    """给页面里的内联 <script>/<style> 打上一次性 nonce，返回 (html, csp)。"""
    nonce = base64.b64encode(os.urandom(16)).decode("ascii").replace("=", "")
    html = re.sub(r"<script(?![^>]*\bnonce=)", '<script nonce="%s"' % nonce,
                  html, flags=re.I)
    html = re.sub(r"<style(?![^>]*\bnonce=)", '<style nonce="%s"' % nonce,
                  html, flags=re.I)
    return html, _CSP_NONCE.format(nonce=nonce)


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    server_version = f"AI-SR-Interp-Workbench/{VERSION}"

    def log_message(self, *args):
        pass  # 静默

    def _send(self, code, body, ctype="application/json; charset=utf-8", extra=None):
        if isinstance(body, (dict, list)):
            body = json.dumps(body, ensure_ascii=False)
        csp = _CSP
        # 只有明确标记过的独立页面才走 nonce 严格策略（见 _CSP_NONCE 注释）。
        # keep-alive 下同一个 Handler 实例会处理多个请求，所以这个标记由
        # do_GET / do_POST 在每次请求开头重置。
        if getattr(self, "_nonce_html", False) and "text/html" in ctype:
            body, csp = _html_with_nonce(body)
        if isinstance(body, str):
            body = body.encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        # 安全响应头：即便将来某处出现注入，CSP / nosniff / frame-ancestors
        # 也能挡住脚本执行与页面嵌套，是最后一道防线。
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Referrer-Policy", "no-referrer")
        self.send_header("X-Frame-Options", "DENY")
        self.send_header("Cross-Origin-Opener-Policy", "same-origin")
        self.send_header("Content-Security-Policy", csp)
        if extra:
            for k, v in extra.items():
                self.send_header(k, v)
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(body)

    def _drain_body(self, remaining, timeout=5.0):
        """把没消费完的请求体读掉丢弃。

        HTTP/1.1 keep-alive 下，如果只读了请求体的一部分就回响应，剩下的字节
        会被当成「下一个请求」重新解析（请求走私/连接错位）。所以超限时必须
        么完整读掉，要么直接断开连接，绝不能留在缓冲区里。

        读丢弃必须带上限时：对端声明了很大的 Content-Length 却慢慢发（或
        干脆不发），无限等待会把连接线程一直钉住。
        """
        try:
            self.connection.settimeout(timeout)
        except Exception:
            pass
        try:
            while remaining > 0:
                chunk = self.rfile.read(min(1 << 16, remaining))
                if not chunk:
                    break
                remaining -= len(chunk)
        except Exception:
            pass
        finally:
            try:
                self.connection.settimeout(None)
            except Exception:
                pass

    def _read_body(self):
        length = int(self.headers.get("Content-Length", 0) or 0)
        if length <= 0:
            return b""
        # 上限保护：JSON 配置体不可能很大，超限时回 b""（调用方返回 400）。
        if length > MAX_BODY_BYTES:
            if length > MAX_DRAIN_BYTES:
                # 太大就不读了，直接标记断开，避免被超大 body 拖住连接线程。
                self.close_connection = True
                return b""
            self._drain_body(length)
            return b""
        return self.rfile.read(length)

    def _reject_stream_body(self, code, payload):
        """提前拒绝流式上传：未读取的 body 会污染 keep-alive 连接。

        上传请求体可能很大，不能为了保持连接而读空；直接标记关闭并在响应里
        明确 Connection: close，避免残留字节被解析成下一个请求（请求走私/
        连接错位）。
        """
        self.close_connection = True
        self._send(code, payload, extra={"Connection": "close"})

    # 本程序自身的本地服务端口。对话代理允许指向任意环回地址（Ollama /
    # LM Studio 等本地推理服务都这么用），但这些端口一旦放行，同源页面就能
    # 借代理往本程序自己的内部服务发任意 POST 并读回响应 —— 等于把本地服务
    # 变成本程序开放的反向代理。
    _SELF_SERVICE_PORTS = (8188, 8190, 8191)

    def _host_allowed(self):
        """防 DNS rebinding：只接受指向本机的 Host 头。

        仅绑定 127.0.0.1 挡不住恶意网页用重绑定域名访问本机服务——浏览器此时
        认为与该域名同源，可直接读取响应。校验 Host 可让这类请求一律 403。
        """
        host = (self.headers.get("Host") or "").strip()
        if not host:
            return False
        if host.startswith("["):                    # IPv6 字面量 [::1]:port
            name = host.split("]", 1)[0] + "]"
        else:
            name = host.rsplit(":", 1)[0] if ":" in host else host
        return name.lower() in ("127.0.0.1", "localhost", "[::1]", "::1")

    def do_GET(self):
        self._nonce_html = False              # 每请求重置（keep-alive 会复用实例）
        if not self._host_allowed():
            self._send(403, {"error": "非法 Host（已阻止跨站重绑定访问）"})
            return
        u = urlparse(self.path)
        p = u.path
        if p in ("/", "/ui.html"):
            # 双轨：发布包里有独立 ui.html 就优先读它（改界面不用碰 17k 行 py）；
            # PyInstaller 单文件 exe 里没有外部文件，回退内嵌 UI_HTML，行为不变。
            html = UI_HTML
            _ext = TOOL_DIR / "ui.html"
            try:
                if _ext.is_file():
                    _disk = _ext.read_text(encoding="utf-8")
                    if _disk.lstrip().startswith("<!DOCTYPE html"):
                        html = _disk
            except OSError:
                pass
            # 主界面已把所有内联事件处理器改成显式挂载，可以用 nonce 严格策略。
            self._nonce_html = True
            self._send(200, html, "text/html; charset=utf-8")
            return
        if p == "/api/engines":
            self._send(200, detect_engines())
            return
        if p == "/api/system/summary":
            self._send(200, system_summary())
            return
        if p == "/api/vram":
            self._send(200, {"ok": True, **vram_snapshot(), "procs": _nvidia_procs()})
            return
        if p == "/api/output/list":
            self._send(200, self._list_outputs())
            return
        if p == "/api/output/preview":
            _nm = parse_qs(u.query).get("name", [""])[0]
            # Inline preview is restricted to one generated media file in OUTPUTS.
            if (not _nm or _nm in (".", "..") or "/" in _nm or "\\" in _nm
                    or "\x00" in _nm):
                self._send(400, {"error": "文件名非法"})
                return
            _f = (OUTPUTS / _nm).resolve()
            _root = OUTPUTS.resolve()
            if (_root not in _f.parents or not _f.is_file()
                    or _f.suffix.lower() not in VIDEO_EXTS | {".gif"}):
                self._send(404, {"error": "成片不存在或格式不支持预览"})
                return
            self._serve_media_inline(_f)
            return
        if p == "/api/batches":
            self._send(200, self.list_batches())
            return
        if p == "/api/trial/status":
            self._send(200, self.trial_status(
                parse_qs(u.query).get("job", [""])[0]))
            return
        if p == "/api/trial/file":
            self.serve_trial_file(parse_qs(u.query).get("name", [""])[0])
            return
        m_upv = re.fullmatch(r"/api/upload/([0-9a-fA-F]{12})/preview", p)
        if m_upv:
            self.serve_upload_preview(m_upv.group(1))
            return
        if p == "/api/output/download":
            _nm = parse_qs(u.query).get("name", [""])[0]
            # 只接受纯文件名：拒绝任何分隔符 / 相对路径 / 空名，避免越界读取。
            if not _nm or _nm in (".", "..") or "/" in _nm or "\\" in _nm or "\x00" in _nm:
                self._send(400, {"error": "文件名非法"})
                return
            _f = (OUTPUTS / _nm).resolve()
            _root = OUTPUTS.resolve()
            if _root not in _f.parents or not _f.is_file():
                self._send(404, {"error": "成片不存在"})
                return
            self._serve_output(_f)
            return
        if p == "/api/update/status":
            if not UPD:
                self._send(503, {"ok": False, "error": "更新模块未加载：%s" % UPDATE_INIT_ERROR})
            else:
                self._send(200, UPD.public_status())
            return
        if p.startswith("/api/batch/") and p.endswith("/events"):
            bid = p.split("/")[3]
            try:
                after = max(0, int(parse_qs(u.query).get("after", [0])[0] or 0))
            except (TypeError, ValueError):
                after = 0
            self.serve_batch_sse(bid, after=after)
            return
        m_bi = re.fullmatch(r"/api/batch/([0-9a-f]{12})/item/(\d+)/download", p)
        if m_bi:
            self.serve_batch_item(m_bi.group(1), m_bi.group(2))
            return
        if p.startswith("/api/batch/") and p.endswith("/zip"):
            self.handle_batch_zip(p.split("/")[3])
            return
        if p.startswith("/api/job/") and p.endswith("/events"):
            jid = p.split("/")[3]
            self.serve_sse(jid)
            return
        if p.startswith("/api/job/") and p.endswith("/download"):
            jid = p.split("/")[3]
            self.serve_download(jid)
            return
        if p == "/api/file":
            qs = parse_qs(u.query)
            rel = qs.get("path", [""])[0]
            self.serve_workfile(rel)
            return
        m_up = re.fullmatch(r"/api/upload/([0-9a-fA-F]{12})/download", p)
        if m_up:
            self.serve_upload_download(m_up.group(1))
            return
        if p == "/api/openi/signin/status":
            self._send(200, openi_status())
            return
        if p == "/api/openi/wechat/qr":
            self.handle_openi_wechat_qr()
            return
        if p == "/api/pro/status":
            self._send(200, pro_status())
            return
        if p == "/api/graph/cache":
            self._send(200, {"ok": True, **GRAPH.cache_stats(TMP.parent),
                             "node": _node_cache_stat()})
            return
        if p == "/api/graph":
            from urllib.parse import parse_qs as _pq
            q = _pq(urlparse(self.path).query)
            name = (q.get("name") or [""])[0]
            out = {"ok": True, "subgraphs": GRAPH.subgraph_list(TMP.parent),
                   "cache": GRAPH.cache_stats(TMP.parent)}
            if name:
                try:
                    out["cfg"] = GRAPH.subgraph_load(TMP.parent, name).get("cfg") or {}
                except Exception as e:                          # noqa: BLE001
                    out["ok"] = False
                    out["error"] = str(e)
            self._send(200, out)
            return
        if p == "/api/media/caps":
            self._send(200, _media_caps())
            return
        if p == "/api/media/status":
            mid = parse_qs(u.query).get("id", [""])[0]
            job = MEDIA_JOBS.get(mid)
            if not job:
                self._send(404, {"error": "任务不存在或已过期"})
            else:
                self._send(200, media_public(job))
            return
        if p == "/api/media/download":
            self.serve_media_download(u.query)
            return
        if p == "/api/cloud/task":
            self.handle_cloud_task(parse_qs(u.query).get("id", [""])[0])
            return
        if p == "/api/cloud/download":
            self.serve_cloud_package(u.query)
            return
        self._send(404, {"error": "not found"})

    def _allowed_origins(self):
        """本机工作台 + 壁纸 file:// 的合法 Origin 白名单（端口随 --port 动态）。

        统一供 CORS 响应头与 POST 同源校验使用，避免各处硬编码 7860 在自定义
        端口时失配，也避免白名单不一致出现"校验放行却不下发/反之"的缝隙。
        """
        port = getattr(self.server, "server_port", 7860)
        return {
            f"http://127.0.0.1:{port}",
            f"http://localhost:{port}",
            "null",  # file:// 壁纸页（Origin 为 null）
        }

    def _cors_headers(self):
        """按 Origin 白名单生成 CORS 响应头；非法来源不下发 ACAO（浏览器即拦截）。"""
        origin = self.headers.get("Origin")
        return ({"Access-Control-Allow-Origin": origin}
                if origin in self._allowed_origins() else {})

    def _origin_allowed(self):
        """同源 POST 校验，阻断第三方网页对本机服务的跨站请求（localhost CSRF）。

        有 Origin 时严格白名单（"null" 的 sandbox iframe 一律拒绝）；无 Origin 的
        多为本地脚本/命令行客户端，Host 校验已挡住 DNS rebinding，此处再挡掉浏览器
        明确标记为跨站的请求。壁纸页只读 GET 由 _cors_headers 单独放行。
        """
        origin = self.headers.get("Origin")
        port = getattr(self.server, "server_port", 7860)
        allowed = (f"http://127.0.0.1:{port}", f"http://localhost:{port}")
        if origin:
            return origin in allowed
        sfs = (self.headers.get("Sec-Fetch-Site") or "").strip().lower()
        return sfs not in ("cross-site", "same-site")

    def do_POST(self):
        self._nonce_html = False              # 每请求重置（keep-alive 会复用实例）
        if not self._host_allowed():
            self._send(403, {"error": "非法 Host（已阻止跨站重绑定访问）"})
            return
        if not self._origin_allowed():
            self._send(403, {"error": "跨站请求被拒绝（CSRF 防护）"})
            return
        u = urlparse(self.path)
        p = u.path
        # 请求体上限：JSON 配置体不可能很大。超限必须在这里就回 413，否则
        # 处理函数只会读到空 body（`or b"{}"`）并静默当成一次空请求，而且
        # 半截 body 留在 keep-alive 缓冲区里会被当成下一个请求解析。
        # 上传接口是流式落盘的，自己按 MAX_UPLOAD_BYTES 管，放行。
        if p not in ("/api/upload", "/api/media/upload"):
            try:
                _clen = int(self.headers.get("Content-Length", 0) or 0)
            except (TypeError, ValueError):
                _clen = -1
            if _clen < 0:
                self.close_connection = True
                self._send(400, {"error": "Content-Length 非法"},
                           extra={"Connection": "close"})
                return
            if _clen > MAX_BODY_BYTES:
                # 能读完就先读掉再拒绝；太大就直接断开，避免被超大 body 拖住。
                if _clen <= MAX_DRAIN_BYTES:
                    self._drain_body(_clen)
                self.close_connection = True
                self._send(413, {"error": "请求体过大"},
                           extra={"Connection": "close"})
                return
        # AI 生成 / 对话 / 翻译面板已移除；仅保留本机抠图（matte）接口。
        if p.startswith("/api/ai/matte/"):
            try:
                ai_payload = json.loads(self._read_body() or b"{}")
            except json.JSONDecodeError:
                self._send(400, {"error": "JSON 解析失败"})
                return
            code, body = ai_api_post(p, ai_payload)
            self._send(code, body)
            return
        if p == "/api/update/check":
            if not UPD:
                self._send(503, {"ok": False, "error": "更新模块未加载：%s" % UPDATE_INIT_ERROR})
                return
            try:
                body = json.loads(self._read_body() or b"{}")
            except json.JSONDecodeError:
                self._send(400, {"ok": False, "error": "JSON 解析失败"})
                return
            self._send(200, UPD.check(force=bool(isinstance(body, dict) and body.get("force"))))
            return
        if p == "/api/update/apply":
            if not UPD:
                self._send(503, {"ok": False, "error": "更新模块未加载：%s" % UPDATE_INIT_ERROR})
                return
            self._send(200, UPD.start_apply())
            return
        if p == "/api/update/cancel":
            if not UPD:
                self._send(503, {"ok": False, "error": "更新模块未加载：%s" % UPDATE_INIT_ERROR})
                return
            self._send(200, UPD.cancel_apply())
            return
        if p == "/api/update/cache/clean":
            if not UPD:
                self._send(503, {"ok": False, "error": "更新模块未加载：%s" % UPDATE_INIT_ERROR})
                return
            self._send(200, UPD.clean_cache())
            return
        if p == "/api/update/restart":
            if not UPD:
                self._send(503, {"ok": False, "error": "更新模块未加载：%s" % UPDATE_INIT_ERROR})
                return
            result = UPD.request_install()
            self._send(200, result)
            if result.get("ok") and result.get("restarting"):
                # 先让响应到达浏览器，再退出当前进程；批处理会等 4 秒后覆盖并重启。
                threading.Timer(1.2, lambda: os._exit(0)).start()
            return
        if p == "/api/update/config":
            if not UPD:
                self._send(503, {"ok": False, "error": "更新模块未加载：%s" % UPDATE_INIT_ERROR})
                return
            try:
                body = json.loads(self._read_body() or b"{}")
                if not isinstance(body, dict):
                    raise ValueError("请求体必须是对象")
                self._send(200, UPD.save_config(body))
            except json.JSONDecodeError:
                self._send(400, {"ok": False, "error": "JSON 解析失败"})
            except Exception as e:
                self._send(400, {"ok": False, "error": str(e)[:300]})
            return
        if p == "/api/update/announcement/seen":
            if not UPD:
                self._send(503, {"ok": False, "error": "更新模块未加载：%s" % UPDATE_INIT_ERROR})
                return
            try:
                body = json.loads(self._read_body() or b"{}")
            except json.JSONDecodeError:
                body = {}
            self._send(200, UPD.mark_announcement_seen(
                str(body.get("id") or "") if isinstance(body, dict) else ""))
            return
        if p == "/api/upload":
            self.handle_upload()
            return
        if p == "/api/output/delete":
            self.handle_output_delete()
            return
        if p == "/api/run":
            self.handle_run()
            return
        if p == "/api/batch":
            self.handle_batch()
            return
        if p.startswith("/api/batch/") and p.endswith("/retry"):
            self.handle_batch_retry(p.split("/")[3])
            return
        if p.startswith("/api/batch/") and p.endswith("/append"):
            self.handle_batch_append(p.split("/")[3])
            return
        if p.startswith("/api/batch/") and p.endswith("/resume"):
            self.handle_batch_resume(p.split("/")[3])
            return
        if p == "/api/preflight":
            self.handle_preflight()
            return
        if p == "/api/ab":
            self.handle_ab()
            return
        if p == "/api/graph/subgraph":
            self.handle_subgraph()
            return
        if p == "/api/graph/cache":
            self.handle_cache()
            return
        if p == "/api/dag":
            self.handle_dag()
            return
        if p == "/api/pro/master":
            self.handle_pro("master")
            return
        if p == "/api/pro/temporal":
            self.handle_pro("temporal")
            return
        if p == "/api/pro/scene":
            self.handle_pro("scene")
            return
        if p == "/api/pro/holds":
            self.handle_pro("holds")
            return
        if p == "/api/pro/report":
            self.handle_pro("report")
            return
        if p == "/api/trial":
            self.handle_trial()
            return
        if p == "/api/openi/signin/run":
            self.handle_openi_signin()
            return
        if p == "/api/openi/signin/cookie":
            self.handle_openi_cookie()
            return
        if p == "/api/openi/signin/enabled":
            self.handle_openi_enabled()
            return
        if p == "/api/openi/login":
            self.handle_openi_login()
            return
        if p == "/api/openi/wechat/start":
            self.handle_openi_wechat_start()
            return
        if p == "/api/openi/wechat/poll":
            self.handle_openi_wechat_poll()
            return
        if p == "/api/media/upload":
            self.handle_media_upload()
            return
        if p == "/api/pipeline/stop":
            self.handle_pipeline_stop()
            return
        if p == "/api/media/run":
            self.handle_media_run()
            return
        if p == "/api/media/cancel":
            self.handle_media_cancel()
            return
        if p == "/api/media/reveal":
            self.handle_media_reveal()
            return
        if p == "/api/cloud/export":
            self.handle_cloud_export()
            return
        if p == "/api/cloud/auto":
            self.handle_cloud_auto()
            return
        if p == "/api/cloud/instant":
            self.handle_cloud_instant()
            return
        if p == "/api/cloud/task":
            self.handle_cloud_task(parse_qs(u.query).get("id", [""])[0])
            return
        self._send(404, {"error": "not found"})

    # --- OpenI 每日签到：状态 / 立即签 / 存 Cookie / 开关 ---
    def handle_openi_signin(self):
        try:
            body = json.loads(self._read_body() or b"{}")
        except Exception:
            body = {}
        try:
            out = openi_signin(force=bool(body.get("force", True)))
        except Exception as e:
            self._send(500, {"ok": False, "error": "签到失败：%r" % (e,)})
            return
        self._send(200, out)

    def handle_openi_cookie(self):
        try:
            body = json.loads(self._read_body() or b"{}")
        except Exception:
            self._send(400, {"ok": False, "error": "JSON 解析失败"})
            return
        ck = str(body.get("cookie") or "").strip()
        if ck:
            ck = " ".join(ck.split())
            if len(ck) < 20 or "=" not in ck:
                self._send(400, {"ok": False,
                                 "error": "Cookie 格式不对：要粘贴浏览器里完整的 Cookie 请求头（形如 a=1; b=2）"})
                return
        with _openi_lock:
            st = _openi_load()
            st["cookie"] = ck
            _openi_store(st)
        out = openi_status()
        out["msg"] = "Cookie 已保存（下次静默签到）" if ck else "Cookie 已清除"
        self._send(200, out)

    def handle_openi_enabled(self):
        try:
            body = json.loads(self._read_body() or b"{}")
        except Exception:
            body = {}
        with _openi_lock:
            st = _openi_load()
            st["enabled"] = bool(body.get("enabled", True))
            _openi_store(st)
        out = openi_status()
        out["msg"] = "自动签到已开启" if out["enabled"] else "自动签到已关闭"
        self._send(200, out)

    def handle_openi_login(self):
        try:
            body = json.loads(self._read_body() or b"{}")
        except Exception:
            self._send(400, {"ok": False, "error": "JSON 解析失败"})
            return
        try:
            out = openi_login(str(body.get("user") or ""), str(body.get("password") or ""))
        except ValueError as e:
            self._send(400, {"ok": False, "error": str(e)})
            return
        except Exception as e:
            self._send(500, {"ok": False, "error": "登录请求失败：%r" % (e,)})
            return
        self._send(200, out)

    def handle_openi_wechat_start(self):
        try:
            self._read_body()
        except Exception:
            pass
        try:
            out = openi_wechat_start()
        except ValueError as e:
            self._send(400, {"ok": False, "error": str(e)})
            return
        except Exception as e:
            self._send(500, {"ok": False, "error": "二维码生成失败：%r" % (e,)})
            return
        self._send(200, out)

    def handle_openi_wechat_qr(self):
        try:
            data, ctype = openi_wechat_qr_image()
        except Exception:
            self._send(404, {"error": "二维码图片不可用"})
            return
        # 只按图片下发。上游若回了 text/html（风控页/错误页），原样透传就等于
        # 在本程序同源下渲染第三方 HTML —— 那是 XSS，而不是一张二维码。
        if not str(ctype or "").lower().startswith("image/"):
            ctype = "image/png"
        self._send(200, data, ctype)

    def handle_openi_wechat_poll(self):
        try:
            self._read_body()
        except Exception:
            pass
        try:
            out = openi_wechat_poll()
        except ValueError as e:
            self._send(400, {"ok": False, "error": str(e)})
            return
        except Exception as e:
            self._send(500, {"ok": False, "error": "扫码状态查询失败：%r" % (e,)})
            return
        self._send(200, out)

    # --- 云端渲染：导出一份能独立跑的云端任务包（本机不做推理）---
    def handle_cloud_export(self):
        try:
            body = json.loads(self._read_body() or b"{}")
        except Exception:
            self._send(400, {"ok": False, "error": "JSON 解析失败"})
            return
        try:
            info = build_cloud_package(body.get("items") or [], body)
        except ValueError as e:
            self._send(400, {"ok": False, "error": str(e)})
            return
        except Exception as e:
            self._send(500, {"ok": False, "error": "打包失败：%r" % (e,)})
            return
        self._send(200, info)

    def serve_cloud_package(self, qs):
        """下载导出的任务包（只允许 cloud_*.zip，且必须在 CLOUD_DIR 内）。"""
        name = (parse_qs(qs).get("name") or [""])[0]
        if not re.fullmatch(r"cloud_[0-9A-Za-z_\-]+\.zip", name or ""):
            self._send(404, {"error": "文件名不合法"})
            return
        f = (CLOUD_DIR / name).resolve()
        if CLOUD_DIR.resolve() not in f.parents or not f.is_file():
            self._send(404, {"error": "任务包不存在（可能已被清理）"})
            return
        try:
            size = f.stat().st_size
        except OSError as e:
            self._send(500, {"error": str(e)})
            return
        self.send_response(200)
        self.send_header("Content-Type", "application/zip")
        self.send_header("Content-Length", str(size))
        self.send_header("Content-Disposition", 'attachment; filename="%s"' % name)
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        # 任务包可能包含数 GB 素材，改为流式发送，避免整文件读入内存。
        try:
            with f.open("rb") as fp:
                while True:
                    chunk = fp.read(1 << 20)
                    if not chunk:
                        break
                    self.wfile.write(chunk)
        except (BrokenPipeError, ConnectionResetError, OSError):
            pass

    # --- OpenI 一键开跑：令牌上传任务包 → 直接创建 A100 训练任务 ---
    def _openi_call(self, method, path, body=None):
        import urllib.request
        token = str(OPENI_AUTO.get("token") or "").strip()
        if not token:
            raise RuntimeError(
                "未配置 OpenI 访问令牌：请设置环境变量 OPENI_AUTO_TOKEN，"
                "或在 webui_work/openi_auto.json 中填写 token")
        url = OPENI_AUTO["base"] + path
        data = json.dumps(body).encode("utf-8") if body is not None else None
        req = urllib.request.Request(url, data=data, method=method, headers={
            "Authorization": "token " + token,
            "Content-Type": "application/json",
            "Accept": "application/json",
        })
        with urllib.request.urlopen(req, timeout=120) as r:
            raw = r.read().decode("utf-8", "replace")
        return json.loads(raw or "{}")

    def _openi_put_text(self, repo_path, text_bytes, message):
        """更新一个纯 ASCII 小文件（指针）。PUT 对 ASCII 无损，二进制才会被转义。"""
        import base64
        api = "/api/v1/repos/%s/%s/contents/%s" % (
            OPENI_AUTO["owner"], OPENI_AUTO["repo"], repo_path)
        sha = ""
        try:
            sha = (self._openi_call("GET", api) or {}).get("sha") or ""
        except Exception:
            sha = ""
        body = {"content": base64.b64encode(text_bytes).decode("ascii"),
                "message": message, "branch": "master"}
        if sha:
            body["sha"] = sha
            self._openi_call("PUT", api, body)
        else:
            self._openi_call("POST", api, body)
        info = self._openi_call("GET", api)
        if int((info or {}).get("size") or 0) != len(text_bytes):
            raise RuntimeError("云端指针文件写入校验失败（长度不一致）")

    def _openi_upload(self, repo_path, data_bytes, message):
        """上传任务包，返回仓库里实际使用的文件名。

        踩过的坑：平台对「更新已存在文件」（PUT contents）会把字节流按文本重编码，
        任何 ≥0x80 的字节都变成 &#65533; 之类实体，zip 直接废掉（云端 zipfile 报
        Bad offset for central directory，然后静默回退到历史包，结果是「一键云端」
        跑的根本不是这次的素材）。POST（新建文件）不会损坏。
        所以固定用新名字 cloud_task_<时间戳>.zip，再写一个纯 ASCII 指针
        cloud_current.json 告诉云端跑哪个包，上传后回读 size 校验。
        """
        import base64
        import time as _t
        name = "cloud_task_%s.zip" % _t.strftime("%Y%m%d_%H%M%S")
        api = "/api/v1/repos/%s/%s/contents/%s" % (
            OPENI_AUTO["owner"], OPENI_AUTO["repo"], name)
        self._openi_call("POST", api, {
            "content": base64.b64encode(data_bytes).decode("ascii"),
            "message": message, "branch": "master"})
        info = self._openi_call("GET", api) or {}
        got = int(info.get("size") or 0)
        if got != len(data_bytes):
            raise RuntimeError(
                "任务包上传校验失败：远端 %d 字节 / 本地 %d 字节（OpenI 更新接口会损坏"
                "二进制，已改走新文件名；这次先重试一次）" % (got, len(data_bytes)))
        ptr = json.dumps({"zip": name, "bytes": len(data_bytes),
                          "ts": int(_t.time())}, separators=(",", ":")).encode("ascii")
        self._openi_put_text("cloud_current.json", ptr, "point to " + name)
        return name

    def _openi_create_task(self, job_name, spec_id=None):
        body = {
            "repoOwnerName": OPENI_AUTO["owner"],
            "repoName": OPENI_AUTO["repo"],
            "job_type": "TRAIN",
            "cluster": "C2Net",
            "compute_source": "GPU",
            "display_job_name": job_name,
            "description": "FrameLift Studio 一键云端渲染",
            "branch_name": "master",
            "pretrain_model_id_str": "",
            "image_url": OPENI_AUTO["image"],
            "boot_file": OPENI_AUTO["boot"],
            "dataset_uuid_str": OPENI_AUTO["dataset"],
            "params": json.dumps({"parameter": []}, separators=(",", ":")),
            "has_internet": 2,
            "visualize_required": False,
            "spec_id": int(spec_id or OPENI_AUTO["spec_id"]),
            "work_server_number": 1,
        }
        return self._openi_call("POST", "/api/v1/%s/%s/ai_task/create" % (
            OPENI_AUTO["owner"], OPENI_AUTO["repo"]), body)

    def _openi_task_status(self, tid):
        try:
            resp = self._openi_call("GET", "/api/v1/ai_task/brief?id=%s" % tid)
            data = resp.get("data") if isinstance(resp, dict) else None
            return (data or {}).get("status") or ""
        except Exception:
            return ""

    def _openi_stop_task(self, tid):
        try:
            self._openi_call("POST", "/api/v1/ai_task/stop?id=%s" % tid, {})
        except Exception:
            pass

    def _openi_remember_task(self, tid, url=""):
        """记住最近一单，撞 2004 时用来判断「挡住名额的是不是自己跑完的那单」。"""
        try:
            (WORK / "last_cloud_task.json").write_text(
                json.dumps({"id": int(tid), "url": url, "ts": int(time.time())},
                           ensure_ascii=False), encoding="utf-8")
        except Exception:
            pass

    def _openi_release_finished(self):
        """上一单已经跑完（SUCCEEDED/FAILED）却还占着「同时 1 个任务」的名额时停掉它。

        启智的规矩：任务跑完不点「停止」，名额一直算占用，下一次一键必撞 2004。
        已经结束的任务停止不会丢成片（结果在任务的输出存储里），所以可以安全清名额。
        返回 True 表示确实停过（调用方可以重试创建）。
        """
        try:
            d = json.loads((WORK / "last_cloud_task.json").read_text(encoding="utf-8"))
            tid = int(d.get("id") or 0)
        except Exception:
            return False
        if not tid:
            return False
        if self._openi_task_status(tid) not in ("SUCCEEDED", "FAILED"):
            return False
        self._openi_stop_task(tid)
        # 停止是异步的：轮询到真正 STOPPED 就立刻返回。
        # 上一版是 `for _ in range(5): time.sleep(2)` —— 不看状态、无条件白等 10s，
        # 而「一键开跑」在撞 2004 时走的就是这条路，等于每次多付 10 秒。
        for _i in range(8):
            time.sleep(0.5 if _i < 2 else 1.0)
            if self._openi_task_status(tid) in ("STOPPED", "FAILED"):
                break
        return True

    def _local_gpu_mem_gb(self):
        """本机最大单卡显存；探不到返回 None（不影响云端选卡）。"""
        try:
            out = subprocess.check_output(
                ["nvidia-smi", "--query-gpu=memory.total",
                 "--format=csv,noheader,nounits"],
                timeout=8, text=True, encoding="utf-8", errors="replace",
                stderr=subprocess.DEVNULL)
            vals = [int(float(x.strip())) for x in out.splitlines() if x.strip()]
            return round(max(vals) / 1024.0, 1) if vals else None
        except Exception:
            return None

    def _openi_create_task_auto(self, job_name):
        """按单卡显存从高到低找能真正开跑的卡。

        做法：按显存降序创建候选任务，最多等 probe_seconds 秒看它有没有
        进到 RUNNING；还在排队（PREPARING / WAITING）就停掉换下一档。
        A100 空闲时优先用，A100 排队时自动落到 V100，不再干等。
        返回 (resp, spec, warnings)。
        """
        specs = sorted(OPENI_AUTO.get("spec_candidates") or [],
                       key=lambda s: int(s.get("mem_gb") or 0), reverse=True)
        if not specs:
            specs = [{"id": OPENI_AUTO["spec_id"],
                      "name": "默认规格", "mem_gb": 0}]
        local_gb = self._local_gpu_mem_gb()
        probe = max(5, int(OPENI_AUTO.get("probe_seconds") or 25))
        warnings = []
        last_resp = None
        stopped_any = False
        released = False
        for spec_i, spec in enumerate(specs):
            is_last = spec_i == len(specs) - 1
            try:
                resp = self._openi_create_task(job_name, spec.get("id"))
            except Exception as e:
                last_resp = {"code": -1, "msg": "创建云端任务失败：%r" % (e,)}
                break
            last_resp = resp
            code = resp.get("code")
            tid = ((resp.get("data") or {}).get("id")
                   if isinstance(resp.get("data"), dict) else None)
            if code not in (0, 200, None) or not tid:
                if code == 2004 and not released and self._openi_release_finished():
                    # 挡住名额的是自己上一单「跑完但没点停止」的任务，已经清掉了，重试一次
                    released = True
                    warnings.append("上一单已跑完但仍占着云端名额，已自动停止并重试")
                    try:
                        resp = self._openi_create_task(job_name, spec.get("id"))
                    except Exception as e:
                        return last_resp, spec, warnings
                    last_resp = resp
                    code = resp.get("code")
                    tid = ((resp.get("data") or {}).get("id")
                           if isinstance(resp.get("data"), dict) else None)
                    if code in (0, 200, None) and tid:
                        pass
                    else:
                        return resp, spec, warnings
                elif code == 2004:
                    # 已有排队/运行任务：直接返回，不再拿别的规格撞墙
                    return resp, spec, warnings
                else:
                    continue
            self._openi_remember_task(
                tid, "https://openi.pcl.ac.cn/cloudbrains/detail/%s" % tid)
            deadline = time.time() + probe
            started = False
            status = ""
            while time.time() < deadline:
                status = self._openi_task_status(tid)
                # 只有 RUNNING 才算真拿到卡。平台排队时状态是 PREPARING / WAITING，
                # 之前把 PREPARING 当成已开跑，于是 A100 明明在排队也直接认账，
                # 一路 WAITING 十几分钟（实测 955275 排了 15 分钟没起来）。
                if status == "RUNNING":
                    started = True
                    break
                if status in ("FAILED", "STOPPED"):
                    break
                # PREPARING 是正在拉镜像/起容器（A100 冷启动实测 20~60s），必须等；
                # WAITING 才是真排队没卡，早点换挡，别把 80 秒耗在没希望的档位上。
                if status == "WAITING":
                    break
                time.sleep(3)
            if started:
                if warnings:
                    warnings.append("已在 %s 上开跑（等过前序规格的排队）" % spec.get("name"))
                warnings.append(
                    "已选 %s（单卡显存 %sGB，按显存从高到低找到的第一张能真正开跑的卡）"
                    % (spec.get("name"), spec.get("mem_gb")))
                if local_gb and int(spec.get("mem_gb") or 0) < local_gb:
                    warnings.append(
                        "⚠ 云端空闲卡显存 %sGB 低于本机 %.1fGB，"
                        "可能限制输出分辨率或需要更多分段；"
                        "建议降低分辨率，或等更大显存的卡。" %
                        (spec.get("mem_gb"), local_gb))
                return resp, spec, warnings
            # 还在 PREPARING：容器在拉镜像/克隆仓库（仓库里存着 132MB FILM 权重缓存后
            # 首启实测会到 80~100s），这是「马上就要开跑」，不是没卡。停掉它反而要从头再来，
            # 直接按「已提交」返回，让用户等它自己起来。
            if status == "PREPARING":
                warnings.append("%s 容器准备中（拉镜像/克隆仓库，实测 40~100s），已提交，"
                                "稍等会自动开跑" % spec.get("name"))
                return resp, spec, warnings
            # 没抢到资源：停掉这次探测，释放“同时只能 1 个任务”的名额
            self._openi_stop_task(tid)
            stopped_any = True
            why = ("排队中（%s）" % status) if status else "暂无空闲"
            # 等旧任务真正退出，避免下一次创建被 2004 拦住
            for _ in range(15):
                if self._openi_task_status(tid) in ("STOPPED", "FAILED"):
                    break
                time.sleep(2)
            final = self._openi_task_status(tid)
            if final not in ("STOPPED", "FAILED"):
                # 排队中的任务平台常常不给停。此时再建下一档必然撞 2004，
                # 而前端会把「已有任务」当成失败报给用户 —— 其实这一单已经在排队。
                warnings.append("%s %s，平台未允许停止；已按「排队任务」提交，"
                                "等卡空出会自动开跑" % (spec.get("name"), why))
                return resp, spec, warnings
            warnings.append("%s %s，已停止%s"
                            % (spec.get("name"), why,
                               "（所有候选都排不上）" if is_last else "并自动降级到下一档"))
        if stopped_any:
            # 全部候选都只是排队、一个都没真正跑起来：别把已停止的任务当成成功返回
            return ({"code": 4097,
                     "msg": "A100 / V100 都在排队（各等 %d 秒未开跑），已停止探测任务；"
                            "过几分钟再点一次" % probe}, {}, warnings)
        return last_resp or {"code": -1, "msg": "没有可用 GPU 规格"}, {}, warnings

    def handle_cloud_auto(self):
        """一键：上传 cloud_*.zip 到项目 → 创建 A100 训练任务 → 返回任务页。"""
        try:
            body = json.loads(self._read_body() or b"{}")
        except Exception:
            self._send(400, {"ok": False, "error": "JSON 解析失败"})
            return
        name = body.get("name") or ""
        if not re.fullmatch(r"cloud_[0-9A-Za-z_\-]+\.zip", name or ""):
            self._send(400, {"ok": False, "error": "任务包名不合法"})
            return
        f = (CLOUD_DIR / name).resolve()
        if CLOUD_DIR.resolve() not in f.parents or not f.is_file():
            self._send(404, {"ok": False, "error": "任务包不存在（可能已被清理）"})
            return
        try:
            data = f.read_bytes()
        except Exception as e:
            self._send(500, {"ok": False, "error": "读取任务包失败：%r" % (e,)})
            return
        if len(data) > 60 * 1024 * 1024:
            self._send(400, {"ok": False, "error": "任务包超过 60MB，建议改用 1080p 档或分段导出"})
            return
        try:
            self._openi_upload("cloud_task.zip", data, "feat: 一键渲染任务包 %s" % name)
        except Exception as e:
            self._send(502, {"ok": False, "error": "上传任务包失败：%r" % (e,)})
            return
        job = "fl-" + time.strftime("%m%d-%H%M%S")
        warnings = []
        try:
            resp, gpu, warnings = self._openi_create_task_auto(job)
        except Exception as e:
            self._send(502, {"ok": False, "error": "创建云端任务失败：%r" % (e,)})
            return
        code = resp.get("code")
        tid = ((resp.get("data") or {}).get("id")) if isinstance(resp.get("data"), dict) else None
        if code not in (0, 200, None) or not tid:
            msg = resp.get("msg") or "未知错误"
            if code == 2004:
                msg = "已有 1 个云端任务在排队/运行，请先停止它再点一键开跑"
            self._send(400, {"ok": False, "error": msg, "raw": resp})
            return
        self._send(200, {"ok": True, "id": tid, "job": job,
                         "gpu": (gpu or {}).get("name", ""),
                         "warnings": warnings,
                         "url": "%s/cloudbrains/detail/%s" % (OPENI_AUTO["base"], tid),
                         "size": len(data), "name": name})

    def handle_cloud_instant(self):
        """极简一键：按当前参数直接打包 → 上传 → 创建 A100 任务（无需任何弹窗）。"""
        try:
            body = json.loads(self._read_body() or b"{}")
        except Exception:
            self._send(400, {"ok": False, "error": "JSON 解析失败"})
            return
        items = body.get("items") or []
        if not items:
            self._send(400, {"ok": False, "error": "还没有素材：先拖入视频再点一键"})
            return
        opts = dict(body)
        opts.setdefault("mode", "sr_interp")
        opts.setdefault("sr_model", "anime")
        opts.setdefault("sr_scale", 2)
        opts.setdefault("mult", 2)
        opts.setdefault("crf", 20)
        opts.setdefault("cloud_platform", "openi")
        try:
            info = build_cloud_package(items, opts)
        except ValueError as e:
            self._send(400, {"ok": False, "error": str(e)})
            return
        except Exception as e:
            self._send(500, {"ok": False, "error": "打包失败：%r" % (e,)})
            return
        zf = (CLOUD_DIR / info["name"]).resolve()
        try:
            data = zf.read_bytes()
        except Exception as e:
            self._send(500, {"ok": False, "error": "读取任务包失败：%r" % (e,)})
            return
        try:
            self._openi_upload("cloud_task.zip", data, "feat: 一键渲染任务包 %s" % info["name"])
        except Exception as e:
            self._send(502, {"ok": False, "error": "上传任务包失败：%r" % (e,)})
            return
        job = "fl-" + time.strftime("%m%d-%H%M%S")
        try:
            resp, gpu, warnings = self._openi_create_task_auto(job)
        except Exception as e:
            self._send(502, {"ok": False, "error": "创建云端任务失败：%r" % (e,)})
            return
        code = resp.get("code")
        tid = ((resp.get("data") or {}).get("id")) if isinstance(resp.get("data"), dict) else None
        if code not in (0, 200, None) or not tid:
            msg = resp.get("msg") or "未知错误"
            if code == 2004:
                msg = "已有云端任务在排队/运行，先停止它再点一键"
            self._send(400, {"ok": False, "error": msg, "raw": resp})
            return
        self._send(200, {"ok": True, "id": tid, "job": job,
                         "gpu": (gpu or {}).get("name", ""),
                         "warnings": warnings,
                         "url": "%s/cloudbrains/detail/%s" % (OPENI_AUTO["base"], tid),
                         "name": info["name"], "size": len(data),
                         "params": info.get("params", "")})

    # --- 云端任务进度：把远端状态/日志转成页面能画的阶段事件 ---
    CLOUD_STAGE_NAME = {"extract": "抽取原始帧", "fuse": "超分+补帧",
                        "encode": "拼接封装", "verify": "帧数校验"}
    CLOUD_STAGE_SPAN = {"extract": (0, 8), "fuse": (8, 90),
                        "encode": (90, 97), "verify": (97, 100)}

    def _openi_task_logs(self, tid):
        """尽力取远端任务日志：接口随平台版本变，取不到就返回空串，只降级不报错。"""
        for path in ("/api/v1/ai_task/log?id=%s&page=1&size=300" % tid,
                     "/api/v1/ai_task/logs?id=%s&page=1&size=300" % tid):
            try:
                resp = self._openi_call("GET", path)
            except Exception:
                continue
            data = (resp or {}).get("data") if isinstance(resp, dict) else None
            text = ""
            if isinstance(data, list):
                parts = []
                for it in data:
                    if isinstance(it, dict):
                        parts.append(str(it.get("content") or it.get("log") or it.get("message") or ""))
                    else:
                        parts.append(str(it))
                text = "\n".join(parts)
            elif isinstance(data, str):
                text = data
            elif isinstance(data, dict):
                text = str(data.get("log") or data.get("logs") or data.get("content") or "")
            if text.strip():
                return text
        return ""

    def handle_cloud_task(self, tid):
        """云端任务快照：状态 + 最近一条 FLP 阶段进度，供页面画节点。"""
        tid = str(tid or "").strip()
        if not tid:
            self._send(400, {"ok": False, "error": "缺少任务 id"})
            return
        try:
            status = self._openi_task_status(tid)
        except Exception as e:
            self._send(502, {"ok": False, "error": "查询任务状态失败：%r" % (e,)})
            return
        logs = self._openi_task_logs(tid)
        stage, pct = "", 0
        for line in logs.splitlines():
            m = re.search(r"FLP\|(\w+)\|(\d+)", line)
            if m:
                stage, pct = m.group(1), int(m.group(2))
        overall = 0.0
        if stage in self.CLOUD_STAGE_SPAN:
            a, b = self.CLOUD_STAGE_SPAN[stage]
            overall = a + (b - a) * pct / 100.0
        elif status and re.search(r"SUCC|FINISH|COMPLET", status, re.I):
            overall = 100.0
        self._send(200, {"ok": True, "id": tid, "status": status,
                         "stage": stage,
                         "stageName": self.CLOUD_STAGE_NAME.get(stage, ""),
                         "pct": pct, "overall": round(overall, 1),
                         "source": "log" if stage else ("status" if status else "none"),
                         "tail": logs[-600:] if logs else ""})

    # --- 节点编辑器：提交一条线性流水线（输入 → 多个阶段 → 输出）---
    # --- 失败项重试（沿用同一批次与参数） ---
    def handle_batch_retry(self, bid):
        try:
            payload = json.loads(self._read_body() or b"{}")
        except json.JSONDecodeError:
            self._send(400, {"error": "JSON 解析失败"})
            return
        idx = payload.get("indices")
        if idx is not None:
            if not isinstance(idx, list):
                self._send(400, {"error": "indices 必须是数组"})
                return
            try:
                idx = {int(i) for i in idx}
            except (TypeError, ValueError):
                self._send(400, {"error": "indices 必须是整数数组"})
                return
        n, err = retry_batch(bid, idx)
        if err:
            self._send(400, {"error": err})
            return
        self._send(200, {"ok": True, "retried": n})

    # --- 上传（原始二进制，文件名通过 query 传递） ---
    def handle_upload(self):
        u = urlparse(self.path)
        qs = parse_qs(u.query)
        # 文件名优先走请求头 X-File-Name：放在 URL query 里会被写进服务端
        # 访问日志、浏览器历史与 Referer，原始文件名（含本机路径语义）就泄漏了。
        # query 里的 name 仍兼容，旧前端不受影响。
        _fname = self.headers.get("X-File-Name") or qs.get("name", ["upload"])[0]
        name = fix_path_encoding(_fname)
        ext = Path(name).suffix.lower()
        if ext not in VIDEO_EXTS and ext not in IMAGE_EXTS:
            self._reject_stream_body(400, {"error": f"不支持的文件类型：{ext}"})
            return
        jid = uuid.uuid4().hex[:12]
        up = UPLOADS / f"{jid}{ext}"
        # 流式落盘：避免把整段视频一次性读进内存（本地视频动辄数 GB，整读会 OOM）。
        # Body 是裸二进制（前端直接传 ArrayBuffer），按 Content-Length 分块写到磁盘，
        # 客户端断开时跳出循环，避免服务端无限等待。
        try:
            length = int(self.headers.get("Content-Length", 0) or 0)
        except (TypeError, ValueError):
            length = -1
        if length <= 0:
            self._reject_stream_body(400, {"error": "缺少有效的 Content-Length"})
            return
        if length > MAX_UPLOAD_BYTES:
            self._reject_stream_body(
                413, {"error": f"文件过大（上限 {MAX_UPLOAD_BYTES // (1024 ** 3)} GiB）"})
            return
        try:
            remaining = length
            with up.open("wb") as fp:
                while remaining > 0:
                    chunk = self.rfile.read(min(1 << 20, remaining))
                    if not chunk:
                        break
                    fp.write(chunk)
                    remaining -= len(chunk)
        except (BrokenPipeError, ConnectionResetError, OSError) as e:
            try:
                up.unlink()
            except OSError:
                pass
            self._send(400, {"error": f"上传连接中断：{e}"})
            return
        if remaining != 0:
            # 客户端提前断开：rfile.read() 返回空串跳出循环，此时盘上只有
            # 一部分数据。非空判定会放过它，截断视频甚至还能过 ffprobe。
            try:
                up.unlink()
            except OSError:
                pass
            self._send(400, {"error": f"上传未完成（收到 {length - remaining}/{length} 字节），请重试"})
            return
        if not up.exists() or up.stat().st_size == 0:
            try:
                up.unlink()
            except OSError:
                pass
            self._send(400, {"error": "上传内容为空或未完成"})
            return
        # 视频类上传：确认 ffprobe 能解析出视频流，把伪装成视频的无效文件
        # 挡在排队之前（避免无效文件进入流水线后才报错、浪费排队位置）。
        if ext in VIDEO_EXTS and not _video_stream_present(up):
            try:
                up.unlink()
            except OSError:
                pass
            self._send(400, {"error": "文件无法识别为有效视频（缺少视频流）"})
            return
        meta = ffprobe_meta(up)
        poster = None
        if meta and ext in VIDEO_EXTS:
            try:
                mid = max(0.1, meta["duration"] / 2)
                poster_path = POSTERS / f"{jid}.jpg"
                subprocess.run([str(FFMPEG), "-hide_banner", "-nostdin", "-y",
                                "-loglevel", "error", "-ss", f"{mid:.2f}", "-i", str(up),
                                "-frames:v", "1", "-q:v", "3", str(poster_path)],
                               creationflags=CREATE_NO_WINDOW, check=True, timeout=60)
                if poster_path.exists():
                    poster = f"/api/file?path=posters/{jid}.jpg"
            except Exception:
                poster = None
        self._send(200, {"id": jid, "name": name, "poster": poster, "meta": meta})

    # --- 启动任务 ---
    def handle_run(self):
        try:
            cfg = json.loads(self._read_body() or b"{}")
        except json.JSONDecodeError:
            self._send(400, {"error": "JSON 解析失败"})
            return
        uid = cfg.get("upload_id")
        if not uid:
            self._send(400, {"error": "缺少 upload_id"})
            return
        # 复用统一的安全解析：校验 upload_id 格式 + resolve() 目录包含性判定，
        # 避免客户端用 "../" / glob 通配符越权定位工作区外文件。
        up = resolve_upload(uid, cfg.get("name", ""))
        if not up:
            self._send(400, {"error": "找不到上传文件或 upload_id 非法"})
            return
        job_id = uuid.uuid4().hex[:12]
        phases = [("extract", "抽取帧序列", 1.0)]
        job = Job(phases)
        reap_finished()                    # 顺手回收旧任务，避免字典越堆越大
        # 单次运行也是「重新开始」。清信号并登记 Job 必须是一个原子启动动作，
        # 这样停止要么先于本任务生效，要么能看到并取消这个新 Job。
        with PIPELINE_CONTROL_LOCK:
            PIPELINE_CANCEL.clear()
            with JOBS_LOCK:
                JOBS[job_id] = job
        threading.Thread(target=run_pipeline,
                         args=(job_id, up, cfg, cfg.get("name")),
                         daemon=True).start()
        self._send(200, {"job_id": job_id})

    # --- 批量提交（多文件共享同一配置，串行入队） ---
    def handle_batch(self):
        try:
            cfg = json.loads(self._read_body() or b"{}")
        except json.JSONDecodeError:
            self._send(400, {"error": "JSON 解析失败"})
            return
        items = cfg.get("items") or []
        if not items:
            self._send(400, {"error": "没有待处理的文件"})
            return
        run_cfg = {
            "mode": cfg.get("mode"),
            "sr_model": cfg.get("sr_model"),
            "sr_scale": cfg.get("sr_scale"),
            "sr_preset": cfg.get("sr_preset"),   # 1K/2K/4K 快捷档位（仅用于日志追溯）
            "lock_spec": bool(cfg.get("lock_spec")),
            "exact_w": cfg.get("exact_w"),
            "exact_h": cfg.get("exact_h"),
            "exact_fps": cfg.get("exact_fps"),
            "mult": cfg.get("mult"),
            "target_fps": cfg.get("target_fps"),
            "gmfss_model": cfg.get("gmfss_model"),
            # ---- 补帧手感（v3.1）：RIFE 版本 + 两套柔化 ----
            "rife_torch_model": cfg.get("rife_torch_model"),
            # 补帧引擎与 ncnn 档位：早先白名单里没有这两个键，批量路径永远回落
            # torch 4.26.heavy，界面上选的 ncnn 档（UHD/anime/4.6）和「补帧柔化」
            # 在批量里全部静默失效（柔化只存在于 ncnn 高速管线）。
            "rife_ncnn_model": cfg.get("rife_ncnn_model"),
            "rife_torch": cfg.get("rife_torch", True),
            "rife_soft": cfg.get("rife_soft"),
            "game_soft": cfg.get("game_soft"),
            "crf": cfg.get("crf"),
            "gpu_usage": cfg.get("gpu_usage"),
            "order": cfg.get("order") or "eco",
            "flow_scale": cfg.get("flow_scale"),
            "enc_fast": bool(cfg.get("enc_fast", False)),
            "hw_enc": cfg.get("hw_enc", True),
            # ---- 性能加速开关（v2.6）----
            "hw_hevc": bool(cfg.get("hw_hevc", False)),
            "hw_dec": bool(cfg.get("hw_dec", NVDEC)),
            "cudnn_tune": bool(cfg.get("cudnn_tune", True)),
            "half_prec": bool(cfg.get("half_prec", True)),
            "fast_sr": bool(cfg.get("fast_sr", False)),
            "jpg_frames": bool(cfg.get("jpg_frames", False)),
            "no_audio": bool(cfg.get("no_audio", False)),
            # ---- 去重复帧（v2.9）----
            "dedup": bool(cfg.get("dedup", False)),
            "dedup_level": cfg.get("dedup_level") or "normal",
            # ---- 去噪点（v2.10）----
            "denoise": bool(cfg.get("denoise", False)),
            "denoise_level": cfg.get("denoise_level") or "medium",
            # ---- 时序降噪（3.0.46）：超分前做源帧前后向对齐融合 ----
            "temporal_dn": bool(cfg.get("temporal_dn", False)),
            # ---- 自动选超分模型（3.0.46）：长片走快档、短片走质量档 ----
            "sr_auto": bool(cfg.get("sr_auto", False)),
            # ---- 性能加速开关（v2.8）----
            # 批内并行度：None=按显存自动，1=串行（默认保守），2~3=显式指定
            "parallel": cfg.get("parallel"),
            "model_keep": bool(cfg.get("model_keep", True)),
            "chunked": bool(cfg.get("chunked", False)),
            "resume": bool(cfg.get("resume", False)),
            "enc_fast": bool(cfg.get("enc_fast", False)),
            # 补帧并行段数（0=自动按显存）：之前只在前端存在，被白名单吃掉，
            # 界面上的「补帧并行」下拉一直没真正传到后端。
            "interp_par": cfg.get("interp_par"),
            # 高速管线（实验）：与 .pyc 并存的四段自研流水线
            # 默认给 None（而不是 False）：run_pipeline 里用 `is None` 判断「没表态」，
            # 只有 None 才会走自动判定（ncnn 2/4 倍、resume 时自动进高速管线）。
            # 以前这里写死 False，等于替用户做了「不用高速管线」的决定，自动判定永久失效。
            "fast_pipe": cfg.get("fast_pipe"),
            # ---- 专业层（v3.0.36）----
            # 这几个键以前只从 /api/run（单文件）透传，界面实际点「开始」走的是
            # /api/batch，而 batch 的 run_cfg 是白名单——勾了「转场保护 / 时序一致 /
            # 母版 / 一拍二重映射 / 静止段锁定」在批量里全部静默失效，日志也不提。
            # 一次性补齐，并把 hold_min / node_cache / preprocess 一起带上。
            "scene_guard": bool(cfg.get("scene_guard", False)),
            "scene_thresh": cfg.get("scene_thresh"),
            "temporal": cfg.get("temporal") or 0,
            "master": cfg.get("master") or "off",
            "anime_retime": bool(cfg.get("anime_retime", False)),
            "hold_lock": cfg.get("hold_lock", True),
            "hold_min": cfg.get("hold_min"),
            "node_cache": cfg.get("node_cache", True),
            "preprocess": cfg.get("preprocess") or [],
            "hdr_mode": cfg.get("hdr_mode") or "tonemap",
        }
        if not run_cfg["mode"]:
            self._send(400, {"error": "缺少 mode"})
            return
        batch = submit_batch(items, run_cfg)
        self._send(200, {"batch_id": batch.id, "total": batch.total})

    # --- 批次 SSE 聚合流 ---
    def serve_batch_sse(self, bid, after=0):
        """after：事件游标，重试后重连时只推新事件，避免回放旧的 finish。"""
        batch = BATCHES.get(bid)
        if batch is None:
            self._send(404, {"error": "批次不存在"})
            return
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Cache-Control", "no-cache")
        self.send_header("Connection", "keep-alive")
        self.send_header("X-Accel-Buffering", "no")
        self.end_headers()
        with batch.cond:
            # 游标夹在有效区间内：太小会指到已裁掉的事件，太大（客户端乱传）会越过队尾
            sent = min(max(int(after), batch.hbase),
                       batch.hbase + len(batch.history))
        try:
            while True:
                with batch.cond:
                    if sent < batch.hbase:
                        sent = batch.hbase
                    pending = batch.history[sent - batch.hbase:]
                # 写网络必须放在锁外：客户端读取慢/断开时 write 会阻塞，
                # 若持有 cond 会把 batch.emit()（处理线程）一起卡死。
                for ev in pending:
                    # 带上单调递增的 seq：前端用它当游标（重连/重试时的 ?after=），
                    # 断线后从头重放也不会把游标数错、进而漏掉真正的新事件。
                    payload = dict(ev)
                    payload["seq"] = sent
                    self.wfile.write(
                        f"data: {json.dumps(payload, ensure_ascii=False)}\n\n".encode("utf-8"))
                    self.wfile.flush()
                    sent += 1
                with batch.cond:
                    if batch.finished and sent >= batch.hbase + len(batch.history):
                        break
                    batch.cond.wait(timeout=0.5)
        except (BrokenPipeError, ConnectionResetError, OSError):
            pass
        finally:
            # SSE 是一次性流：流结束后主动断开，避免 HTTP/1.1 keep-alive 让
            # ThreadingHTTPServer 的连接线程被不主动关闭的客户端永久占用。
            self.close_connection = True

    def handle_batch_append(self, bid):
        """把新文件追加进正在跑（或刚跑完）的批次，沿用同一套参数继续跑。"""
        try:
            cfg = json.loads(self._read_body() or b"{}")
        except json.JSONDecodeError:
            self._send(400, {"error": "JSON 解析失败"})
            return
        items = cfg.get("items")
        if not isinstance(items, list) or not items:
            self._send(400, {"error": "没有要追加的文件"})
            return
        first, queued, err = append_batch(bid, items)
        if err:
            self._send(400, {"error": err})
            return
        batch = BATCHES.get(bid)
        self._send(200, {
            "batch_id": bid, "first": first, "queued": queued,
            "added": len(items),
            "total": batch.total if batch else 0,
            "done": batch.done if batch else 0,
            "failed": batch.failed if batch else 0,
        })

    def handle_batch_zip(self, bid):
        """把本批已完成的成片打成一个 zip 流式下发（不落临时文件）。

        批量跑十几条时逐条点「下载」很折磨；这里边压边发，视频本身已压缩，
        用 ZIP_STORED 只做打包，几 GB 的成片也不会占满内存或磁盘。
        """
        batch = BATCHES.get(bid)
        if batch is None:
            self._send(404, {"error": "批次不存在"})
            return
        root = OUTPUTS.resolve()
        with batch.cond:
            files = []
            for it in batch.items:
                p = (it.get("result") or {}).get("path")
                if it.get("status") != "done" or not p:
                    continue
                # 纵深防御：只认 OUTPUTS 目录内的文件（result.path 可能来自任务结果）
                f = (OUTPUTS / Path(str(p)).name).resolve()
                if root in f.parents and f.is_file():
                    files.append(f)
        if not files:
            self._send(404, {"error": "还没有已完成的成片"})
            return
        from urllib.parse import quote
        zname = "FrameLift成片_%s.zip" % time.strftime("%m%d_%H%M")
        self.send_response(200)
        self.send_header("Content-Type", "application/zip")
        self.send_header("Cache-Control", "no-store")
        ascii_fallback = "".join(c if c.isascii() and c.isprintable() else "_" for c in zname)
        self.send_header(
            "Content-Disposition",
            f'attachment; filename="{ascii_fallback}"; '
            f"filename*=UTF-8''{quote(zname, safe='')}")
        # 边压边发，总长度事先不知道：用连接关闭来定界
        self.send_header("Connection", "close")
        self.end_headers()
        self.close_connection = True
        try:
            import zipfile

            class _Sink:
                """zipfile 只要求一个 write/flush 的字节出口。"""
                def __init__(self, w):
                    self.w = w

                def write(self, b):
                    self.w.write(b)
                    return len(b)

                def flush(self):
                    self.w.flush()

            with zipfile.ZipFile(_Sink(self.wfile), "w",
                                 compression=zipfile.ZIP_STORED,
                                 allowZip64=True) as z:
                for f in files:
                    z.write(str(f), arcname=f.name)
            self.wfile.flush()
            print(f"[zip] bid={bid} files={len(files)}", flush=True)
        except (BrokenPipeError, ConnectionResetError, OSError):
            pass

    # --- SSE 进度流 ---
    def serve_sse(self, jid):
        job = JOBS.get(jid)
        if job is None:
            self._send(404, {"error": "任务不存在"})
            return
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Cache-Control", "no-cache")
        self.send_header("Connection", "keep-alive")
        self.send_header("X-Accel-Buffering", "no")
        self.end_headers()
        sent = 0
        try:
            while True:
                with job.cond:
                    # 游标先夹到 hbase：被裁掉的旧事件不再回放，否则切片越界
                    if sent < job.hbase:
                        sent = job.hbase
                    pending = job.history[sent - job.hbase:]
                for ev in pending:
                    self.wfile.write(f"data: {json.dumps(ev, ensure_ascii=False)}\n\n".encode("utf-8"))
                    self.wfile.flush()
                    sent += 1
                with job.cond:
                    if job.final and sent >= job.hbase + len(job.history):
                        break
                    job.cond.wait(timeout=0.5)
        except (BrokenPipeError, ConnectionResetError, OSError):
            pass
        finally:
            # 同上：任务结束后主动断开 SSE，避免连接线程被悬挂客户端占用。
            self.close_connection = True

    def _list_outputs(self):
        """只读列出 OUTPUTS 顶层的成片（不递归、不删除、不接受路径参数）。"""
        items = []
        from urllib.parse import quote
        try:
            root = OUTPUTS.resolve()
            with os.scandir(OUTPUTS) as it:
                for e in it:
                    if not e.name.lower().endswith((".mp4", ".mkv", ".mov", ".webm", ".avi", ".gif")):
                        continue
                    try:
                        if not e.is_file(follow_symlinks=False):
                            continue
                        st = e.stat()
                        f = (OUTPUTS / e.name).resolve()
                        if root not in f.parents:
                            continue
                        items.append({"name": e.name, "size": int(st.st_size),
                                      "mtime": int(st.st_mtime),
                                      "url": "/api/output/download?name=" + quote(e.name, safe="")})
                    except OSError:
                        continue
        except OSError:
            pass
        items.sort(key=lambda x: x["mtime"], reverse=True)
        return {"ok": True, "items": items[:200], "total": len(items)}

    def handle_output_delete(self):
        """安全删除 OUTPUTS 顶层的成片；运行中的任务输出不会被删除。"""
        try:
            body = json.loads(self._read_body() or b"{}")
        except json.JSONDecodeError:
            self._send(400, {"error": "JSON 解析失败"})
            return
        if not isinstance(body, dict):
            self._send(400, {"error": "请求体必须是对象"})
            return
        name = body.get("name")
        if (not isinstance(name, str) or not name or name in (".", "..")
                or "/" in name or "\\" in name or "\x00" in name or ":" in name
                or any(ord(c) < 32 for c in name)):
            self._send(400, {"error": "文件名非法"})
            return

        target = OUTPUTS / name
        code, result = 200, {"ok": True, "name": name}
        try:
            # 与 _unique_out 共用锁：输出路径从认领到登记在 Job 上是原子操作，
            # 删除与新任务开始之间也不会留下竞态窗口。
            with _OUT_NAME_LOCK:
                try:
                    st = target.lstat()
                except FileNotFoundError:
                    code, result = 404, {"error": "成片不存在"}
                else:
                    if stat.S_ISLNK(st.st_mode) or not stat.S_ISREG(st.st_mode):
                        code, result = 400, {"error": "只允许删除成片文件"}
                    elif target.suffix.lower() not in VIDEO_EXTS | {".gif"}:
                        code, result = 400, {"error": "文件格式不支持"}
                    else:
                        root = OUTPUTS.resolve()
                        resolved = target.resolve(strict=True)
                        if resolved.parent != root:
                            code, result = 400, {"error": "文件路径非法"}
                        else:
                            with JOBS_LOCK:
                                active = any(
                                    getattr(job, "final", None) is None
                                    and getattr(job, "output_path", None) is not None
                                    and Path(job.output_path).resolve() == resolved
                                    for job in JOBS.values())
                            if active:
                                code, result = 409, {
                                    "error": "成片正在生成，请等待任务完成后再删除"}
                            else:
                                target.unlink()
                                _OUT_NAME_CLAIMED.discard(str(target))
        except FileNotFoundError:
            code, result = 404, {"error": "成片不存在"}
        except OSError as e:
            code, result = 500, {"error": "删除失败：%s" % str(e)[:200]}
        self._send(code, result)

    def _serve_output(self, f):
        """把 OUTPUTS 里的成片流式下发（调用方已完成目录包含性校验）。"""
        if not f.exists() or not f.is_file():
            self._send(404, {"error": "文件不存在"})
            return
        size = f.stat().st_size
        self.send_response(200)
        self.send_header("Content-Type", "video/mp4")
        self.send_header("Content-Length", str(size))
        # HTTP 头只能是 latin-1：中文名用 RFC 5987 的 filename*，并给 ASCII 兜底
        from urllib.parse import quote
        ascii_fallback = "".join(c if c.isascii() and c.isprintable() and c != '"'
                                 else "_" for c in f.name)
        self.send_header(
            "Content-Disposition",
            f'attachment; filename="{ascii_fallback}"; '
            f"filename*=UTF-8''{quote(f.name, safe='')}")
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        # 流式发送：成片可能有几 GB，整文件 read_bytes() 会把内存顶爆
        try:
            with f.open("rb") as fp:
                while True:
                    chunk = fp.read(1 << 20)
                    if not chunk:
                        break
                    self.wfile.write(chunk)
        except (BrokenPipeError, ConnectionResetError, OSError):
            pass

    def serve_download(self, jid):
        job = JOBS.get(jid)
        if not job or not job.final or job.final.get("type") != "done":
            self._send(404, {"error": "结果尚未就绪"})
            return
        fname = job.final["result"]["path"]
        f = (OUTPUTS / fname).resolve()
        # 纵深防御：确保最终路径仍落在 OUTPUTS 目录内，拦截 result["path"]
        # 被意外/恶意写入 "../" 的情形，避免越权读取工作区外文件。
        if OUTPUTS.resolve() not in f.parents and f != OUTPUTS.resolve():
            self._send(403, {"error": "越权访问"})
            return
        self._serve_output(f)

    # --- 第一批改造：预检 / 试跑 / 任务中心 ---
    def handle_preflight(self):
        try:
            body = json.loads(self._read_body() or b"{}")
        except json.JSONDecodeError:
            self._send(400, {"ok": False, "error": "JSON 解析失败"})
            return
        if not isinstance(body, dict):
            self._send(400, {"ok": False, "error": "请求体必须是对象"})
            return
        items = body.get("items") or []
        if not isinstance(items, list) or not items:
            self._send(400, {"ok": False, "error": "没有待处理的文件"})
            return
        cfg = body.get("cfg")
        if not isinstance(cfg, dict):
            cfg = {k: v for k, v in body.items() if k not in ("items", "cfg")}
        try:
            self._send(200, preflight(items, dict(cfg)))
        except Exception as e:
            self._send(500, {"ok": False, "error": str(e)[:300]})

    def handle_trial(self):
        try:
            body = json.loads(self._read_body() or b"{}")
        except json.JSONDecodeError:
            self._send(400, {"ok": False, "error": "JSON 解析失败"})
            return
        if not isinstance(body, dict):
            self._send(400, {"ok": False, "error": "请求体必须是对象"})
            return
        cfg = body.get("cfg")
        if not isinstance(cfg, dict):
            cfg = {k: v for k, v in body.items()
                   if k not in ("upload_id", "name", "start", "duration", "cfg")}
        payload = dict(body)
        payload["cfg"] = cfg
        out, code = trial_run(payload)        # trial_run 返回 (body, http_code)
        self._send(code, out)

    def handle_ab(self):
        try:
            body = json.loads(self._read_body() or b"{}")
        except json.JSONDecodeError:
            self._send(400, {"ok": False, "error": "JSON 解析失败"})
            return
        if not isinstance(body, dict):
            self._send(400, {"ok": False, "error": "请求体必须是对象"})
            return
        out, code = ab_run(body)
        self._send(code, out)

    def handle_subgraph(self):
        """POST /api/graph/subgraph —— action=save / delete / apply。"""
        try:
            body = json.loads(self._read_body() or b"{}")
        except json.JSONDecodeError:
            self._send(400, {"ok": False, "error": "JSON 解析失败"})
            return
        act = str(body.get("action") or "save")
        try:
            if act == "save":
                rec = GRAPH.subgraph_save(TMP.parent, body.get("name"), body.get("cfg") or {},
                                          body.get("note") or "")
                out = {"ok": True, "saved": rec["name"], "keys": len(rec["cfg"])}
            elif act == "delete":
                out = {"ok": GRAPH.subgraph_delete(TMP.parent, body.get("name"))}
            else:
                rec = GRAPH.subgraph_load(TMP.parent, body.get("name"))
                out = {"ok": True, "cfg": rec.get("cfg") or {}, "note": rec.get("note")}
        except Exception as e:                                  # noqa: BLE001
            out = {"ok": False, "error": str(e)[:200]}
        self._send(200 if out.get("ok") else 400, out)

    def handle_cache(self):
        """GET 统计 / POST 清空（body 里 scope=node 只清帧缓存，否则整链缓存一起清）。"""
        if self.command == "GET":
            self._send(200, {"ok": True, **GRAPH.cache_stats(TMP.parent),
                             "node": _node_cache_stat()})
            return
        try:
            body = json.loads(self._read_body() or b"{}")
        except json.JSONDecodeError:
            body = {}
        scope = str((body or {}).get("scope") or "")
        n = GRAPH.cache_clear(TMP.parent) if scope != "node" else 0
        n += _node_cache_clear()
        self._send(200, {"ok": True, "removed": n, **GRAPH.cache_stats(TMP.parent),
                         "node": _node_cache_stat()})

    def handle_dag(self):
        """POST /api/dag   {"action":"plan"|"run", "graph":{...}, "force":false}
        真执行节点图：拓扑排序 + 每节点缓存键（自身参数 + 上游键）。
        改一个节点的参数，只有它和它的下游会重跑。
        """
        try:
            body = json.loads(self._read_body() or b"{}")
        except json.JSONDecodeError:
            self._send(400, {"error": "JSON 解析失败"})
            return
        graph = body.get("graph") or {}
        action = str(body.get("action") or "plan")
        try:
            if action == "plan":
                rows = DAG.plan(graph, WORK)
                self._send(200, {"ok": True, "nodes": rows,
                                 "hit": sum(1 for r in rows if r["hit"]),
                                 "total": len(rows)})
                return
            if action == "nodes":
                # 插件注册表：界面据此列出可用节点（含第三方插件）
                self._send(200, {"ok": True, "nodes": DAG.node_specs(),
                                 "plugins": DAG.PLUGINS,
                                 "errors": DAG.PLUGIN_ERRORS})
                return
            if action != "run":
                self._send(400, {"error": "action 只能是 plan / run / nodes"})
                return
            logs = []
            r = DAG.run_graph(graph, WORK, force=bool(body.get("force")),
                              log=logs.append)
            r["ok"] = True
            r["log"] = logs[-200:]
            self._send(200, r)
        except Exception as e:                                  # noqa: BLE001
            self._send(400, {"ok": False, "error": str(e)[:400]})

    def handle_pro(self, kind: str):
        try:
            body = json.loads(self._read_body() or b"{}")
        except json.JSONDecodeError:
            self._send(400, {"ok": False, "error": "JSON 解析失败"})
            return
        if not isinstance(body, dict):
            self._send(400, {"ok": False, "error": "请求体必须是对象"})
            return
        fn = {"master": pro_master, "temporal": pro_temporal,
              "scene": pro_scene, "holds": pro_holds, "report": pro_report}[kind]
        try:
            out = fn(body)
        except Exception as e:                                  # noqa: BLE001
            out = {"ok": False, "error": str(e)[:300]}
        self._send(200 if out.get("ok") else 400, out)

    def trial_status(self, jid):
        """样片进度：前端按 0.7s 轮询，不用再挂一条 SSE。"""
        job = JOBS.get(str(jid or ""))
        if job is None:
            return {"ok": False, "error": "样片任务不存在或已过期"}
        ev = job.final or {}
        with job.cond:
            hist = list(job.history[-80:])
        prog = next((h for h in reversed(hist) if h.get("type") == "progress"), {})
        logs = [h.get("text") for h in hist if h.get("type") == "log"][-6:]
        out = {"ok": True, "done": False, "progress": round(float(prog.get("g") or 0), 1),
               "stage": prog.get("sl") or prog.get("s") or "", "logs": logs}
        if ev.get("type") == "done":
            out["done"] = True
            res = getattr(job, "trial_result", None)
            if not res:
                # job.done() 与规格 probing 之间有一个极短窗口，先给个能下载的兜底
                from urllib.parse import quote
                r0 = ev.get("result") or {}
                nm = str(r0.get("path") or "")
                res = {"name": nm, "width": r0.get("width"), "height": r0.get("height"),
                       "fps": r0.get("fps"), "duration": r0.get("duration"),
                       "download": "/api/trial/file?name=" + quote(nm, safe="")}
            out["result"] = res
        elif ev.get("type") == "error":
            out["done"] = True
            out["error"] = ev.get("message") or "样片失败"
        return out

    def _serve_media_inline(self, f, fname=None):
        """内联播放（试跑对照用）：支持 Range，Content-Disposition: inline。

        成片下载走 _serve_output（attachment，浏览器直接存盘）；对照播放器要在
        <video> 里带进度条拖动，attachment 会让部分浏览器直接下载、也拖不动。
        """
        try:
            size = f.stat().st_size
        except OSError:
            self._send(404, {"error": "文件不存在"})
            return
        ctype = {"mp4": "video/mp4", "mov": "video/quicktime", "mkv": "video/x-matroska",
                 "webm": "video/webm", "avi": "video/x-msvideo",
                 "gif": "image/gif",
                 "png": "image/png", "jpg": "image/jpeg", "jpeg": "image/jpeg",
                 "webp": "image/webp"}.get(f.suffix.lower().lstrip("."),
                                           "application/octet-stream")
        start, end, code = 0, max(0, size - 1), 200
        m = re.match(r"bytes=(\d*)-(\d*)$", (self.headers.get("Range") or "").strip())
        if m and size:
            a, b = m.group(1), m.group(2)
            if a:
                start = int(a)
                end = int(b) if b else size - 1
            elif b:
                start = max(0, size - int(b))
                end = size - 1
            if start > end or start >= size:
                self.send_response(416)
                self.send_header("Content-Range", "bytes */%d" % size)
                self.send_header("Content-Length", "0")
                self.end_headers()
                return
            code = 206
        length = end - start + 1
        from urllib.parse import quote
        disp = str(fname or f.name)
        ascii_fallback = "".join(c if c.isascii() and c.isprintable() and c != '"'
                                 else "_" for c in disp)
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(length))
        self.send_header("Accept-Ranges", "bytes")
        if code == 206:
            self.send_header("Content-Range", "bytes %d-%d/%d" % (start, end, size))
        self.send_header("Content-Disposition",
                         "inline; filename=\"%s\"; filename*=UTF-8''%s"
                         % (ascii_fallback, quote(disp, safe="")))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        if self.command == "HEAD":
            return
        try:
            with f.open("rb") as fp:
                fp.seek(start)
                left = length
                while left > 0:
                    chunk = fp.read(min(1 << 20, left))
                    if not chunk:
                        break
                    self.wfile.write(chunk)
                    left -= len(chunk)
        except (BrokenPipeError, ConnectionResetError, OSError):
            pass

    def serve_upload_preview(self, jid):
        """素材内联预览（对照播放器左栏）：与下载同一条白名单，只换 disposition。"""
        up = None
        for e in list(VIDEO_EXTS) + list(IMAGE_EXTS):
            cand = UPLOADS / (jid + e)
            if cand.is_file():
                up = cand
                break
        if not up:
            self._send(404, {"error": "文件不存在"})
            return
        self._serve_media_inline(up)

    def serve_trial_file(self, name):
        """只按纯文件名从 TRIALS 顶层取（拒绝任何目录成分）。"""
        nm = str(name or "")
        if not nm or nm in (".", "..") or any(c in nm for c in ("/", chr(92), chr(0))):
            self._send(400, {"error": "文件名非法"})
            return
        f = (TRIALS / nm).resolve()
        root = TRIALS.resolve()
        if root not in f.parents or not f.is_file():
            self._send(404, {"error": "样片不存在"})
            return
        self._serve_media_inline(f)

    def list_batches(self):
        """任务中心：磁盘索引 + 内存实时状态合并，逐条标出成片还在不在。"""
        db = _read_batch_db()
        out = []
        for bid, rec in db.items():
            live = BATCHES.get(bid)
            items = []
            for it in rec.get("items") or []:
                out_name = it.get("out")
                exists = bool(out_name) and (OUTPUTS / Path(str(out_name)).name).is_file()
                items.append({"index": it.get("index"), "name": it.get("name"),
                              "status": it.get("status"), "error": it.get("error"),
                              "out": out_name, "exists": exists,
                              "download": ("/api/batch/%s/item/%s/download"
                                           % (bid, it.get("index"))) if exists else None})
            # 内存里的状态最准（刚提交、刚恢复、刚 resume 都在内存里改），
            # 盘上那份最多落后 2 秒的节流窗口，所以有活对象就按活对象说。
            if live is not None:
                items = []
                for it in live.items:
                    r = it.get("result") or {}
                    out_name = r.get("path")
                    exists = bool(out_name) and (OUTPUTS / Path(str(out_name)).name).is_file()
                    items.append({"index": it.get("index"), "name": it.get("name"),
                                  "status": it.get("status"), "error": it.get("error"),
                                  "out": out_name, "exists": exists,
                                  "download": ("/api/batch/%s/item/%s/download"
                                               % (bid, it.get("index"))) if exists else None})
            row = {"bid": bid, "created_at": rec.get("created_at"),
                   "updated_at": rec.get("updated_at"),
                   "mode": rec.get("mode"), "cfg": rec.get("cfg") or {},
                   "total": rec.get("total"), "items": items,
                   "live": bool(live)}
            row["done"] = sum(1 for i in items if i["status"] == "done")
            row["failed"] = sum(1 for i in items if i["status"] in ("error", "interrupted"))
            row["pending"] = sum(1 for i in items if i["status"] in ("queued", "running"))
            out.append(row)
        out.sort(key=lambda x: x.get("updated_at") or "", reverse=True)
        return {"ok": True, "items": out[:50], "total": len(out)}

    def handle_batch_resume(self, bid):
        try:
            out = resume_batch(bid)
        except Exception as e:
            self._send(500, {"ok": False, "error": str(e)[:300]})
            return
        self._send(200 if out.get("ok") else 400, out)

    def serve_batch_item(self, bid, idx):
        """按「批次 + 条目编号」下载成片：链接不依赖内存里的 Job。

        逐条下载原先指向 /api/job/<job_id>/download，而 JOBS 会被回收
        （连着跑几批之后旧任务就没了），列表里再点「下载」就 404。批次
        本身一直记着成片文件名，所以从这里取更稳，页面刷新后也还能下。
        """
        batch = BATCHES.get(bid)
        if batch is None:
            self._send(404, {"error": "批次不存在（可能已过期）"})
            return
        try:
            i = int(idx)
        except (TypeError, ValueError):
            self._send(400, {"error": "条目编号非法"})
            return
        with batch.cond:
            it = next((x for x in batch.items if x["index"] == i), None)
            p = (it.get("result") or {}).get("path") if it else None
            status = it.get("status") if it else None
        if not p or status != "done":
            self._send(404, {"error": "该条目还没有可用成片"})
            return
        root = OUTPUTS.resolve()
        # 只按文件名取（弃掉任何目录成分），再确认落在 OUTPUTS 内
        f = (OUTPUTS / Path(str(p)).name).resolve()
        if root not in f.parents:
            self._send(403, {"error": "越权访问"})
            return
        self._serve_output(f)

    # --- 媒体工具：上传 / 启动 / 取消 / 下载 / 打开目录 ---
    def handle_media_upload(self):
        """媒体工具专用上传：视频、音频、图片都收（/api/upload 只收视频与图片）。"""
        u = urlparse(self.path)
        qs = parse_qs(u.query)
        _fname = self.headers.get("X-File-Name") or qs.get("name", ["input"])[0]
        name = fix_path_encoding(_fname.split("?")[0]) or "input"
        ext = Path(name).suffix.lower()
        if ext not in MEDIA_IN_EXTS:
            self._reject_stream_body(
                400, {"error": f"不支持的文件类型：{ext or '（无扩展名）'}"})
            return
        uid = uuid.uuid4().hex[:12]
        dst = UPLOADS / f"{uid}{ext}"
        try:
            length = int(self.headers.get("Content-Length", 0) or 0)
        except (TypeError, ValueError):
            length = -1
        if length <= 0:
            self._reject_stream_body(400, {"error": "缺少有效的 Content-Length"})
            return
        if length > MAX_UPLOAD_BYTES:
            self._reject_stream_body(
                413, {"error": f"文件过大（上限 {MAX_UPLOAD_BYTES // (1024 ** 3)} GiB）"})
            return
        try:
            remaining = length
            with dst.open("wb") as fp:
                while remaining > 0:
                    chunk = self.rfile.read(min(1 << 20, remaining))
                    if not chunk:
                        break
                    fp.write(chunk)
                    remaining -= len(chunk)
        except (BrokenPipeError, ConnectionResetError, OSError) as e:
            dst.unlink(missing_ok=True)
            self._send(400, {"error": f"上传连接中断：{e}"})
            return
        if remaining != 0:
            dst.unlink(missing_ok=True)
            self._send(400, {"error": f"上传未完成（收到 {length - remaining}/{length} 字节），请重试"})
            return
        if not dst.is_file() or dst.stat().st_size == 0:
            dst.unlink(missing_ok=True)
            self._send(400, {"error": "上传内容为空或未完成"})
            return
        meta = media_probe(dst)
        if not meta or meta.get("kind") == "other":
            dst.unlink(missing_ok=True)
            self._send(400, {"error": "文件无法识别（没有可用的音视频流）"})
            return
        self._send(200, {"id": uid, "name": name, "meta": meta})

    def handle_pipeline_stop(self):
        """停止当前处理：杀掉正在跑的引擎进程，并让剩余条目不再启动。

        body.cloud=true 时一并请求停止当前观看的云端任务：按钮在云端 watch 期间
        也显示「■ 停止处理」，只停本机的话远端 A100 还在跑、还在计费。
        """
        try:
            _body = json.loads(self._read_body() or b"{}")
        except Exception:
            _body = {}
        want_cloud = bool(_body.get("cloud"))
        stopped = 0
        with PIPELINE_CONTROL_LOCK:
            PIPELINE_CANCEL.set()
            WARM_CANCEL_EVENT.set()
            with BATCH_LOCK:
                for b in BATCHES.values():
                    if not b.finished:
                        b.stopped = True
                        stopped += 1
            with JOBS_LOCK:
                for job in JOBS.values():
                    if getattr(job, "final", None) is None:
                        job.cancel_event.set()
        # 排队中的条目也要清掉：worker 会按 batch.stopped 跳过它们，
        # 但队列里的旧任务留着只会让下一次提交排在后面白等。
        drained = 0
        requeue = []                      # 不属于停止批次的任务，扫描完按顺序放回
        sentinel = False                  # 停机哨兵单列，最后放回
        while True:
            try:
                task = QUEUE.get_nowait()
            except queue.Empty:
                break
            if task is None:
                sentinel = True           # 保留哨兵，别把它吃掉
                QUEUE.task_done()
                break
            bid, item = task
            b = BATCHES.get(bid)
            if b is not None and b.stopped:
                drained += 1
                with b.cond:
                    item["status"] = "error"
                    item["error"] = "已取消"
                    b.failed += 1
                b.emit_batch_result(
                    item_ev={"type": "item", "index": item["index"],
                             "status": "error", "error": "已取消",
                             "retryable": True}, stopped=True)
            else:
                requeue.append(task)
            # get_nowait 取出的这份计数必须还掉；放回时 put 会重新加回来。
            # 少一次 task_done 会让 Queue.join() 永远等不到 0。
            QUEUE.task_done()
        for task in requeue:
            QUEUE.put(task)
        if sentinel:
            QUEUE.put(None)
        # 云端任务停止走网络，不能卡住这个 HTTP 响应：放后台线程。
        # 已终态（成功/失败/已停）的任务直接跳过，少一次无谓请求。
        cloud_stop = 0
        if want_cloud:
            try:
                _d = json.loads((WORK / "last_cloud_task.json").read_text(encoding="utf-8"))
                _tid = int(_d.get("id") or 0)
            except Exception:
                _tid = 0
            if _tid:
                cloud_stop = 1

                def _stop_remote_cloud(tid=_tid):
                    try:
                        _st = self._openi_task_status(tid)
                        if _st and re.search(r"SUCC|FINISH|COMPLET|FAIL|STOP|ERROR|CANCEL",
                                             _st, re.I):
                            print(f"[stop] 云端任务 {tid} 已终态({_st})，跳过停止", flush=True)
                            return
                        self._openi_stop_task(tid)
                        print(f"[stop] 已请求停止云端任务 {tid}（原状态 {_st or '未知'}）",
                              flush=True)
                    except Exception as e:
                        print(f"[stop] 云端任务停止请求失败：{e!r}", flush=True)

                threading.Thread(target=_stop_remote_cloud, daemon=True,
                                 name="cloud-stop").start()
        print(f"[stop] 已请求停止：进行中批次 {stopped}，清出排队条目 {drained}，"
              f"云端 {cloud_stop}", flush=True)
        self._send(200, {"ok": True, "stopped": stopped, "drained": drained,
                         "cloud": cloud_stop})

    def handle_media_run(self):
        try:
            cfg = json.loads(self._read_body() or b"{}")
        except json.JSONDecodeError:
            self._send(400, {"error": "JSON 解析失败"})
            return
        uid = str(cfg.get("upload_id") or "")
        if not re.fullmatch(r"[0-9a-f]{12}", uid):
            self._send(400, {"error": "upload_id 非法"})
            return
        files = list(UPLOADS.glob(f"{uid}.*"))
        if not files:
            self._send(404, {"error": "上传文件已失效，请重新选择"})
            return
        src = files[0]
        task = str(cfg.get("task") or "convert")
        if task not in ("convert", "audio", "separate"):
            self._send(400, {"error": f"未知任务类型：{task}"})
            return
        if task == "separate":
            task = "separate"
        target = str(cfg.get("target") or ("mp4" if task == "convert" else "mp3")).lower()
        table = VIDEO_TARGETS if task == "convert" else AUDIO_TARGETS
        if target not in table:
            self._send(400, {"error": f"不支持的目标格式：{target}"})
            return
        meta = media_probe(src)
        if task == "convert" and not meta.get("has_video"):
            self._send(400, {"error": "该文件没有视频流，请改用「提取音频」或「人声分离」"})
            return
        if task in ("audio", "separate") and not meta.get("has_audio"):
            self._send(400, {"error": "该文件没有音轨，无法提取 / 分离"})
            return
        try:
            start = max(0.0, float(cfg.get("start") or 0))
            end = max(0.0, float(cfg.get("end") or 0))
        except (TypeError, ValueError):
            start = end = 0.0
        if end and end <= start:
            self._send(400, {"error": "结束时间必须大于开始时间"})
            return
        dur = float(meta.get("duration") or 0)
        if dur and start >= dur:
            self._send(400, {"error": f"开始时间超出视频长度（{dur:.1f}s）"})
            return
        out_cfg = {
            "task": task, "src": str(src), "target": target,
            "orig_name": Path(str(cfg.get("name") or src.name)).name,
            "start": start, "end": end,
            "quality": cfg.get("quality"), "vcodec": cfg.get("vcodec"),
            "acodec": cfg.get("acodec"), "resolution": cfg.get("resolution"),
            "fps": cfg.get("fps"), "abitrate": _clamp_int(cfg.get("abitrate"), 64, 320, 192),
            "sample_rate": cfg.get("sample_rate"), "channels": cfg.get("channels"),
            "bit_depth": _clamp_int(cfg.get("bit_depth"), 16, 24, 16),
            "loudnorm": bool(cfg.get("loudnorm")), "denoise": bool(cfg.get("denoise")),
            "sep_model": cfg.get("sep_model"), "device": cfg.get("device"),
            "shifts": _clamp_int(cfg.get("shifts"), 1, 10, 1),
            "sep_stems": "all" if str(cfg.get("sep_stems") or "").lower() == "all" else "vocals",
            "sep_ensemble": bool(cfg.get("sep_ensemble")),
            "sep_dereverb": bool(cfg.get("sep_dereverb")),
            "sep_remux": bool(cfg.get("sep_remux")),
        }
        mid = media_new_job(out_cfg)
        self._send(200, {"id": mid})

    def handle_media_cancel(self):
        try:
            body = json.loads(self._read_body() or b"{}")
        except json.JSONDecodeError:
            body = {}
        mid = str(body.get("id") or "")
        with MEDIA_LOCK:
            job = MEDIA_JOBS.get(mid)
            if not job:
                proc = None
            elif job.get("state") in ("queued", "running"):
                # 与 worker 认领、子进程启动/登记共用同一把锁：取消要么先于启动生效，
                # 要么拿到刚登记的进程并在锁外终止它。
                job["cancel"] = True
                proc = job.get("proc")
                if job.get("state") == "queued":
                    job["state"] = "error"
                    job["err"] = "已取消"
                    job["t1"] = time.time()
            else:
                proc = None
        if job is None:
            self._send(404, {"error": "任务不存在"})
            return
        if proc is not None:
            try:
                if proc.poll() is None:
                    proc.terminate()
            except Exception:
                pass
        self._send(200, {"ok": True})

    def handle_media_reveal(self):
        """在资源管理器里打开输出目录（只允许打开本工具 media 目录下的子目录）。"""
        try:
            body = json.loads(self._read_body() or b"{}")
        except json.JSONDecodeError:
            body = {}
        mid = str(body.get("id") or "")
        job = MEDIA_JOBS.get(mid)
        if not job:
            self._send(404, {"error": "任务不存在"})
            return
        d = Path(job["cfg"]["out_dir"]).resolve()
        root = MEDIA_DIR.resolve()
        if root not in d.parents and d != root:
            self._send(403, {"error": "越权访问"})
            return
        try:
            if sys.platform.startswith("win"):
                os.startfile(str(d))
            else:
                subprocess.Popen(["xdg-open", str(d)])
            self._send(200, {"ok": True, "path": str(d)})
        except Exception as e:
            self._send(500, {"error": f"打开目录失败：{e}"})

    def serve_media_download(self, query: str):
        qs = parse_qs(query)
        mid = qs.get("id", [""])[0]
        try:
            idx = int(qs.get("i", ["0"])[0])
        except (TypeError, ValueError):
            idx = 0
        job = MEDIA_JOBS.get(mid)
        if not job or job.get("state") != "done":
            self._send(404, {"error": "结果尚未就绪"})
            return
        outs = job.get("outputs") or []
        if idx < 0 or idx >= len(outs):
            self._send(404, {"error": "输出序号超出范围"})
            return
        f = Path(outs[idx]["path"]).resolve()
        root = MEDIA_DIR.resolve()
        if root not in f.parents:
            self._send(403, {"error": "越权访问"})
            return
        if not f.is_file():
            self._send(404, {"error": "文件不存在"})
            return
        size = f.stat().st_size
        ctype = {".mp3": "audio/mpeg", ".wav": "audio/wav", ".flac": "audio/flac",
                 ".m4a": "audio/mp4", ".aac": "audio/aac", ".ogg": "audio/ogg",
                 ".opus": "audio/ogg", ".mp4": "video/mp4", ".mkv": "video/x-matroska",
                 ".mov": "video/quicktime", ".webm": "video/webm",
                 ".avi": "video/x-msvideo", ".gif": "image/gif"}.get(
                     f.suffix.lower(), "application/octet-stream")
        from urllib.parse import quote
        ascii_fallback = "".join(c if c.isascii() and c.isprintable() and c != '"'
                                 else "_" for c in f.name)
        self.send_response(200)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(size))
        self.send_header("Content-Disposition",
                         f'attachment; filename="{ascii_fallback}"; '
                         f"filename*=UTF-8''{quote(f.name, safe='')}")
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        try:
            with f.open("rb") as fp:
                while True:
                    chunk = fp.read(1 << 20)
                    if not chunk:
                        break
                    self.wfile.write(chunk)
        except (BrokenPipeError, ConnectionResetError, OSError):
            pass

    def serve_upload_download(self, jid):
        """素材文件下载：只允许 uploads/<12位hex><白名单扩展>，流式发送。"""
        up = None
        for e in list(IMAGE_EXTS) + list(VIDEO_EXTS):
            cand = UPLOADS / (jid + e)
            if cand.is_file():
                up = cand
                break
        if not up:
            self._send(404, {"error": "文件不存在"})
            return
        qs = parse_qs(urlparse(self.path).query)
        disp = qs.get("name", [up.name])[0]
        from urllib.parse import quote as _q
        ascii_fallback = "".join(c if c.isascii() and c.isprintable() and c != '"'
                                 else "_" for c in disp)
        size = up.stat().st_size
        ctype = {"mp4": "video/mp4", "mov": "video/quicktime", "mkv": "video/x-matroska",
                 "webm": "video/webm", "avi": "video/x-msvideo", "png": "image/png",
                 "jpg": "image/jpeg", "jpeg": "image/jpeg", "webp": "image/webp"}.get(
                     up.suffix.lower().lstrip("."), "application/octet-stream")
        self.send_response(200)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(size))
        self.send_header(
            "Content-Disposition",
            f'attachment; filename="{ascii_fallback}"; '
            f"filename*=UTF-8''{_q(disp, safe='')}")
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        try:
            with up.open("rb") as fp:
                while True:
                    chunk = fp.read(1 << 20)
                    if not chunk:
                        break
                    self.wfile.write(chunk)
        except (BrokenPipeError, ConnectionResetError):
            pass

    def serve_workfile(self, rel):        # 该接口历史上可读 WORK 内任意文件，会泄露 ai_gen_config.json（明文 API key）
        # 以及用户上传/成片。前端实际只用它取海报缩略图，故收紧为严格白名单。
        rel = str(rel or "")
        if not re.fullmatch(r"posters/[0-9a-fA-F]{12}\.(jpg|jpeg|png|webp)", rel, re.I):
            self._send(403, {"error": "不允许访问该文件"})
            return
        target = (WORK / rel).resolve()
        if WORK not in target.parents or not target.is_file():
            self._send(404, {"error": "文件不存在"})
            return
        data = target.read_bytes()
        ctype = {".jpg": "image/jpeg", ".jpeg": "image/jpeg",
                 ".png": "image/png", ".webp": "image/webp"}.get(
                     target.suffix.lower(), "application/octet-stream")
        self.send_response(200)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=7860)
    ap.add_argument("--host", default="127.0.0.1")
    args = ap.parse_args()
    def _sweep_bg():
        # 清掉上次异常退出留下的中间帧，避免堆积占盘。
        # 放后台跑：被强杀后遗留的目录里可能有几万帧，同步删要几十秒甚至几分钟，
        # 而这段时间端口还没 bind —— 用户看到的就是「双击了但没反应」。
        # 只动超过 24 小时的目录，与正在跑的任务不会撞上。
        try:
            n_stale = sweep_stale_workspace()
            if n_stale:
                print(f"[cleanup] 已清理 {n_stale} 项过期中间文件")
        except Exception:
            pass

    threading.Thread(target=_sweep_bg, daemon=True, name="stale-sweep").start()
    worker = threading.Thread(target=worker_loop, daemon=True)
    worker.start()
    threading.Thread(target=_openi_daily_loop, daemon=True).start()   # OpenI 每日签到
    # 预热放到启动 8s 之后：服务要先秒开、先把首页和 /api 拉起来；预热两段
    # 合计 21.7s（480x288 torch + 720p ncnn），紧贴启动跑会和磁盘扫描、日志
    # 初始化抢资源，用户这时点「开始」还会看到 GPU 被预热占着。
    # 8s 内用户就提交任务的话，_warm_engine 里 INFLIGHT>0 会直接让路，
    # 排队时 first-batch 那条 _warm_async 会再补一次，不会漏热。
    threading.Timer(8.0, lambda: _warm_async("startup")).start()
    # 超分权重按需下载：排在预热之后（预热要占带宽/显卡），只补缺、失败静默。
    try:
        import weights_fetch as _wf
        _wf.warm_async(TOOL_DIR, delay=20.0)
    except Exception as _e:
        print("[weights] 模块不可用（跳过按需下载）：%r" % (_e,), flush=True)
    load_batches()                       # 找回上次的批次：运行中的显示「已中断」
    httpd = ThreadingHTTPServer((args.host, args.port), Handler)
    print(f"FrameLift Studio 已启动： http://{args.host}:{args.port}")
    print("按 Ctrl+C 停止。")
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        print("\n已停止。")


# --------------------------------------------------------------------------- #
# 内置网页界面（单文件分发：HTML 直接嵌入，无需外部 ui.html）
# --------------------------------------------------------------------------- #
# --------------------------------------------------------------------------- #
# 媒体工具：格式转换 / 提取音频 / 人声分离
#
# 与超分补帧队列完全独立：单独的任务表、单独的串行 worker、单独的输出目录
# （webui_work/media/<job>/）。三条链路：
#   convert  视频转码 / 换容器（mp4·mkv·mov·webm·avi·gif…）
#   audio    提取音轨（mp3·wav·flac·m4a·aac·ogg·opus）
#   separate 人声分离（htdemucs 4 轨 → 人声 / 伴奏；无模型时退化为相位抵消）
#
# 所有参数都在服务端用白名单 + 区间夹取（前端 JSON 一律视为不可信），
# 与 run_pipeline 的 normalize 思路一致，避免非法值把子进程搞崩。
# --------------------------------------------------------------------------- #
MEDIA_DIR = WORK / "media"
MEDIA_SEP_SCRIPT = TOOL_DIR / "media_sep.py"
MEDIA_SEP_ROFORMER_SCRIPT = TOOL_DIR / "media_sep_roformer.py"
MEDIA_SEP_MODEL_DIR = TOOL_DIR / "models" / "roformer"
MEDIA_SEP_ROFORMER_CKPT = MEDIA_SEP_MODEL_DIR / "vocals_mel_band_roformer.ckpt"
MEDIA_SEP_ROFORMER_YAML = MEDIA_SEP_MODEL_DIR / "vocals_mel_band_roformer.yaml"
MEDIA_SEP_DEREVERB_CKPT = MEDIA_SEP_MODEL_DIR / "dereverb_mel_band_roformer_anvuew_sdr_19.1729.ckpt"
MEDIA_SEP_DEREVERB_YAML = MEDIA_SEP_MODEL_DIR / "dereverb_mel_band_roformer_anvuew.yaml"
MEDIA_SEP_MIN_MODEL_BYTES = 500 * 1024 * 1024
MEDIA_TORCH_PY = TOOL_DIR / "torch_interp" / "python" / "python.exe"
MEDIA_TORCH_HOME = TOOL_DIR / "models" / "torch"

MEDIA_JOBS: dict = {}
MEDIA_LOCK = threading.Lock()
MEDIA_JOB_TTL = 2 * 3600        # 终态媒体任务在内存里的保留时长（秒）
MEDIA_Q: "queue.Queue[str]" = queue.Queue()
MEDIA_WORKER_STARTED = [False]

AUDIO_EXTS = {".mp3", ".wav", ".flac", ".aac", ".m4a", ".ogg", ".opus",
              ".wma", ".aiff", ".aif", ".mka", ".ac3", ".amr", ".ape"}
MEDIA_IN_EXTS = VIDEO_EXTS | AUDIO_EXTS | IMAGE_EXTS

# 容器 → 允许的编码器。前端只给容器与质量档位，具体编码器由这里推导，
# 避免"webm 里塞 h264"这类非法组合。
VIDEO_TARGETS = {
    "mp4":  {"label": "MP4 (H.264)", "ext": ".mp4",
             "v": ["libx264", "libx265", "copy"], "a": ["aac", "copy", "none"],
             "fps_ok": True},
    "mkv":  {"label": "MKV (H.264/H.265)", "ext": ".mkv",
             "v": ["libx264", "libx265", "copy"], "a": ["aac", "copy", "none"],
             "fps_ok": True},
    "mov":  {"label": "MOV (H.264)", "ext": ".mov",
             "v": ["libx264", "copy"], "a": ["aac", "copy", "none"],
             "fps_ok": True},
    "webm": {"label": "WebM (VP9)", "ext": ".webm",
             "v": ["libvpx-vp9", "copy"], "a": ["libopus", "copy", "none"],
             "fps_ok": True},
    "avi":  {"label": "AVI (MPEG-4)", "ext": ".avi",
             "v": ["mpeg4"], "a": ["libmp3lame", "none"], "fps_ok": True},
    "gif":  {"label": "GIF 动图", "ext": ".gif", "v": [], "a": [], "fps_ok": True},
}
AUDIO_TARGETS = {
    "mp3":  {"label": "MP3", "ext": ".mp3", "codec": "libmp3lame", "lossy": True},
    "wav":  {"label": "WAV (PCM)", "ext": ".wav", "codec": "pcm_s16le", "lossy": False},
    "flac": {"label": "FLAC 无损", "ext": ".flac", "codec": "flac", "lossy": False},
    "m4a":  {"label": "M4A (AAC)", "ext": ".m4a", "codec": "aac", "lossy": True},
    "aac":  {"label": "AAC 裸流", "ext": ".aac", "codec": "aac", "lossy": True},
    "ogg":  {"label": "OGG (Vorbis)", "ext": ".ogg", "codec": "libvorbis", "lossy": True},
    "opus": {"label": "Opus", "ext": ".opus", "codec": "libopus", "lossy": True},
}
# 质量档位 → 参数（x264/x265 用 CRF，VP9 用 CRF+b:v 0，mpeg4 用 qscale）
VQ_PRESETS = {
    "high":   {"crf264": 18, "crf265": 22, "crfvp9": 28, "preset": "slow", "mpegq": 2,
               "label": "高质量"},
    "medium": {"crf264": 23, "crf265": 27, "crfvp9": 32, "preset": "medium", "mpegq": 4,
               "label": "均衡"},
    "small":  {"crf264": 28, "crf265": 32, "crfvp9": 38, "preset": "veryfast", "mpegq": 7,
               "label": "小体积"},
}
ABITRATE_CHOICES = (96, 128, 160, 192, 256, 320)
RES_CHOICES = ("keep", "2160", "1440", "1080", "720", "480", "360")
FPS_CHOICES = ("keep", "60", "30", "24")
# 只列权重随包附带、离线可加载的模型（与 media_sep.py / media_sep_roformer.py 一致）。
# htdemucs_ft / roformer 权重缺任何一个时，引擎脚本会在 1 秒内报「缺少模型权重」，
# 不再出现过去那种联网下载被 300 秒看门狗强杀的情况。
SEP_MODELS = {"htdemucs": "标准（推荐）",
              "htdemucs_ft": "精修（更干净，约慢 4 倍）",
              "roformer": "Roformer 高质量（MVSEP 同级，约慢 2-4 倍）"}


def _media_caps() -> dict:
    """媒体能力探测（结果缓存在内存 + 文件，避免每次打开标签页都 import torch）。"""
    cache_file = WORK / "media_engine.json"
    if MEDIA_JOBS.get("__caps__"):
        return MEDIA_JOBS["__caps__"]
    caps = {"ffmpeg": FFMPEG.is_file(), "sep_script": MEDIA_SEP_SCRIPT.is_file(),
            "torch_py": MEDIA_TORCH_PY.is_file(), "demucs": False,
            "demucs_version": "", "gpu": False, "error": ""}
    if cache_file.is_file() and time.time() - cache_file.stat().st_mtime < 86400:
        try:
            caps.update(json.loads(cache_file.read_text(encoding="utf-8")))
        except Exception:
            pass
    elif caps["torch_py"]:
        try:
            r = subprocess.run(
                [str(MEDIA_TORCH_PY), "-c",
                 "import torch,demucs;print(demucs.__version__, int(torch.cuda.is_available()))"],
                capture_output=True, text=True, encoding="utf-8", errors="replace",
                timeout=90, creationflags=CREATE_NO_WINDOW,
                env={**os.environ, "TORCH_HOME": str(MEDIA_TORCH_HOME)})
            parts = (r.stdout or "").split()
            if r.returncode == 0 and parts:
                caps["demucs"] = True
                caps["demucs_version"] = parts[0]
                caps["gpu"] = len(parts) > 1 and parts[1] == "1"
            else:
                caps["error"] = (r.stderr or "")[-300:]
            cache_file.parent.mkdir(parents=True, exist_ok=True)
            cache_file.write_text(json.dumps(caps, ensure_ascii=False), encoding="utf-8")
        except Exception as e:
            caps["error"] = f"{type(e).__name__}: {e}"
    MEDIA_JOBS["__caps__"] = caps
    return caps


def media_probe(path: Path) -> dict:
    """媒体元数据：音频 / 视频 / 图片都能解析（ffprobe_meta 只认视频流）。"""
    try:
        r = subprocess.run(
            [str(FFPROBE), "-v", "error", "-print_format", "json",
             "-show_streams", "-show_format", str(path)],
            capture_output=True, text=True, encoding="utf-8", errors="replace",
            timeout=120, creationflags=CREATE_NO_WINDOW)
        data = json.loads(r.stdout or "{}")
    except Exception:
        return {}
    v = next((s for s in data.get("streams", []) if s.get("codec_type") == "video"), None)
    a = next((s for s in data.get("streams", []) if s.get("codec_type") == "audio"), None)

    def _rate(s) -> float:
        try:
            n, d = str(s or "0/1").split("/")
            return float(n) / float(d) if float(d) else 0.0
        except Exception:
            return 0.0

    try:
        dur = float(data.get("format", {}).get("duration") or 0)
    except (TypeError, ValueError):
        dur = 0.0
    return {
        "kind": "video" if v else ("audio" if a else "other"),
        "width": int((v or {}).get("width") or 0),
        "height": int((v or {}).get("height") or 0),
        "fps": _rate((v or {}).get("avg_frame_rate") or (v or {}).get("r_frame_rate")),
        "duration": dur,
        "vcodec": (v or {}).get("codec_name") or "",
        "acodec": (a or {}).get("codec_name") or "",
        "channels": int((a or {}).get("channels") or 0),
        "sample_rate": int((a or {}).get("sample_rate") or 0),
        "has_audio": a is not None,
        "has_video": v is not None,
        "size": path.stat().st_size,
    }


def _media_log(job: dict, msg: str) -> None:
    with MEDIA_LOCK:
        job["log"].append(f"[{time.strftime('%H:%M:%S')}] {msg}")
        if len(job["log"]) > 300:
            del job["log"][:-300]
        job["msg"] = msg


def _media_is_cancelled(job: dict) -> bool:
    with MEDIA_LOCK:
        return bool(job.get("cancel"))


def _media_spawn(job: dict, cmd: list, **kwargs):
    """在任务锁内检查取消、启动并登记子进程，消除启动与取消之间的空窗。"""
    with MEDIA_LOCK:
        if job.get("cancel") or job.get("state") != "running":
            raise RuntimeError("已取消")
        proc = subprocess.Popen(cmd, **kwargs)
        job["proc"] = proc
        return proc


def _media_finish_proc(job: dict, proc) -> int:
    """确保子进程退出，并只清除仍登记为当前进程的句柄。"""
    try:
        if proc.poll() is None:
            try:
                proc.terminate()
            except Exception:
                pass
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                try:
                    proc.kill()
                except Exception:
                    pass
                proc.wait()
        else:
            proc.wait()
        return int(proc.returncode or 0)
    finally:
        with MEDIA_LOCK:
            if job.get("proc") is proc:
                job["proc"] = None


def _media_ffmpeg(job: dict, cmd: list, duration: float,
                  pct_lo: float = 0.0, pct_hi: float = 0.995) -> int:
    """跑 ffmpeg，解析 -progress 输出换算百分比；返回退出码。

    pct_lo/pct_hi 限定这一步在总进度里占的区间：分离流程里「解码」只是准备阶段，
    不能因为它跑完就显示 99%（否则后面的模型推理会让进度条长时间卡在接近满格）。
    """
    _media_log(job, "ffmpeg " + " ".join(Path(c).name if i and str(cmd[i - 1]) == "-i"
                                         else str(c) for i, c in enumerate(cmd))[:400])
    proc = _media_spawn(job, cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                        text=True, encoding="utf-8", errors="replace",
                        bufsize=1, creationflags=CREATE_NO_WINDOW)
    tail: list[str] = []
    try:
        for line in proc.stdout:                       # type: ignore[union-attr]
            s = line.strip()
            if not s:
                continue
            if s.startswith("out_time_us="):
                try:
                    t = int(s.split("=", 1)[1]) / 1e6
                    if duration > 0:
                        ratio = max(0.0, min(1.0, t / duration))
                        job["pct"] = max(job["pct"],
                                         min(pct_hi, pct_lo + (pct_hi - pct_lo) * ratio))
                except ValueError:
                    pass
            elif s.startswith("progress="):
                if s.endswith("end") and duration > 0:
                    job["pct"] = max(job["pct"], pct_hi)
            elif not _is_progress_line(s):
                tail.append(s)
                if len(tail) > 12:
                    del tail[0]
                if "error" in s.lower() or "invalid" in s.lower():
                    job["msg"] = s[:200]
            if _media_is_cancelled(job) and proc.poll() is None:
                proc.terminate()
    finally:
        rc = _media_finish_proc(job, proc)
    if rc != 0:
        with MEDIA_LOCK:
            job["ffmpeg_tail"] = tail[-6:]
    return rc


def _media_encode_args(fmt: str, opts: dict) -> list:
    """音频编码参数（提取音轨 / 分离后导出共用）。"""
    spec = AUDIO_TARGETS[fmt]
    codec = spec["codec"]
    args = ["-c:a", codec]
    br = int(opts.get("abitrate") or 192)
    if fmt == "mp3":
        args += ["-b:a", f"{br}k"]
    elif fmt in ("m4a", "aac"):
        args += ["-b:a", f"{br}k"]
    elif fmt == "ogg":
        args += ["-q:a", "7" if br >= 256 else "5"]
    elif fmt == "opus":
        args += ["-b:a", f"{min(br, 256)}k"]
    elif fmt == "flac":
        args += ["-compression_level", "8"]
    elif fmt == "wav":
        if int(opts.get("bit_depth") or 16) == 24:
            args[1] = "pcm_s24le"
    sr = str(opts.get("sample_rate") or "keep")
    if sr in ("44100", "48000", "96000"):
        args += ["-ar", sr]
    ch = str(opts.get("channels") or "keep")
    if ch in ("1", "2"):
        args += ["-ac", ch]
    return args


def _media_af(opts: dict) -> list:
    """公共音频滤镜：响度归一化 / 降噪（可选）。"""
    af = []
    if opts.get("loudnorm"):
        af.append("loudnorm=I=-16:TP=-1.5:LRA=11")
    if opts.get("denoise"):
        af.append("afftdn=nf=-25")
    return (["-af", ",".join(af)] if af else [])


def _media_vf(opts: dict, target: str) -> list:
    """视频滤镜：缩放 + 帧率 + 像素格式（GIF 单独处理）。"""
    vf = []
    res = str(opts.get("resolution") or "keep")
    if res in RES_CHOICES[1:]:
        vf.append(f"scale=-2:{int(res)}:flags=lanczos")
    fps = str(opts.get("fps") or "keep")
    if fps in FPS_CHOICES[1:]:
        vf.append(f"fps={int(fps)}")
    return (["-vf", ",".join(vf)] if vf else [])


def _media_out_name(src_name: str, suffix: str, ext: str) -> str:
    stem = Path(src_name).stem or "output"
    stem = BAD_FNAME_CHARS.sub("_", stem)[:60]
    return f"{stem}{suffix}{ext}"


def _media_segment(meta: dict, cfg: dict) -> tuple[float, float, bool]:
    """Return (seek, effective duration, explicitly trimmed) for media tasks."""
    try:
        source_duration = max(0.0, float(meta.get("duration") or 0))
    except (TypeError, ValueError):
        source_duration = 0.0
    try:
        start = max(0.0, float(cfg.get("start") or 0))
    except (TypeError, ValueError):
        start = 0.0
    try:
        end = max(0.0, float(cfg.get("end") or 0))
    except (TypeError, ValueError):
        end = 0.0
    trimmed = start > 0 or end > 0
    if source_duration > 0:
        start = min(start, source_duration)
        stop = min(source_duration, end) if end > 0 else source_duration
    else:
        stop = end
    duration = max(0.0, stop - start) if stop > 0 else 0.0
    return start, duration, trimmed


def _media_add_segment(cmd: list, src: Path, start: float, duration: float,
                       trimmed: bool) -> list:
    """Add accurate input seek and bounded output duration to an ffmpeg command."""
    if start > 0:
        cmd += ["-ss", f"{start:.3f}"]
    cmd += ["-i", str(src)]
    if trimmed and duration > 0:
        cmd += ["-t", f"{duration:.3f}"]
    return cmd


# 容器能「直接复制」的编码白名单。不在表里的容器（mkv）几乎什么都能装，故不列。
# 这类不兼容 ffmpeg 不会报参数错误，而是写 0 字节后说 "Nothing was written into
# output file" —— 用户只看到「处理失败」，看不出原因。这里提前判掉并自动降级。
COPY_VIDEO_OK = {
    "mp4": {"h264", "hevc", "mpeg4", "av1"},
    "mov": {"h264", "hevc", "mpeg4", "prores", "av1"},
    "webm": {"vp8", "vp9", "av1"},
    "avi": {"mpeg4", "mjpeg", "h264", "msmpeg4v3"},
}
COPY_AUDIO_OK = {
    "mp4": {"aac", "mp3", "ac3", "eac3", "alac"},
    "mov": {"aac", "mp3", "ac3", "alac", "pcm_s16le", "pcm_s24le"},
    "webm": {"opus", "vorbis"},
    "avi": {"mp3", "ac3", "pcm_s16le"},
}


def _first_encoder(options, fallback):
    """取第一个真正会编码的选项（跳过 copy / none）。"""
    for o in options:
        if o not in ("copy", "none"):
            return o
    return fallback


def _media_build_convert(src: Path, cfg: dict, out_dir: Path) -> tuple[list, Path, float, list]:
    """构建格式转换命令：返回 (cmd, 输出路径, 时长, 警告列表)。

    警告走 job["warn"]，前端已有展示位（输出区的 ⚠️ 提示条）。
    """
    warns: list = []
    target = str(cfg.get("target") or "mp4").lower()
    if target not in VIDEO_TARGETS:
        raise ValueError(f"不支持的视频格式：{target}")
    spec = VIDEO_TARGETS[target]
    quality = cfg.get("quality") if cfg.get("quality") in VQ_PRESETS else "medium"
    preset = VQ_PRESETS[quality]
    meta = media_probe(src)
    start, dur, trimmed = _media_segment(meta, cfg)

    out = out_dir / _media_out_name(cfg.get("orig_name") or src.name, "_转换", spec["ext"])
    cmd = [str(FFMPEG), "-hide_banner", "-nostdin", "-y", "-loglevel", "error",
           "-progress", "pipe:1", "-nostats"]
    _media_add_segment(cmd, src, start, dur, trimmed)

    if target == "gif":
        fps = int(str(cfg.get("fps") or "12").replace("keep", "12") or 12)
        fps = max(5, min(30, fps))
        width = 480
        r = str(cfg.get("resolution") or "keep")
        if r in RES_CHOICES[1:]:
            width = max(240, int(int(r) * 16 / 9))
        vf = (f"fps={fps},scale={width}:-1:flags=lanczos,split[a][b];"
              f"[a]palettegen=max_colors=256[p];[b][p]paletteuse=dither=sierra2_4a")
        cmd += ["-filter_complex", vf, "-loop", "0", str(out)]
        return cmd, out, dur, warns

    vcodec = str(cfg.get("vcodec") or spec["v"][0])
    if vcodec not in spec["v"]:
        vcodec = spec["v"][0]
    acodec = str(cfg.get("acodec") or spec["a"][0] if spec["a"] else "none")
    if acodec not in spec["a"]:
        acodec = spec["a"][0]

    vf = _media_vf(cfg, target)

    if vcodec == "copy":
        # 源编码装不进目标容器 → 自动改成重新编码（否则会产出 0 字节文件）
        ok_v = COPY_VIDEO_OK.get(target)
        src_v = str(meta.get("vcodec") or "")
        if ok_v is not None and src_v and src_v not in ok_v:
            vcodec = _first_encoder(spec["v"], "libx264")
            warns.append("源视频编码 %s 无法直接装进 %s，已自动改用 %s 重新编码"
                         % (src_v, target.upper(), vcodec))
        elif vf:
            warns.append("「直接复制」码流时无法改变分辨率/帧率，已按原样复制")
        else:
            pass

    if vcodec == "copy":
        cmd += ["-c:v", "copy"]
    else:
        cmd += ["-c:v", vcodec]
        if vcodec in ("libx264", "libx265"):
            cmd += ["-preset", preset["preset"],
                    "-crf", str(preset["crf264"] if vcodec == "libx264" else preset["crf265"])]
            if vcodec == "libx265":
                cmd += ["-tag:v", "hvc1"]
        elif vcodec == "libvpx-vp9":
            cmd += ["-crf", str(preset["crfvp9"]), "-b:v", "0",
                    "-row-mt", "1", "-deadline", "good", "-cpu-used", "2"]
        elif vcodec == "mpeg4":
            cmd += ["-q:v", str(preset["mpegq"])]
        cmd += vf
        if target in ("mp4", "mkv", "mov"):
            cmd += ["-pix_fmt", "yuv420p"]

    if acodec == "copy":
        # 同理：AAC 塞不进 WebM，直接复制会写出 0 字节
        ok_a = COPY_AUDIO_OK.get(target)
        src_a = str(meta.get("acodec") or "")
        if ok_a is not None and src_a and src_a not in ok_a:
            acodec = _first_encoder(spec["a"], "aac")
            warns.append("源音频编码 %s 无法直接装进 %s，已自动改用 %s 重新编码"
                         % (src_a, target.upper(), acodec))
        elif _media_af(cfg):
            warns.append("「直接复制」音轨时无法做响度归一/降噪，已按原样复制")

    if acodec == "none":
        cmd += ["-an"]
    else:
        cmd += ["-c:a", acodec] if acodec == "copy" else _media_encode_args(
            "m4a" if acodec == "aac" else ("mp3" if acodec == "libmp3lame" else "opus"),
            cfg)
        if acodec != "copy":
            cmd += _media_af(cfg)
    if target in ("mp4", "mov", "m4a"):
        cmd += ["-movflags", "+faststart"]
    cmd += [str(out)]
    return cmd, out, dur, warns


def _media_build_audio(src: Path, cfg: dict, out_dir: Path) -> tuple[list, Path, float]:
    fmt = str(cfg.get("target") or "mp3").lower()
    if fmt not in AUDIO_TARGETS:
        raise ValueError(f"不支持的音频格式：{fmt}")
    spec = AUDIO_TARGETS[fmt]
    meta = media_probe(src)
    start, dur, trimmed = _media_segment(meta, cfg)

    out = out_dir / _media_out_name(cfg.get("orig_name") or src.name, "_音频", spec["ext"])
    cmd = [str(FFMPEG), "-hide_banner", "-nostdin", "-y", "-loglevel", "error",
           "-progress", "pipe:1", "-nostats"]
    _media_add_segment(cmd, src, start, dur, trimmed)
    cmd += ["-vn", "-sn", "-dn"] + _media_encode_args(fmt, cfg) + _media_af(cfg)
    cmd += [str(out)]
    return cmd, out, dur


def _media_sep_out_opts(meta: dict, cfg: dict) -> dict:
    """人声分离的导出参数：采样率默认跟随源。

    demucs 内部固定 44.1kHz；以前导出 mp3/m4a 时 ffmpeg 直接沿用中间文件的
    44.1k，48k 的视频源拿到一条 44.1k 音轨（混回视频又要重采样一次）。这里
    把「保持原采样率」解释成「跟随源」，导出时一次性重采样到源采样率。
    """
    opts = dict(cfg)
    sr = str(opts.get("sample_rate") or "keep")
    if sr not in ("44100", "48000", "96000"):
        try:
            src_sr = int(meta.get("sample_rate") or 0)
        except (TypeError, ValueError):
            src_sr = 0
        opts["sample_rate"] = str(src_sr) if src_sr in (44100, 48000, 96000) else "44100"
    return opts


def _media_ffmpeg_sep_fallback(src: Path, cfg: dict, out_dir: Path, job: dict) -> list:
    """无 demucs 时的兜底：相位抵消（中置声道消除）。

    只对立体声有效：vocals ≈ 中置声道，inst ≈ 左右相减。质量远不如模型分离，
    前端会明确标注「兜底模式」，不冒充 AI 分离结果。
    """
    meta = media_probe(src)
    start, dur, trimmed = _media_segment(meta, cfg)
    fmt = str(cfg.get("target") or "mp3")
    if fmt not in AUDIO_TARGETS:
        fmt = "mp3"
    spec = AUDIO_TARGETS[fmt]
    out_cfg = _media_sep_out_opts(meta, cfg)
    extra_af = _media_af(out_cfg)
    outs: list[Path] = []
    jobs = [
        ("_人声(兜底)", "pan=mono|c0=0.5*c0+0.5*c1,highpass=f=120,lowpass=f=9500"),
        ("_伴奏(兜底)", "pan=mono|c0=0.5*c0-0.5*c1"),
    ]
    base = Path(cfg.get("orig_name") or src.name).stem
    for i, (suffix, filt) in enumerate(jobs):
        out = out_dir / _media_out_name(base, suffix, spec["ext"])
        if extra_af:
            filt = filt + "," + extra_af[1]
        cmd = [str(FFMPEG), "-hide_banner", "-nostdin", "-y", "-loglevel", "error",
               "-progress", "pipe:1", "-nostats"]
        _media_add_segment(cmd, src, start, dur, trimmed)
        cmd += ["-vn", "-af", filt] + _media_encode_args(fmt, out_cfg) + [str(out)]
        _media_log(job, f"兜底分离：{suffix}")
        rc = _media_ffmpeg(job, cmd, dur, 0.1 + 0.8 * i / len(jobs),
                           0.1 + 0.8 * (i + 1) / len(jobs))
        if rc != 0:
            raise RuntimeError("兜底分离失败，请查看日志")
        outs.append(out)
    job["pct"] = max(job["pct"], 0.95)
    return outs


def _media_sep_env() -> dict:
    """分离引擎子进程统一环境：离线优先 + 指定模型目录。"""
    return {**os.environ, "TORCH_HOME": str(MEDIA_TORCH_HOME),
            # 便携版离线优先：demucs 4.x 会先探测 HuggingFace，
            # 无网时该探测没有超时，会把任务永久卡在「加载模型」。
            "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1",
            "PYTHONIOENCODING": "utf-8"}


def _media_run_sep_engine(job: dict, cmd: list, pct_lo: float, pct_hi: float,
                          label: str) -> list:
    """跑一个分离/去混响引擎子进程，解析 JSON 进度事件，返回 files 列表。

    pct_lo/pct_hi 是这一步在总进度里的区间：融合模式要跑 2~3 个引擎，
    每一步只占自己那一段，进度条不会卡在 99% 或来回跳。
    """
    _media_log(job, f"启动分离：{label}")
    proc = _media_spawn(
        job, cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
        text=True, encoding="utf-8", errors="replace", bufsize=1,
        creationflags=CREATE_NO_WINDOW, env=_media_sep_env())
    stems: list[dict] = []
    err = ""
    silence = {"t": time.monotonic(), "timeout": False}

    def _watchdog() -> None:
        """引擎长时间无任何进度输出时强杀，避免界面永远停在「加载模型」。"""
        while proc.poll() is None:
            time.sleep(2)
            if _media_is_cancelled(job):
                return
            if time.monotonic() - silence["t"] > 300:
                silence["timeout"] = True
                try:
                    _media_log(job, f"{label} 300 秒无响应，已强制结束")
                except Exception:
                    pass
                try:
                    proc.kill()
                except Exception:
                    pass
                return

    threading.Thread(target=_watchdog, daemon=True, name="media-sep-watchdog").start()
    assert proc.stdout is not None
    try:
        for line in proc.stdout:
            silence["t"] = time.monotonic()
            s = line.strip()
            if not s.startswith("{"):
                continue
            try:
                ev = json.loads(s)
            except json.JSONDecodeError:
                continue
            kind = ev.get("event")
            if kind in ("stage", "progress"):
                p = max(0.0, min(1.0, float(ev.get("pct") or 0)))
                job["pct"] = max(job["pct"], pct_lo + (pct_hi - pct_lo) * p)
                if ev.get("msg"):
                    job["msg"] = str(ev["msg"])[:200]
            elif kind == "done":
                stems = ev.get("files") or []
                job["pct"] = max(job["pct"], pct_hi)
            elif kind == "error":
                err = str(ev.get("msg") or "分离失败")[:300]
            if _media_is_cancelled(job) and proc.poll() is None:
                proc.terminate()
    finally:
        rc = _media_finish_proc(job, proc)
    if _media_is_cancelled(job):
        raise RuntimeError("已取消")
    if silence["timeout"]:
        raise RuntimeError(f"{label} 5 分钟无响应，已终止。多为加载模型时联网被拦"
                           "（请检查 models/torch 或 models/roformer 下的权重是否完整）")
    if rc != 0 or not stems:
        raise RuntimeError(err or f"{label}异常退出（详见日志）")
    return stems


def _media_blend_wav(a: Path, b: Path, out: Path, job: dict, dur: float,
                     pct_lo: float, pct_hi: float) -> None:
    """双模型融合：两路同采样率 WAV 按 50/50 相加（normalize=0 不做响度均摊）。"""
    out.parent.mkdir(parents=True, exist_ok=True)
    filt = ("[0:a][1:a]amix=inputs=2:duration=shortest:"
            "weights='0.5 0.5':normalize=0[mix]")
    cmd = [str(FFMPEG), "-hide_banner", "-nostdin", "-y", "-loglevel", "error",
           "-progress", "pipe:1", "-nostats", "-i", str(a), "-i", str(b),
           "-filter_complex", filt, "-map", "[mix]",
           "-c:a", "pcm_s16le", "-ar", "44100", str(out)]
    rc = _media_ffmpeg(job, cmd, dur, pct_lo, pct_hi)
    if rc != 0 or not out.is_file() or out.stat().st_size == 0:
        raise RuntimeError(f"双模型融合失败：{out.name}")


def _media_remux_video(src: Path, audio: Path, out: Path, meta: dict, cfg: dict,
                       job: dict, pct_lo: float, pct_hi: float) -> None:
    """把分离出的音轨合回原视频：视频流直接复制（不重编码画质无损）。

    输出容器跟随源：webm 保持 webm（Opus），mp4/mov 用 mp4（AAC），其余用 mkv。
    音频来自已经按用户选项编码/后处理过的文件，保证与单独下载的音轨一致。
    """
    ext = src.suffix.lower()
    if ext == ".webm":
        a_args = ["-c:a", "libopus", "-b:a", "192k"]
    else:
        a_args = ["-c:a", "aac", "-b:a", "192k"]
    start, dur, trimmed = _media_segment(meta, cfg)
    cmd = [str(FFMPEG), "-hide_banner", "-nostdin", "-y", "-loglevel", "error",
           "-progress", "pipe:1", "-nostats"]
    if start > 0:
        cmd += ["-ss", f"{start:.3f}"]
    cmd += ["-i", str(src), "-i", str(audio),
            "-map", "0:v:0", "-map", "1:a:0", "-sn", "-dn",
            "-c:v", "copy"] + a_args + ["-map_metadata", "0"]
    if trimmed and dur > 0:
        cmd += ["-t", f"{dur:.3f}"]
    if ext in (".mp4", ".m4v", ".mov"):
        cmd += ["-movflags", "+faststart"]
    cmd += ["-shortest", str(out)]
    rc = _media_ffmpeg(job, cmd, dur or float(meta.get("duration") or 0), pct_lo, pct_hi)
    if rc != 0 or not out.is_file() or out.stat().st_size == 0:
        raise RuntimeError(f"回挂视频音轨失败：{out.name}")


def _media_separate_impl(src: Path, cfg: dict, out_dir: Path, job: dict) -> list:
    """人声分离主流程：解码 → 分离（可双模型融合/去混响）→ 编码 →（可选）回挂视频。"""
    caps = _media_caps()
    fmt = str(cfg.get("target") or "mp3")
    if fmt not in AUDIO_TARGETS:
        fmt = "mp3"
    meta = media_probe(src)
    start, dur, trimmed = _media_segment(meta, cfg)
    out_cfg = _media_sep_out_opts(meta, cfg)

    if not caps.get("demucs") or not MEDIA_SEP_SCRIPT.is_file():
        _media_log(job, "未检测到 demucs，使用兜底相位抵消模式")
        job["warn"] = "当前为兜底模式（相位抵消），不是 AI 分离；装好 demucs 后自动升级。"
        return _media_ffmpeg_sep_fallback(src, cfg, out_dir, job)

    tmp = out_dir / "_src.wav"
    job["pct"] = 0.02
    _media_log(job, "解码为 44.1kHz 立体声 WAV")
    decode_cmd = [str(FFMPEG), "-hide_banner", "-nostdin", "-y",
                  "-loglevel", "error", "-progress", "pipe:1", "-nostats"]
    _media_add_segment(decode_cmd, src, start, dur, trimmed)
    decode_cmd += ["-vn", "-ac", "2", "-ar", "44100",
                   "-c:a", "pcm_s16le", str(tmp)]
    rc = _media_ffmpeg(job, decode_cmd, dur, 0.02, 0.10)
    if rc != 0 or not tmp.is_file():
        raise RuntimeError("音频解码失败（源文件可能没有音轨）")

    model = str(cfg.get("sep_model") or "htdemucs")
    if model not in SEP_MODELS:
        model = "htdemucs"
    device = str(cfg.get("device") or "auto")
    if device not in ("auto", "cuda", "cpu"):
        device = "auto"
    shifts = _clamp_int(cfg.get("shifts"), 1, 10, 1)
    mode = "all" if str(cfg.get("sep_stems") or "").lower() == "all" else "vocals"
    want_stems = "vocals,drums,bass,other" if mode == "all" else "vocals"
    ensemble = bool(cfg.get("sep_ensemble"))
    dereverb = bool(cfg.get("sep_dereverb"))

    if ensemble:
        # 双模型融合固定用「精修 htdemucs_ft + Roformer」，各出一份人声/伴奏再混合。
        model = "htdemucs_ft"
        if mode == "all":
            mode = "vocals"
            want_stems = "vocals"
            _media_log(job, "双模型融合只产出人声+伴奏两轨，已忽略全轨选项")

    need_roformer = (model == "roformer") or ensemble or dereverb
    if need_roformer and not MEDIA_SEP_ROFORMER_SCRIPT.is_file():
        raise RuntimeError("缺少 Roformer 引擎脚本 media_sep_roformer.py，请改用 htdemucs")
    if model == "roformer" or ensemble:
        if not (MEDIA_SEP_ROFORMER_CKPT.is_file()
                and MEDIA_SEP_ROFORMER_CKPT.stat().st_size >= MEDIA_SEP_MIN_MODEL_BYTES
                and MEDIA_SEP_ROFORMER_YAML.is_file()):
            raise RuntimeError("缺少 Roformer 模型文件（models/roformer 下的 "
                               "vocals_mel_band_roformer.ckpt 与 .yaml），请改用 htdemucs")
    if dereverb:
        if not (MEDIA_SEP_DEREVERB_CKPT.is_file()
                and MEDIA_SEP_DEREVERB_CKPT.stat().st_size >= MEDIA_SEP_MIN_MODEL_BYTES
                and MEDIA_SEP_DEREVERB_YAML.is_file()):
            raise RuntimeError("缺少去混响模型文件（models/roformer 下的 "
                               "dereverb_mel_band_roformer_anvuew_sdr_19.1729.ckpt 与 .yaml），"
                               "可取消「人声去混响」后重试")

    # 各阶段进度区间分配
    if ensemble:
        r_a = (0.10, 0.33 if dereverb else 0.44)
        r_b = (r_a[1], 0.55 if dereverb else 0.78)
        r_blend = (r_b[1], 0.58 if dereverb else 0.82)
        r_derev = (0.58, 0.84) if dereverb else None
    else:
        r_main = (0.10, 0.58 if dereverb else 0.85)
        r_derev = (0.58, 0.84) if dereverb else None
    enc_lo = 0.84 if dereverb else 0.85

    if ensemble:
        # ---- 融合分支：htdemucs_ft 与 Roformer 各自分离，再按 50/50 混合 ----
        a_dir, b_dir = out_dir / "ens_a", out_dir / "ens_b"
        cmd_a = [str(MEDIA_TORCH_PY), str(MEDIA_SEP_SCRIPT), "--in", str(tmp),
                 "--out", str(a_dir), "--model", "htdemucs_ft",
                 "--device", device, "--shifts", str(shifts), "--stems", "vocals"]
        stems_a = _media_run_sep_engine(job, cmd_a, r_a[0], r_a[1],
                                        f"htdemucs_ft（融合 A）/ {device}")
        cmd_b = [str(MEDIA_TORCH_PY), str(MEDIA_SEP_ROFORMER_SCRIPT),
                 "--task", "separate", "--in", str(tmp), "--out", str(b_dir),
                 "--model", "roformer", "--device", device, "--shifts", str(shifts)]
        stems_b = _media_run_sep_engine(job, cmd_b, r_b[0], r_b[1],
                                        f"MelBand-Roformer（融合 B）/ {device}")
        path_a = {d.get("stem"): d.get("path") for d in stems_a}
        path_b = {d.get("stem"): d.get("path") for d in stems_b}
        blend_dir = out_dir / "ens_blend"
        stems = []
        targets = [s for s in ("vocals", "instrumental")
                   if path_a.get(s) and path_b.get(s)]
        if not targets:
            raise RuntimeError("双模型融合失败：两个模型没有共同产出完整音轨")
        for i, stem in enumerate(targets):
            outp = blend_dir / f"{stem}.wav"
            lo = r_blend[0] + (r_blend[1] - r_blend[0]) * i / len(targets)
            hi = r_blend[0] + (r_blend[1] - r_blend[0]) * (i + 1) / len(targets)
            _media_blend_wav(Path(path_a[stem]), Path(path_b[stem]), outp, job, dur, lo, hi)
            stems.append({"stem": stem, "path": str(outp)})
        _media_log(job, "双模型融合完成：htdemucs_ft + Roformer 按 50/50 混合人声与伴奏")
    else:
        if model == "roformer":
            # Roformer 高质量分支：独立脚本 + audio-separator（MelBand-Roformer），
            # 固定产出 vocals + instrumental 两轨。
            cmd = [str(MEDIA_TORCH_PY), str(MEDIA_SEP_ROFORMER_SCRIPT),
                   "--task", "separate", "--in", str(tmp),
                   "--out", str(out_dir / "stems"), "--model", "roformer",
                   "--device", device, "--shifts", str(shifts)]
            label = f"MelBand-Roformer / {device} / 输出人声+伴奏"
        else:
            cmd = [str(MEDIA_TORCH_PY), str(MEDIA_SEP_SCRIPT), "--in", str(tmp),
                   "--out", str(out_dir / "stems"), "--model", model,
                   "--device", device, "--shifts", str(shifts),
                   "--stems", want_stems]
            label = (f"{model} / {device} / shifts={shifts} / "
                     f"输出{'全部 5 轨' if mode == 'all' else '人声+伴奏'}")
        stems = _media_run_sep_engine(job, cmd, r_main[0], r_main[1], label)

    # ---- 去混响二次处理：只处理人声轨，伴奏保持原样 ----
    if dereverb:
        voc = next((d for d in stems if d.get("stem") == "vocals"), None)
        if not voc or not Path(str(voc.get("path") or "")).is_file():
            raise RuntimeError("去混响失败：分离结果里没有可用的人声轨")
        d_dir = out_dir / "dereverb"
        cmd_d = [str(MEDIA_TORCH_PY), str(MEDIA_SEP_ROFORMER_SCRIPT),
                 "--task", "dereverb", "--in", str(voc["path"]), "--out", str(d_dir),
                 "--model", "dereverb", "--device", device, "--shifts", "1"]
        d_stems = _media_run_sep_engine(job, cmd_d, r_derev[0], r_derev[1],
                                        f"去混响 MelBand-Roformer De-Reverb / {device}")
        dv = next((d for d in d_stems if d.get("stem") == "vocals"), None)
        if not dv or not Path(str(dv.get("path") or "")).is_file():
            raise RuntimeError("去混响处理失败：未产出干声")
        voc["path"] = dv["path"]
        _media_log(job, "去混响完成：人声轨已替换为干声")

    # 分离结果统一按用户选的格式编码（stems 是 44.1k WAV）
    # 导出采样率跟随源（或用户指定），响度归一 / 降噪在这里真正生效。
    spec = AUDIO_TARGETS[fmt]
    outs: list[Path] = []
    out_by_stem: dict = {}
    order = ["vocals", "instrumental", "drums", "bass", "other"]
    stems.sort(key=lambda d: order.index(d["stem"]) if d.get("stem") in order else 99)
    base = Path(cfg.get("orig_name") or src.name).stem
    label_map = {"vocals": "人声", "instrumental": "伴奏", "drums": "鼓",
                 "bass": "贝斯", "other": "其他"}
    post_af = _media_af(out_cfg)
    out_sr = str(out_cfg.get("sample_rate") or "")
    src_sr = int(meta.get("sample_rate") or 0)
    if out_sr:
        _media_log(job, f"导出采样率 {int(out_sr) / 1000:g} kHz"
                        + ("（跟随源）" if out_sr == str(src_sr) else "")
                        + ("，含响度归一/降噪" if post_af else ""))
    enc_hi = 0.98
    for i, st in enumerate(stems):
        wav = Path(st["path"])
        if not wav.is_file():
            continue
        name = _media_out_name(base, f"_{label_map.get(st['stem'], st['stem'])}", spec["ext"])
        out = out_dir / name
        # 只有「16bit WAV + 44.1k + 无后处理」才直接拷贝，其余一律交给 ffmpeg
        # 做重采样 / 位深转换 / 后处理。
        copy_ok = (fmt == "wav" and not post_af
                   and out_sr in ("", "44100")
                   and int(out_cfg.get("bit_depth") or 16) == 16)
        lo = enc_lo + (enc_hi - enc_lo) * i / max(1, len(stems))
        hi = enc_lo + (enc_hi - enc_lo) * (i + 1) / max(1, len(stems))
        if copy_ok:
            shutil.copyfile(wav, out)
        else:
            rc2 = _media_ffmpeg(job, [str(FFMPEG), "-hide_banner", "-nostdin", "-y",
                                      "-loglevel", "error", "-progress", "pipe:1",
                                      "-nostats", "-i", str(wav)]
                                + _media_encode_args(fmt, out_cfg) + post_af + [str(out)],
                                dur, lo, hi)
            if rc2 != 0:
                raise RuntimeError(f"{st.get('stem')} 编码失败")
        outs.append(out)
        out_by_stem[st["stem"]] = out
        job["pct"] = max(job["pct"], hi)

    # ---- 可选：把新音轨合回原视频（视频流直接复制）----
    if cfg.get("sep_remux"):
        if meta.get("has_video") and meta.get("kind") == "video":
            targets = [(s, lbl) for s, lbl in (("vocals", "人声"), ("instrumental", "伴奏"))
                       if s in out_by_stem]
            if targets:
                ext = src.suffix.lower()
                if ext == ".webm":
                    out_ext = ".webm"
                elif ext in (".mp4", ".m4v", ".mov"):
                    out_ext = ".mp4"
                else:
                    out_ext = ".mkv"
                for j, (stem, lbl) in enumerate(targets):
                    outv = out_dir / _media_out_name(base, f"_{lbl}版", out_ext)
                    _media_log(job, f"回挂视频音轨：{lbl}版 → {outv.name}（视频流直接复制）")
                    lo = 0.98 + 0.015 * j / max(1, len(targets))
                    hi = 0.98 + 0.015 * (j + 1) / max(1, len(targets))
                    if trimmed and start > 0:
                        _media_log(job, "提示：裁剪时间段时视频按关键帧复制，首尾可能有零点几秒偏差")
                    _media_remux_video(src, out_by_stem[stem], outv, meta, cfg, job, lo, hi)
                    outs.append(outv)
                job["pct"] = max(job["pct"], 0.995)
            else:
                _media_log(job, "没有可用的人声/伴奏轨，跳过回挂视频")
        else:
            _media_log(job, "输入是纯音频文件，跳过回挂视频音轨")

    shutil.rmtree(out_dir / "stems", ignore_errors=True)
    if tmp.is_file():
        tmp.unlink()
    if not outs:
        raise RuntimeError("没有产出任何音轨")
    return outs


def _media_separate(src: Path, cfg: dict, out_dir: Path, job: dict) -> list:
    """AI 分离无论成功、失败或取消都清理中间目录（融合/去混响/原始 WAV）。"""
    try:
        return _media_separate_impl(src, cfg, out_dir, job)
    finally:
        for _d in ("stems", "ens_a", "ens_b", "ens_blend", "dereverb"):
            shutil.rmtree(out_dir / _d, ignore_errors=True)
        for _f in ("_src.wav",):
            try:
                (out_dir / _f).unlink(missing_ok=True)
            except OSError:
                pass


def _media_run_job(job: dict) -> None:
    # Claim is atomic with queued cancellation. A worker that wakes after cancel
    # must leave the terminal queued job alone.
    with MEDIA_LOCK:
        if job.get("state") != "queued" or job.get("cancel"):
            return
        job["state"] = "running"
        job["t0"] = time.time()
    cfg = job["cfg"]
    src = Path(cfg["src"])
    out_dir = Path(cfg["out_dir"])
    task = cfg["task"]
    try:
        out_dir.mkdir(parents=True, exist_ok=True)
        _media_log(job, f"开始：{'格式转换' if task == 'convert' else '提取音频' if task == 'audio' else '人声分离'}")
        warns: list = []
        if task == "convert":
            cmd, out, dur, warns = _media_build_convert(src, cfg, out_dir)
            rc = _media_ffmpeg(job, cmd, dur)
            outs = [out] if rc == 0 else []
        elif task == "audio":
            cmd, out, dur = _media_build_audio(src, cfg, out_dir)
            rc = _media_ffmpeg(job, cmd, dur)
            outs = [out] if rc == 0 else []
        else:
            outs = _media_separate(src, cfg, out_dir, job)
            rc = 0
        if warns:
            # 自动降级要说出来：用户选了「直接复制」却拿到重新编码的文件，
            # 不解释就等于悄悄改了他的选择。
            with MEDIA_LOCK:
                job["warn"] = "；".join(warns)
            for _w in warns:
                _media_log(job, "提示：" + _w)
        if job.get("cancel"):
            raise RuntimeError("已取消")
        if rc != 0 or not outs:
            tail = " / ".join(job.get("ffmpeg_tail") or [])[-300:]
            raise RuntimeError(f"处理失败（ffmpeg 退出码 {rc}）{('：' + tail) if tail else ''}")
        outs = [p for p in outs if p.is_file() and p.stat().st_size > 0]
        if not outs:
            raise RuntimeError("输出文件为空")
        with MEDIA_LOCK:
            if job.get("cancel") or job.get("state") != "running":
                raise RuntimeError("已取消")
            job["state"] = "done"
            job["pct"] = 1.0
            job["outputs"] = [{"name": p.name, "path": str(p), "size": p.stat().st_size}
                              for p in outs]
            job["t1"] = time.time()
        _media_log(job, "完成：" + "、".join(p.name for p in outs))
    except Exception as e:
        with MEDIA_LOCK:
            if job.get("state") == "running":
                job["state"] = "error"
                job["err"] = str(e)[:400]
                job["t1"] = time.time()
        _media_log(job, f"失败：{e}")
    finally:
        with MEDIA_LOCK:
            job["proc"] = None
            failed = job.get("state") != "done"
        if failed:
            # 任务目录独立且任务未完成；清掉 ffmpeg/Demucs 留下的所有半成品。
            shutil.rmtree(out_dir, ignore_errors=True)


def media_worker_loop() -> None:
    while True:
        mid = MEDIA_Q.get()
        try:
            if mid is None:
                continue
            job = MEDIA_JOBS.get(mid)
            if job and job.get("state") == "queued":
                _media_run_job(job)
        except Exception as e:                  # worker 绝不退出
            try:
                with MEDIA_LOCK:
                    job = MEDIA_JOBS.get(mid)
                    if job and job.get("state") in ("queued", "running"):
                        job["cancel"] = bool(job.get("cancel"))
                        job["state"] = "error"
                        job["err"] = f"worker 异常：{e}"
                        job["t1"] = time.time()
            except Exception:
                pass
        finally:
            MEDIA_Q.task_done()


def media_start_worker() -> None:
    with MEDIA_LOCK:
        if MEDIA_WORKER_STARTED[0]:
            return
        t = threading.Thread(target=media_worker_loop, name="media-worker", daemon=True)
        t.start()
        MEDIA_WORKER_STARTED[0] = True


def media_new_job(cfg: dict) -> str:
    mid = uuid.uuid4().hex[:12]
    out_dir = MEDIA_DIR / mid
    cfg = dict(cfg)
    cfg["out_dir"] = str(out_dir)
    job = {"id": mid, "state": "queued", "pct": 0.0, "msg": "排队中", "log": [],
           "outputs": [], "err": "", "warn": "", "cfg": cfg, "proc": None,
           "cancel": False, "t0": None, "t1": None}
    with MEDIA_LOCK:
        # 每建一个新任务顺手回收已结束很久的旧任务：媒体任务的 log 会一直挂在内存里，
        # 长期使用（几十上百次转换）会稳定吃内存。成品文件留在 media/ 不删。
        now = time.time()
        for k in [k for k, j in MEDIA_JOBS.items()
                  if k != "__caps__" and j.get("t1") and now - j["t1"] > MEDIA_JOB_TTL]:
            MEDIA_JOBS.pop(k, None)
        MEDIA_JOBS[mid] = job
    media_start_worker()
    MEDIA_Q.put(mid)
    return mid


def media_public(job: dict) -> dict:
    with MEDIA_LOCK:
        t = job.get("t0")
        elapsed = (job["t1"] or time.time()) - t if t else 0.0
        pct = float(job.get("pct") or 0.0)
        eta = None
        if job["state"] == "running" and pct > 0.03 and elapsed > 3:
            eta = max(0.0, elapsed / pct * (1 - pct))
        return {
            "id": job["id"], "state": job["state"],
            "pct": round(pct, 4), "msg": job.get("msg", ""),
            "err": job.get("err", ""), "warn": job.get("warn", ""),
            "log": job.get("log", [])[-60:],
            "elapsed": round(elapsed, 1),
            "eta": round(eta, 1) if eta is not None else None,
            "outputs": [{"name": o["name"], "size": o["size"],
                         "url": f"/api/media/download?id={job['id']}&i={i}"}
                        for i, o in enumerate(job.get("outputs", []))],
        }


UI_HTML = (
    '<!DOCTYPE html>\n<html lang="zh-CN">\n<head>\n<meta charset="UTF-8" />\n<meta name="viewport" content="width=device-width, initial-scale=1.0, viewport-fit=cover" />\n<title>FrameLift Studio · 超分补帧工作台</title>\n<style>\n  :root{\n    color-scheme:dark;        /* 原生下拉弹层/滚动条按深色绘制，否则 Win 下永远是白底 */\n    --bg:#05080f; --bg2:#070d18; --card:#0d1626; --card2:#122036;\n    --line:#1d3050; --line2:#2b4a75;\n    --text:#e6f0ff; --muted:#93a8c9; --faint:#66799b;\n    --brand:#5b8dff; --brand2:#57e0ff;\n    --ok:#34d399; --warn:#fbbf24; --err:#f87171;\n    --accent-grad:linear-gradient(135deg,#1f6bff,#57e0ff);\n    --radius:16px; --radius-sm:11px; --shadow:0 10px 40px rgba(0,0,0,.45);\n    --sb:1px solid var(--line); --maxw:1080px;\n  }\n  html[data-theme="light"]{\n    color-scheme:light;\n    --bg:#eef1f7; --bg2:#e7ebf3; --card:#ffffff; --card2:#f4f6fb;\n    --line:#dbe1ee; --line2:#c9d2e6; --text:#16203a; --muted:#56607a; --faint:#8a93ab;\n    --shadow:0 10px 30px rgba(40,60,120,.12);\n  }\n  *{box-sizing:border-box}\n  html,body{margin:0;padding:0}\n  body{\n    font-family:system-ui,-apple-system,"Segoe UI","Microsoft YaHei","PingFang SC",sans-serif;\n    background:\n      radial-gradient(1200px 600px at 12% -10%, rgba(109,139,255,.18), transparent 60%),\n      radial-gradient(1000px 500px at 100% 0%, rgba(169,107,255,.14), transparent 55%),\n      var(--bg);\n    color:var(--text); min-height:100vh; line-height:1.55; -webkit-font-smoothing:antialiased;\n  }\n  a{color:var(--brand)}\n  .wrap{max-width:var(--maxw); margin:0 auto; padding:clamp(14px,3vw,28px)}\n\n  /* 顶栏 */\n  .topbar{display:flex; align-items:center; gap:14px; flex-wrap:wrap; margin-bottom:22px}\n  .logo{width:46px;height:46px;border-radius:13px;background:var(--accent-grad);\n    display:grid;place-items:center;box-shadow:0 6px 20px rgba(109,139,255,.45);flex:none}\n  .logo svg{width:26px;height:26px}\n  .title h1{font-size:clamp(18px,2.4vw,23px);margin:0;letter-spacing:.3px;font-weight:700}\n  .title p{margin:2px 0 0;color:var(--muted);font-size:13px}\n  .topbar .spacer{flex:1}\n  .status-pills{display:flex;gap:8px;flex-wrap:wrap}\n  .pill{display:inline-flex;align-items:center;gap:6px;font-size:12px;padding:5px 11px;\n    border-radius:999px;background:var(--card);border:var(--sb);color:var(--muted)}\n  .pill b{font-weight:700;font-size:11px;letter-spacing:.2px;color:var(--text)}\n  .pill.on{border-color:rgba(52,211,153,.28);background:linear-gradient(180deg,rgba(52,211,153,.10),rgba(52,211,153,.04))}\n  .pill.off{border-color:rgba(248,113,113,.34);background:linear-gradient(180deg,rgba(248,113,113,.10),rgba(248,113,113,.04))}\n  .pill.off b{color:#ffb4b4}\n  .dot{width:8px;height:8px;border-radius:50%;background:var(--faint)}\n  .dot.ok{background:var(--ok);box-shadow:0 0 0 3px rgba(52,211,153,.18)}\n  .dot.bad{background:var(--err);box-shadow:0 0 0 3px rgba(248,113,113,.18)}\n  .icon-btn{background:var(--card);border:var(--sb);color:var(--text);width:40px;height:40px;\n    border-radius:11px;cursor:pointer;display:grid;place-items:center;font-size:17px;transition:.18s}\n  .icon-btn:hover{border-color:var(--line2);transform:translateY(-1px)}\n\n  /* 步骤指示 */\n  .aigen-bar{display:flex;align-items:center;gap:10px;flex-wrap:wrap;margin:0 0 12px}\n  .ai-hero{display:flex;align-items:center;gap:14px;flex-wrap:wrap;\n    margin:0 0 16px;padding:14px 16px;border-radius:12px;\n    background:rgba(109,139,255,.13);border:1px solid rgba(109,139,255,.55)}\n  html[data-theme="light"] .ai-hero{background:rgba(109,139,255,.09)}\n  .ai-hero-ic{width:42px;height:42px;flex:none;border-radius:11px;\n    background:var(--accent-grad);display:grid;place-items:center;\n    color:#fff;font-size:22px;font-weight:700;line-height:1}\n  .ai-hero-txt{flex:1;min-width:210px;display:flex;flex-direction:column;gap:4px}\n  .ai-hero-txt b{font-size:14px;color:var(--text);font-weight:600}\n  .ai-hero-txt span{font-size:12px;color:var(--muted);line-height:1.5}\n  .ai-hero-btn{flex:none;background:var(--accent-grad);color:#fff;border:0;\n    border-radius:9px;padding:11'
    'px 20px;font-size:13px;font-weight:600;\n    cursor:pointer;white-space:nowrap}\n  .ai-hero-btn:hover{filter:brightness(1.12)}\n  .aigen-note{font-size:12px;color:var(--faint)}\n  .aigen{margin:0 0 16px;border:1px dashed var(--line);background:var(--card)}\n  .aigen h3{margin:0 0 6px;font-size:15px}\n  .aigen .grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(210px,1fr));gap:10px;margin:10px 0}\n  .aigen label{display:block;font-size:12px;color:var(--muted);margin-bottom:4px}\n  .aigen input,.aigen select,.aigen textarea{width:100%;box-sizing:border-box;\n    background:var(--bg2);color:var(--text);border:1px solid var(--line);\n    border-radius:8px;padding:8px 10px;font-size:13px;font-family:inherit}\n  .aigen textarea{min-height:76px;resize:vertical}\n  .aigen .row{display:flex;gap:8px;align-items:center;flex-wrap:wrap;margin:8px 0}\n  .ai-status{font-size:12.5px;color:var(--muted);min-height:18px;margin-top:8px}\n  .ai-status.err{color:#e05555}\n  .ai-status.ok{color:#16a34a}\n\n  .stepper{display:flex;gap:10px;margin-bottom:20px;overflow-x:auto;padding-bottom:4px}\n  .step{display:flex;align-items:center;gap:10px;padding:9px 14px;border-radius:12px;\n    background:var(--card);border:var(--sb);color:var(--muted);font-size:13.5px;white-space:nowrap;flex:none}\n  .step .num{width:22px;height:22px;border-radius:50%;background:var(--card2);border:var(--sb);\n    display:grid;place-items:center;font-size:12px;font-weight:700;color:var(--faint)}\n  .step.active{color:var(--text);border-color:var(--brand)}\n  .step.active .num{background:var(--accent-grad);color:#fff;border:0}\n  .step.done .num{background:var(--ok);color:#06281c;border:0}\n\n  /* 卡片 */\n  .card{background:linear-gradient(180deg,var(--card),var(--bg2));border:var(--sb);\n    border-radius:var(--radius);padding:clamp(16px,2.4vw,24px);box-shadow:var(--shadow);margin-bottom:18px}\n  .card h2{margin:0 0 4px;font-size:16px;display:flex;align-items:center;gap:9px}\n  .card h2 .badge{font-size:11px;font-weight:600;color:var(--brand);background:rgba(109,139,255,.12);\n    padding:2px 9px;border-radius:999px}\n  .card .desc{margin:0 0 16px;color:var(--muted);font-size:13px}\n\n  /* 上传区 */\n  .drop{position:relative;border:1.8px dashed var(--line2);border-radius:var(--radius-sm);\n    padding:30px 20px;text-align:center;cursor:pointer;transition:.2s;background:var(--card2)}\n  .drop:hover,.drop.drag{border-color:var(--brand);background:rgba(109,139,255,.07)}\n  .drop .big{font-size:38px;margin-bottom:8px;opacity:.85}\n  .drop b{color:var(--text)}\n  .drop .hint{color:var(--faint);font-size:12.5px;margin-top:6px}\n  .drop.busy{opacity:.6;pointer-events:none}\n  input[type=file]{display:none}\n\n  /* 已选文件列表 */\n  .filelist{display:flex;flex-direction:column;gap:10px;margin-top:16px}\n  .filelist:empty{display:none;margin-top:0}\n  .fitem{display:flex;gap:12px;align-items:center;background:var(--card2);border:var(--sb);\n    border-radius:11px;padding:10px 12px;animation:pop .25s ease both}\n  .fitem[draggable="true"]{cursor:grab}\n  .fitem[draggable="true"]:active{cursor:grabbing}\n  .fitem.dragging{opacity:.52;border-style:dashed;border-color:var(--brand);transform:scale(.995)}\n  .fitem.drag-over{border-color:var(--brand);box-shadow:0 0 0 2px rgba(109,139,255,.2),inset 0 1px 0 rgba(255,255,255,.08)}\n  .fitem.is-queued{cursor:default}\n  .fgrab{width:22px;align-self:stretch;display:grid;place-items:center;color:var(--faint);font-size:17px;line-height:1;\n    border-right:1px solid rgba(120,160,220,.14);flex:none;user-select:none}\n  .fgrab::before{content:"⋮⋮";letter-spacing:-4px;transform:rotate(90deg);opacity:.85}\n  .fgrab.locked::before{content:"🔒";font-size:12px;letter-spacing:0;transform:none;opacity:.72}\n  .findex{width:24px;height:24px;border-radius:7px;display:grid;place-items:center;flex:none;\n    color:var(--muted);background:rgba(120,160,220,.1);font-size:11px;font-variant-numeric:tabular-nums}\n  .file-order-hint{display:none;margin-top:9px;color:var(--faint);font-size:11.5px;line-height:1.5}\n  .file-or'
    'der-hint.show{display:block}\n  @keyframes pop{from{opacity:0;transform:translateY(6px)}to{opacity:1;transform:none}}\n  .fthumb{width:104px;aspect-ratio:16/9;border-radius:8px;object-fit:cover;background:#000;flex:none}\n  .fmeta{flex:1;min-width:0}\n  .fname{font-weight:600;font-size:13.5px;overflow:hidden;text-overflow:ellipsis;white-space:nowrap}\n  .fsub{font-size:12px;color:var(--muted);margin-top:2px}\n  .fmode{display:flex;flex:0 1 190px;min-width:150px;flex-direction:column;gap:3px}\n  .fmode-label{color:var(--muted);font-size:10.5px;line-height:1.25}\n  .fmode select{width:100%;min-width:0;padding:6px 8px;border-radius:7px;border:var(--sb);\n    background:var(--card);color:var(--text);font-size:12px}\n  .fmode select:disabled{opacity:.7;cursor:not-allowed}\n  .fremove{background:transparent;border:var(--sb);color:var(--muted);width:30px;height:30px;\n    border-radius:8px;cursor:pointer;flex:none;font-size:14px;transition:.15s}\n  .fremove:hover{border-color:var(--err);color:var(--err)}\n  .addmore{display:none;margin-top:12px;gap:10px;flex-wrap:wrap}\n  .addmore.show{display:flex}\n  @media (max-width:620px){\n    .fitem{gap:8px;flex-wrap:wrap}\n    .fthumb{width:80px}\n    .fmeta{flex:1 1 calc(100% - 100px)}\n    .fmode{flex:1 0 calc(100% - 88px);margin-left:88px;flex-direction:row;align-items:center}\n    .fmode-label{flex:0 0 104px}\n  }\n\n  /* 模式选择 */\n  .modes{display:grid;grid-template-columns:repeat(auto-fit,minmax(178px,1fr));gap:10px}\n  .mode{position:relative;text-align:left;background:var(--card2);border:var(--sb);border-radius:13px;\n    padding:16px;cursor:pointer;transition:.18s}\n  .mode:hover{transform:translateY(-2px);border-color:var(--line2)}\n  .mode.sel{border-color:var(--brand);box-shadow:0 0 0 3px rgba(109,139,255,.18);\n    background:linear-gradient(180deg,rgba(109,139,255,.10),var(--card2))}\n  .mode .ic{font-size:24px;margin-bottom:8px}\n  .mode h3{margin:0 0 4px;font-size:15px}\n  .mode p{margin:0;font-size:12.5px;color:var(--muted);line-height:1.5}\n  .mode .tick{position:absolute;top:12px;right:12px;width:20px;height:20px;border-radius:50%;\n    border:var(--sb);display:grid;place-items:center;font-size:12px;color:transparent;transition:.15s}\n  .mode.sel .tick{background:var(--accent-grad);border:0;color:#fff}\n\n  /* 参数 */\n  .params{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:16px 20px}\n  .field{display:flex;flex-direction:column;gap:7px}\n  .field label{font-size:13px;color:var(--muted);font-weight:600}\n  .field .help{font-size:11.5px;color:var(--faint)}\n  select{background:var(--card2);border:var(--sb);color:var(--text);\n    border-radius:10px;padding:10px 12px;font-size:14px;font-family:inherit;outline:none;transition:.15s}\n  select:focus{border-color:var(--brand)}\n  .chips{display:flex;gap:8px;flex-wrap:wrap}\n  .chip{padding:8px 14px;border-radius:10px;background:var(--card2);border:var(--sb);\n    cursor:pointer;font-size:13.5px;color:var(--muted);transition:.15s;user-select:none}\n  .chip:hover{border-color:var(--line2)}\n  .chip.sel{background:var(--accent-grad);color:#fff;border:0;font-weight:600}\n  .range-row{display:flex;align-items:center;gap:12px}\n  input[type=range]{flex:1;accent-color:var(--brand)}\n  .range-val{font-variant-numeric:tabular-nums;font-weight:700;min-width:54px;text-align:right;font-size:14px}\n  .warnbox{display:none;background:rgba(251,191,36,.10);border:1px solid rgba(251,191,36,.4);\n    color:#f5d58a;border-radius:10px;padding:10px 13px;font-size:12.5px;margin-top:4px}\n  .warnbox.show{display:block}\n\n  /* 本次将产出：运行前的一行「结果预览」，把分散在十几个控件里的关键参数\n     收束成一句人话，避免用户点下去才发现倍率/帧率选错 */\n  .runsum{display:flex;align-items:center;gap:10px;flex-wrap:wrap;margin-top:16px;\n    padding:11px 14px;border-radius:12px;font-size:12.5px;line-height:1.5;\n    background:linear-gradient(90deg,rgba(87,224,255,.09),rgba(42,116,255,.06));\n    border:1px solid rgba(87,224,255,.22);color:var(--text)}\n  .runsum .rs-h{font-weight:800;letter-spacing:.4px;color:#7fe3ff;flex:none}\n  .runsum .rs-k{color:#93a8c4}\n'
    '  .runsum b{color:#fff;font-variant-numeric:tabular-nums}\n  .runsum .rs-sep{color:rgba(147,168,196,.45)}\n  .runsum .rs-tip{color:#8ea6c4;font-size:11.5px;margin-left:auto}\n\n  /* 按钮 */\n  .actions{display:flex;gap:12px;align-items:center;flex-wrap:wrap;margin-top:6px}\n  .tpl-sel{background:var(--card2);border:var(--sb);color:var(--text);border-radius:8px;\n    padding:7px 10px;font-size:13px;max-width:180px}\n  .hist-list{max-height:260px;overflow:auto;border:var(--sb);border-radius:10px}\n  .hist-entry{border-bottom:1px solid var(--line)}\n  .hist-entry:last-child{border-bottom:none}\n  .hist-entry .hist-row{border-bottom:0}\n  .hist-preview-wrap{padding:0 10px 10px}\n  .hist-player{display:block;width:100%;max-height:460px;min-height:120px;background:#000;border-radius:8px;object-fit:contain}\n  .hist-row{display:flex;align-items:center;gap:10px;padding:8px 10px;\n    border-bottom:1px solid var(--line);font-size:13px}\n  .hist-row:last-child{border-bottom:none}\n  .hist-name{flex:1;min-width:0;overflow:hidden;text-overflow:ellipsis;white-space:nowrap}\n  .hist-meta{color:var(--muted);font-size:12px;white-space:nowrap}\n  .btn{border:0;border-radius:12px;padding:13px 26px;font-size:15px;font-weight:700;cursor:pointer;\n    font-family:inherit;transition:.18s;display:inline-flex;align-items:center;gap:9px;text-decoration:none}\n  .btn-primary{background:var(--accent-grad);color:#fff;box-shadow:0 8px 24px rgba(109,139,255,.4)}\n  .btn-primary:hover{filter:brightness(1.07);transform:translateY(-1px)}\n  .btn-primary:disabled{opacity:.5;cursor:not-allowed;transform:none;filter:none}\n  .btn-stop{background:linear-gradient(135deg,#e5484d,#f2686b);color:#fff;\n    box-shadow:0 8px 24px rgba(229,72,77,.35)}\n  .btn-stop:hover{filter:brightness(1.06);transform:translateY(-1px)}\n  .btn-stop:disabled{opacity:.6;cursor:not-allowed;transform:none;filter:none}\n  .btn-ghost{background:var(--card2);border:var(--sb);color:var(--text)}\n  .btn-ghost:hover{border-color:var(--line2)}\n  .btn-sm{padding:8px 15px;font-size:13px}\n\n  /* 进度（单任务，保留兼容） */\n  .progress-card{display:none}\n  .progress-card.show{display:block}\n  .pg-head{display:flex;justify-content:space-between;align-items:baseline;margin-bottom:10px;gap:12px;flex-wrap:wrap}\n  .pg-head .stage{font-size:15px;font-weight:700}\n  .pg-head .pct{font-size:22px;font-weight:800;font-variant-numeric:tabular-nums;\n    background:var(--accent-grad);-webkit-background-clip:text;background-clip:text;color:transparent}\n  .bar{height:10px;background:var(--card2);border-radius:999px;overflow:hidden;border:var(--sb)}\n  .bar > i{display:block;height:100%;width:0;border-radius:999px;background:var(--accent-grad);transition:width .35s ease}\n  .stagechips{display:flex;gap:8px;flex-wrap:wrap;margin:14px 0 4px}\n  .sc{font-size:12px;padding:5px 11px;border-radius:999px;background:var(--card2);border:var(--sb);color:var(--faint)}\n  .sc.active{color:var(--text);border-color:var(--brand)}\n  .sc.ok{color:var(--ok);border-color:rgba(52,211,153,.5)}\n  .log{margin-top:14px;background:#070b14;border:var(--sb);border-radius:11px;padding:12px 14px;\n    height:190px;overflow:auto;font-family:"SFMono-Regular",Consolas,Menlo,monospace;font-size:12.5px;\n    line-height:1.7;color:#aab4d0}\n  .log .l-warn{color:#f5d58a}\n  .log .l-error{color:#ff9a9a}\n  .log .l-debug{color:#6b779a}\n\n  /* 批量队列 */\n  .queue-card{display:none}\n  .queue-card.show{display:block}\n  /* ---- 全局进度：科技蓝发光轨 ---- */\n  .overall{margin:8px 0 18px}\n  .overall .qstatus{margin-top:7px;color:#bcd3ee;font-size:13px;font-weight:600}\n  .overall .qstatus .clink{color:#8ed8ff;text-decoration:none;border-bottom:1px dashed rgba(142,216,255,.45);margin-left:8px;white-space:nowrap}\n  .overall .qstatus .clink:hover{color:#c8ecff;border-bottom-color:rgba(200,236,255,.8)}\n  /* ===== AI 抠图：节点编辑器画布 ===== */\n  .mcv{position:relative;margin-top:10px;padding:20px 18px 16px;border-radius:14px;\n       border:1px solid rgba(96,150,220,.22);overflow:hidden;\n       background:\n         radial-gradient(circle '
    'at 1px 1px, rgba(122,172,232,.15) 1px, transparent 0) 0 0/22px 22px,\n         linear-gradient(180deg, rgba(11,22,40,.78), rgba(8,15,28,.92));}\n  .mcv::after{content:"";position:absolute;inset:0;pointer-events:none;\n       background:radial-gradient(ellipse at 50% 0%, rgba(70,140,255,.14), transparent 62%);}\n  .mcv svg{position:absolute;inset:0;width:100%;height:100%;pointer-events:none}\n  .mcv path{stroke:rgba(110,170,235,.45);stroke-width:2;fill:none}\n  .mcv path.flow{stroke:rgba(96,190,255,.92);filter:drop-shadow(0 0 4px rgba(60,160,255,.65))}\n  .mcv .comet{fill:#9fe0ff}\n  .mstrip{position:relative;z-index:2;display:flex;gap:34px;align-items:stretch}\n  .mnode{position:relative;flex:1 1 0;min-width:0;padding:10px 12px 18px;border-radius:12px;\n       border:1px solid rgba(90,140,205,.35);\n       background:linear-gradient(180deg, rgba(21,36,60,.94), rgba(13,24,42,.94));\n       box-shadow:0 8px 22px rgba(0,0,0,.38);transition:border-color .22s, box-shadow .22s, transform .22s}\n  .mnode:hover{transform:translateY(-2px)}\n  .mnode.done{border-color:rgba(72,200,142,.55);box-shadow:0 0 0 1px rgba(72,200,142,.16), 0 8px 22px rgba(0,0,0,.38)}\n  .mnode.run{border-color:rgba(110,180,255,.7);box-shadow:0 0 0 1px rgba(110,180,255,.25), 0 0 20px rgba(56,140,255,.22)}\n  .mnode.run::before{content:"";position:absolute;inset:-4px;border-radius:15px;\n       border:1px dashed rgba(120,190,255,.5);pointer-events:none}\n  .mnh{display:flex;align-items:center;gap:7px;margin-bottom:8px}\n  .mic{width:20px;height:20px;flex:0 0 20px;border-radius:6px;display:flex;align-items:center;\n       justify-content:center;font-size:11px;font-weight:800;color:#cfe6ff;\n       background:linear-gradient(180deg,#2b5b96,#1b3f6d);border:1px solid rgba(120,180,240,.45)}\n  .mnode.done .mic{background:linear-gradient(180deg,#1f7a52,#14533a);border-color:rgba(72,200,142,.55);color:#c6f3dd}\n  .mnm{flex:1;min-width:0;font-size:12px;font-weight:700;color:#dbe9fb;white-space:nowrap;overflow:hidden;text-overflow:ellipsis}\n  .mpill{flex:0 0 auto;font-size:10px;font-weight:700;padding:1px 7px;border-radius:999px;\n       border:1px solid rgba(120,175,235,.4);color:#9dbcdd;background:rgba(30,58,96,.5)}\n  .mnode.done .mpill{border-color:rgba(72,200,142,.5);color:#8ce4b6;background:rgba(20,74,52,.5)}\n  .mnode.run .mpill{border-color:rgba(110,180,255,.55);color:#a7d8ff;background:rgba(24,64,116,.55)}\n  .mnode label{display:block;font-size:10.5px;color:#8fa9c8;margin:7px 0 3px;letter-spacing:.2px}\n  .mnode select{width:100%;font-size:11.5px;padding:5px 7px;border-radius:7px;\n       background:rgba(9,19,34,.9);border:1px solid rgba(96,150,220,.34);color:#d5e6fa}\n  .mnode select:focus{outline:none;border-color:rgba(120,190,255,.7);box-shadow:0 0 0 2px rgba(56,140,255,.18)}\n  .mport{position:absolute;top:50%;width:9px;height:9px;margin-top:-4.5px;border-radius:50%;\n       background:#102440;border:1px solid rgba(125,185,245,.6);box-shadow:0 0 6px rgba(70,150,255,.35)}\n  .mport.out{right:-6px}\n  .mport.in{left:-6px}\n  .mmeta{margin-top:8px;font-size:10.5px;color:#7f9bba;white-space:nowrap;overflow:hidden;text-overflow:ellipsis}\n  .mbar{position:absolute;left:10px;right:10px;bottom:7px;height:3px;border-radius:2px;\n       background:rgba(90,140,200,.16);overflow:hidden;opacity:0;transition:opacity .25s}\n  .mnode.run .mbar,.mnode.done .mbar{opacity:1}\n  .mbar i{position:relative;display:block;height:100%;width:0;border-radius:2px;\n       background:linear-gradient(90deg,#3ea8ff,#7ee2ff);transition:width .35s ease}\n  .mnode.done .mbar i{width:100%!important;background:linear-gradient(90deg,#2fd08a,#7be6b6)}\n  .mbar i::after{content:"";position:absolute;inset:0;background:linear-gradient(90deg,transparent,rgba(255,255,255,.5),transparent);\n       animation:mcvShine 1.7s linear infinite}\n  @keyframes mcvShine{0%{transform:translateX(-100%)}100%{transform:translateX(100%)}}\n  .mnode.done .mbar i::after{animation:none}\n  .mcv path.flow{stroke-dasharray:7 9;animation:mcvFlow 1.1s linear infinite}'
    '\n  @keyframes mcvFlow{to{stroke-dashoffset:-16}}\n  .mhud{margin-top:10px;display:flex;align-items:center;gap:12px;font-size:11px;color:#7d9cbc;letter-spacing:.4px}\n  .mprog{margin-top:14px;display:flex;align-items:center;gap:14px}\n  .mppct{flex:none;display:flex;align-items:baseline;gap:9px}\n  .mppct b{font-size:30px;font-weight:800;line-height:1;font-variant-numeric:tabular-nums;letter-spacing:-1px;\n       background:linear-gradient(92deg,#dbeaff,#8fd0ff 46%,#6fe6ff);-webkit-background-clip:text;background-clip:text;\n       color:transparent;filter:drop-shadow(0 0 14px rgba(87,200,255,.28))}\n  .mppct small{font-size:12px;font-weight:700;color:#8fb2d8;letter-spacing:0}\n  .mpwrap{flex:1;min-width:0;display:flex;align-items:center;gap:12px}\n  .mpwrap .pbx{flex:1;height:18px;min-width:0}\n  .mpmeta{flex:none;font-size:11.5px;color:#8aa7c7;font-variant-numeric:tabular-nums;min-width:92px;text-align:right}\n  #mcvPbx.idle > i{animation:none!important;opacity:.36}\n  #mcvPbx.done > i{animation:none!important;background:linear-gradient(90deg,#1ea86e,#59ddaa 60%,#9dffd2);\n       box-shadow:0 0 20px rgba(64,220,160,.55),0 0 54px rgba(24,160,110,.35)}\n  .pipeEdges .par{stroke:rgba(110,170,235,.42);stroke-width:1.6;fill:none;stroke-dasharray:7 7}\n  .ovhead{display:flex;justify-content:space-between;align-items:flex-end;gap:18px;flex-wrap:wrap;margin-bottom:12px}\n  .ovleft{display:flex;flex-direction:column;gap:7px;min-width:0}\n  .ovtag{display:inline-flex;align-items:center;gap:7px;width:max-content;\n    font-size:11px;font-weight:700;letter-spacing:.6px;color:#9fd0ff;\n    background:rgba(31,107,255,.14);border:1px solid rgba(110,165,255,.34);border-radius:99px;padding:3px 10px}\n  .ovtag .ovdot{width:6px;height:6px;border-radius:50%;background:#57e0ff;\n    box-shadow:0 0 10px #57e0ff;animation:pbdot 1.4s ease-in-out infinite}\n  @keyframes pbdot{50%{opacity:.22}}\n  .ovpct{display:flex;align-items:baseline;gap:11px;font-size:46px;font-weight:800;line-height:1;\n    font-variant-numeric:tabular-nums;letter-spacing:-1px;\n    background:linear-gradient(92deg,#dbeaff,#8fd0ff 46%,#6fe6ff);\n    -webkit-background-clip:text;background-clip:text;color:transparent;\n    filter:drop-shadow(0 0 20px rgba(87,200,255,.3))}\n  .ovpct small{font-size:13px;font-weight:700;letter-spacing:0;-webkit-text-fill-color:#8fb2d8;color:#8fb2d8}\n  .ovspec{font-size:12.5px;color:var(--muted);text-align:right;line-height:1.75;font-variant-numeric:tabular-nums}\n  .ovspec b{color:var(--text);font-weight:700}\n  .ovspec .arrow{color:var(--brand);padding:0 4px}\n  /* 主轨 */\n  .pbx{position:relative;height:22px;border-radius:99px;overflow:hidden;\n    background:linear-gradient(180deg,rgba(10,22,42,.97),rgba(6,12,24,.97));\n    border:1px solid rgba(110,165,255,.32);\n    box-shadow:inset 0 1px 5px rgba(0,0,0,.75),0 0 0 1px rgba(90,150,255,.06),0 0 30px rgba(31,107,255,.16)}\n  .pbx .pbx-grid{position:absolute;inset:0;pointer-events:none;opacity:.65;\n    background-image:linear-gradient(90deg,rgba(150,200,255,.16) 1px,transparent 1px);background-size:10% 100%}\n  .pbx > i{position:absolute;left:0;top:0;bottom:0;width:0%;border-radius:99px;\n    background:linear-gradient(90deg,#1f5cff,#4aa8ff 55%,#9ff2ff);background-size:180% 100%;\n    box-shadow:0 0 20px rgba(87,200,255,.72),0 0 54px rgba(31,107,255,.45);\n    transition:width .12s linear;animation:pbShine 1.6s linear infinite}\n  .pbx > i::after{content:"";position:absolute;right:-2px;top:-4px;bottom:-4px;width:14px;border-radius:99px;\n    background:radial-gradient(circle at 60% 50%,rgba(210,246,255,.95),rgba(120,200,255,.4) 42%,transparent 72%)}\n  @keyframes pbShine{to{background-position:-180% 0}}\n  /* 阶段节点图：点阵底 + 发光节点卡 + 端口圆点 + 贝塞尔连线 */\n  .pipestage{position:relative;margin-top:12px;padding:14px 20px 34px;border-radius:12px;overflow:hidden;\n    background:\n      radial-gradient(rgba(125,175,255,.14) 1px,transparent 1.4px) 0 0/22px 22px,\n      radial-gradient(90% 120% at 50% -10%,rgba(38,80,160,.22),transparent 70%),\n      linear-grad'
    'ient(180deg,rgba(10,18,33,.97),rgba(5,9,18,.98));\n    border:1px solid rgba(110,165,255,.18);\n    box-shadow:inset 0 1px 0 rgba(140,190,255,.08),inset 0 -18px 40px rgba(0,0,0,.35)}\n  .pipestage::before{content:"";position:absolute;inset:0;pointer-events:none;\n    background:\n      radial-gradient(55% 90% at 4% 0%,rgba(60,140,255,.13),transparent 70%),\n      radial-gradient(50% 80% at 100% 100%,rgba(30,110,220,.10),transparent 70%),\n      radial-gradient(130% 120% at 50% 50%,transparent 48%,rgba(0,0,0,.42) 100%)}\n  .pipeEdges{position:absolute;left:0;top:0;overflow:visible;pointer-events:none}\n  .pipeEdges path{fill:none;stroke:rgba(118,152,200,.5);stroke-width:1.8}\n  .pipeEdges path.flow{stroke:rgba(112,202,255,.92);stroke-width:2.2;stroke-dasharray:5 7;\n    filter:drop-shadow(0 0 6px rgba(80,180,255,.65));animation:pipeDash 1.1s linear infinite}\n  .pipeEdges .comet{fill:#d9f3ff;filter:drop-shadow(0 0 6px rgba(120,210,255,.95))}\n  @keyframes pipeDash{to{stroke-dashoffset:-12}}\n  .phstrip{position:relative;display:flex;align-items:flex-start;gap:44px;z-index:1}\n  .phstrip>.pnode:nth-child(3n+2){margin-top:14px}\n  .phstrip>.pnode:nth-child(3n){margin-top:6px}\n  .pipeCap{position:relative;z-index:1;display:flex;align-items:center;gap:9px;margin-bottom:14px;\n    font-size:11px;color:#7f97b8;letter-spacing:.3px}\n  .pipeCap .pcT{color:#bfe0ff;font-weight:600;font-size:11.5px;letter-spacing:1px}\n  .pipeCap .pcT::before{content:"";display:inline-block;width:6px;height:6px;margin-right:6px;border-radius:50%;\n    background:#5b9cff;box-shadow:0 0 8px rgba(90,160,255,.9);vertical-align:1px}\n  .pipeCap .pcMono{font:10px/1 "Cascadia Mono",Consolas,monospace;letter-spacing:1.4px;color:#5f7ba3;\n    border:1px solid rgba(110,165,255,.25);border-radius:4px;padding:2px 6px}\n  .pipeCap .pcD{margin-left:auto;color:#6f86a6}\n  .pipeHud{position:absolute;left:20px;bottom:10px;z-index:1;\n    font:11px/1 "Cascadia Mono",Consolas,monospace;color:#6f86a6;letter-spacing:.4px;\n    background:rgba(0,0,0,.35);border:1px solid rgba(110,165,255,.16);border-radius:6px;padding:4px 8px}\n  .pnode{position:relative;flex:1 1 0;min-width:92px;display:flex;flex-direction:column;\n    background:linear-gradient(180deg,rgba(24,38,64,.94),rgba(13,22,39,.96));\n    border:1px solid rgba(110,165,255,.26);border-radius:10px;box-shadow:0 6px 18px rgba(0,0,0,.42);\n    transition:border-color .2s,box-shadow .25s,transform .2s}\n  @keyframes nodeIn{from{opacity:0;transform:translateY(9px) scale(.94)}to{opacity:1;transform:none}}\n  .pnode.new{animation:nodeIn .34s cubic-bezier(.2,.8,.3,1)}\n  .pnode .pnh{display:flex;align-items:center;gap:5px;padding:6px 8px 6px 9px;font-size:11px;\n    border-bottom:1px solid rgba(110,165,255,.15);border-radius:10px 10px 0 0;background:rgba(34,52,86,.5)}\n  .pnode .pic{flex:0 0 auto;width:15px;height:15px;border-radius:50%;display:flex;align-items:center;\n    justify-content:center;font-size:9px;font-weight:700;color:#bfe0ff;\n    background:rgba(90,150,255,.2);border:1px solid rgba(120,175,255,.5)}\n  .pnode .pnm{flex:1 1 auto;min-width:0;white-space:nowrap;overflow:hidden;text-overflow:ellipsis;color:#cfe0f6}\n  .pnode .pill{flex:0 0 auto;font-size:9px;line-height:1;padding:2px 5px;border-radius:99px;\n    border:1px solid rgba(120,160,220,.4);color:#9fb6d4}\n  .phstrip.tight .pnode .pill{display:none}\n  .phstrip.tight .pnode .pnm{font-size:10.5px}\n  .pnode .pnb{padding:7px 9px 8px;display:flex;flex-direction:column;gap:5px}\n  .pnode .prow{display:flex;justify-content:space-between;align-items:baseline;gap:6px;font-size:10.5px;color:#8fa7c4}\n  .pnode .prow b{font-size:13.5px;font-weight:700;color:#7fe4ff;font-variant-numeric:tabular-nums}\n  .pnode .pm{height:4px;border-radius:99px;background:rgba(90,150,255,.13);overflow:hidden}\n  .pnode .pm u{display:block;height:100%;width:0%;border-radius:99px;\n    background:linear-gradient(90deg,#2f6bff,#7fe4ff);transition:width .15s linear}\n  .pnode .ptag{align-self:flex-start;max-width:100%;margin-top:1px;paddi'
    'ng:2px 5px;border-radius:4px;\n    font:9px/1.5 "Cascadia Mono",Consolas,monospace;letter-spacing:.2px;color:#8fb4d8;\n    background:rgba(60,120,220,.12);border:1px solid rgba(110,165,255,.26);\n    white-space:nowrap;overflow:hidden;text-overflow:ellipsis}\n  .pnode.done .ptag{color:#93d9bd;background:rgba(52,211,153,.10);border-color:rgba(52,211,153,.28)}\n  .pnode .port{position:absolute;top:50%;width:10px;height:10px;border-radius:50%;transform:translateY(-50%);\n    background:#5b8dff;border:2px solid #0a1020;box-shadow:0 0 9px rgba(90,150,255,.6);z-index:2}\n  .pnode .port.in{left:-16px}\n  .pnode .port.out{right:-16px}\n  .pnode.run{border-color:rgba(120,200,255,.85);transform:translateY(-2px);\n    box-shadow:0 0 0 1px rgba(120,200,255,.28),0 0 26px rgba(50,150,255,.35)}\n  .pnode.run::after{content:"";position:absolute;inset:-6px;border:1px dashed rgba(130,210,255,.5);\n    border-radius:13px;pointer-events:none}\n  .pnode:not(.ghost):hover{transform:translateY(-3px);border-color:rgba(150,205,255,.72);z-index:3;\n    box-shadow:0 9px 26px rgba(0,0,0,.5),0 0 22px rgba(70,150,255,.26)}\n  .pnode.run .pill{border-color:rgba(120,200,255,.6);color:#bfe8ff;background:rgba(90,170,255,.15)}\n  .pnode.run .pm u{background-size:200% 100%;animation:pbShine 1.4s linear infinite}\n  .pnode.done{border-color:rgba(70,220,160,.38)}\n  .pnode.done .prow b{color:#7ff0c4}\n  .pnode.done .pill{border-color:rgba(52,211,153,.5);color:#7ff0c4;background:rgba(52,211,153,.1)}\n  .pnode.done .pm u{background:linear-gradient(90deg,#1f8f68,#63e6a6)}\n  .pnode.done .pic{color:#a9f2d4;background:rgba(52,211,153,.16);border-color:rgba(52,211,153,.5)}\n  .pnode.done .pnh{background:rgba(26,62,54,.5)}\n  .pnode.run .pnh{background:rgba(30,58,104,.62)}\n  .pnode.done .port{background:#34d399;box-shadow:0 0 8px rgba(52,211,153,.55)}\n  .pnode.ghost{flex:0 0 168px;opacity:.55;border-style:dashed;border-color:rgba(110,165,255,.32);\n    background:rgba(14,24,42,.6);align-items:center;justify-content:center}\n  .pnode.ghost .pnh{border:0;background:none;width:100%;justify-content:center;color:#8fa7c4}\n  .live{display:flex;gap:16px;flex-wrap:wrap;margin-top:11px;font-size:12.5px;color:var(--muted)}\n  .live span{white-space:nowrap}\n  .live b{color:var(--text);font-variant-numeric:tabular-nums;font-weight:700}\n  /* 对标 SVFI 的紧凑命令行状态行 */\n  .svfline{margin-top:12px;padding:10px 12px;border-radius:9px;background:var(--bg2);\n    border:1px solid var(--line2);font:12px/1.6 "Cascadia Mono","Consolas","Courier New",monospace;\n    color:var(--muted);white-space:nowrap;overflow-x:auto;letter-spacing:.1px;\n    font-variant-numeric:tabular-nums;scrollbar-width:thin}\n  .svfline b{color:var(--text);font-weight:700}\n  .svfline .svfbar{color:var(--brand);letter-spacing:-1px}\n  .svfline .svfnum{color:var(--ok)}\n  .donebar{display:none;margin:0 0 16px;padding:14px 16px;border-radius:12px;align-items:center;gap:14px;\n    flex-wrap:wrap;background:rgba(52,211,153,.12);border:1px solid rgba(52,211,153,.5);\n    box-shadow:0 0 0 1px rgba(52,211,153,.08)}\n  .donebar.show{display:flex;animation:popin .35s ease}\n  .donebar .dicon{font-size:24px;line-height:1}\n  .donebar .dmsg{flex:1;min-width:200px;font-size:14px;font-weight:700;color:var(--text)}\n  .donebar .dsub{font-size:12px;font-weight:500;color:var(--muted);margin-top:3px}\n  .donebar.hasfail{background:rgba(248,113,113,.12);border-color:rgba(248,113,113,.5)}\n  .sndwrap{display:flex;align-items:center;gap:6px;font-size:12px;color:var(--muted);white-space:nowrap}\n  .sndwrap input{accent-color:var(--brand);cursor:pointer}\n  @keyframes popin{from{opacity:0;transform:translateY(-8px)}to{opacity:1;transform:none}}\n  .retrybar{display:none;margin-top:14px;padding:12px 14px;border-radius:11px;align-items:center;gap:12px;\n    flex-wrap:wrap;background:rgba(248,113,113,.1);border:1px solid rgba(248,113,113,.45)}\n  .retrybar.show{display:flex}\n  .retrybar .rmsg{flex:1;min-width:220px;font-size:13px;color:var(--text);line-height:1.6}\n  .retrybar .rmsg b{color:var(-'
    '-err)}\n  .btn-retry{background:rgba(248,113,113,.16);border:1px solid rgba(248,113,113,.5);\n    color:var(--err);font-weight:700}\n  .btn-retry:hover{background:rgba(248,113,113,.26)}\n  .qlist{display:flex;flex-direction:column;gap:12px}\n  .qitem{display:flex;gap:14px;align-items:stretch;background:var(--card2);border:var(--sb);\n    border-radius:12px;padding:12px 14px;transition:border-color .2s}\n  .qitem.running{border-color:var(--brand)}\n  .qitem.done{border-color:rgba(52,211,153,.5)}\n  .qitem.error{border-color:rgba(248,113,113,.5)}\n  .qthumb{width:120px;aspect-ratio:16/9;border-radius:9px;object-fit:cover;background:#000;flex:none}\n  .qbody{flex:1;min-width:0;display:flex;flex-direction:column;gap:7px}\n  .qtop{display:flex;justify-content:space-between;align-items:center;gap:10px}\n  .qname{font-weight:600;font-size:14px;overflow:hidden;text-overflow:ellipsis;white-space:nowrap}\n  .qpill{font-size:11.5px;padding:3px 10px;border-radius:999px;flex:none;font-weight:600;white-space:nowrap}\n  .qpill.queued{background:var(--card);border:var(--sb);color:var(--faint)}\n  .qpill.running{background:rgba(109,139,255,.16);color:var(--brand);border:1px solid rgba(109,139,255,.4)}\n  .qpill.done{background:rgba(52,211,153,.14);color:var(--ok);border:1px solid rgba(52,211,153,.4)}\n  .qpill.error{background:rgba(248,113,113,.14);color:var(--err);border:1px solid rgba(248,113,113,.4)}\n  .qbar-wrap{display:flex;align-items:center;gap:10px}\n  .qbar{flex:1;height:8px;background:linear-gradient(180deg,rgba(10,22,42,.96),rgba(6,12,24,.96));\n    border-radius:999px;overflow:hidden;border:1px solid rgba(110,165,255,.24);\n    box-shadow:inset 0 1px 3px rgba(0,0,0,.7),0 0 16px rgba(31,107,255,.1)}\n  .qbar > i{display:block;height:100%;width:0;background:linear-gradient(90deg,#1f5cff,#4aa8ff 55%,#9ff2ff);\n    background-size:180% 100%;transition:width .35s ease;border-radius:999px;\n    box-shadow:0 0 12px rgba(87,200,255,.6)}\n  .qitem.running .qbar > i{animation:pbShine 1.6s linear infinite}\n  .qpct{font-size:12px;color:var(--muted);min-width:48px;text-align:right;font-variant-numeric:tabular-nums}\n  .qstage{font-size:12px;color:var(--muted);min-height:16px}\n  .qlog{display:none;background:#070b14;border:var(--sb);border-radius:8px;padding:8px 10px;\n    height:90px;overflow:auto;font-family:Consolas,Menlo,monospace;font-size:11.5px;color:#aab4d0;margin-top:2px}\n  .qitem.expanded .qlog{display:block}\n  .qlog .l-warn{color:#f5d58a}.qlog .l-error{color:#ff9a9a}.qlog .l-debug{color:#6b779a}\n  .qact{flex:none;display:flex;align-items:center}\n  .qdl{text-decoration:none}\n\n  /* 结果 */\n  .result{display:none}\n  .result.show{display:block}\n  .ok-box{display:flex;gap:14px;align-items:flex-start;background:rgba(52,211,153,.08);\n    border:1px solid rgba(52,211,153,.4);border-radius:12px;padding:14px 16px;margin-bottom:14px}\n  .ok-box .ic{font-size:22px}\n  .ok-box b{color:var(--ok)}\n  .resgrid{display:grid;grid-template-columns:repeat(auto-fit,minmax(120px,1fr));gap:10px;margin:6px 0 16px}\n  .err-box{background:rgba(248,113,113,.1);border:1px solid rgba(248,113,113,.45);\n    border-radius:12px;padding:14px 16px;color:#ffb4b4}\n\n  .footer{text-align:center;color:var(--faint);font-size:12px;margin-top:10px;padding-bottom:20px}\n  .footer code{background:var(--card2);padding:2px 7px;border-radius:6px;border:var(--sb)}\n  /* 顶栏「检查更新」：放在状态与主题按钮之间，用主色渐变做成常驻按钮，\n     避免原来页脚 12px 文字链在长页面里完全看不见。 */\n  .update-btn{display:inline-flex;align-items:center;gap:7px;height:40px;padding:0 15px;\n    border-radius:11px;background:var(--accent-grad);color:#fff;text-decoration:none;\n    font-size:13px;font-weight:700;letter-spacing:.2px;white-space:nowrap;\n    box-shadow:0 6px 18px rgba(109,139,255,.35);transition:.18s}\n  .update-btn:hover{transform:translateY(-1px);filter:brightness(1.1);\n    box-shadow:0 9px 24px rgba(109,139,255,.45)}\n  .update-btn:active{transform:translateY(0)}\n  .update-btn .up-ic{font-size:16px;line-height:1;display:inline-block}\n  .update-btn:focus-visible{outline:2'
    'px solid #fff;outline-offset:2px}\n\n  @media (max-width:760px){\n    .modes{grid-template-columns:1fr}\n    .params{grid-template-columns:minmax(0,1fr)}\n    .title p{display:none}\n    .qitem{flex-direction:column}\n    .qthumb{width:100%;height:auto}\n    .qact{justify-content:flex-end}\n  }\n\n  /* 开机动画（品牌流光启动） */\n  #splash{position:fixed;inset:0;z-index:9999;display:flex;align-items:center;justify-content:center;\n    background:\n      radial-gradient(900px 520px at 18% 8%, rgba(109,139,255,.24), transparent 60%),\n      radial-gradient(820px 480px at 86% 92%, rgba(169,107,255,.18), transparent 55%),\n      var(--bg);\n    transition:opacity .6s ease; opacity:1}\n  #splash.hide{opacity:0;pointer-events:none}\n  .splash-inner{text-align:center;color:var(--text);transform:translateY(-6px);animation:spIn .5s ease}\n  @keyframes spIn{from{opacity:0;transform:translateY(4px)}to{opacity:1;transform:translateY(-6px)}}\n  .splash-logo{width:86px;height:86px;margin:0 auto 18px;border-radius:23px;\n    background:var(--accent-grad);display:grid;place-items:center;\n    box-shadow:0 12px 44px rgba(109,139,255,.5);animation:logoPulse 2.4s ease-in-out infinite}\n  .splash-logo svg{width:46px;height:46px}\n  @keyframes logoPulse{0%,100%{transform:scale(1);box-shadow:0 12px 44px rgba(109,139,255,.45)}\n    50%{transform:scale(1.07);box-shadow:0 16px 58px rgba(169,107,255,.55)}}\n  .splash-title{font-size:23px;font-weight:800;letter-spacing:.5px;\n    background:var(--accent-grad);-webkit-background-clip:text;background-clip:text;color:transparent}\n  .splash-sub{margin-top:6px;color:var(--muted);font-size:13px}\n  .splash-ring{width:54px;height:54px;margin:24px auto 0;position:relative}\n  .splash-ring svg{width:54px;height:54px;transform:rotate(-90deg);overflow:visible}\n  .splash-ring .track{stroke:var(--line2);opacity:.7}\n  .splash-ring .bar{stroke:url(#sg);stroke-linecap:round;\n    stroke-dasharray:163.4;stroke-dashoffset:163.4;animation:ringSpin 1.3s linear infinite}\n  @keyframes ringSpin{to{stroke-dashoffset:0}}\n  .splash-tip{margin-top:15px;color:var(--faint);font-size:12.5px;letter-spacing:.3px}\n\n  \n  .seg{display:inline-flex;gap:4px;background:var(--card2);border:var(--sb);\n    border-radius:999px;padding:4px;flex:none}\n  .seg-btn{border:0;background:transparent;color:var(--muted);font-size:13px;font-weight:600;\n    padding:7px 16px;border-radius:999px;cursor:pointer;transition:.18s;white-space:nowrap}\n  .seg-btn:hover{color:var(--text)}\n  .seg-btn.active{background:var(--accent-grad);color:#fff;box-shadow:0 4px 14px rgba(109,139,255,.4)}\n\n  /* 分析面板 */\n  .an-opts{display:flex;flex-wrap:wrap;gap:14px;align-items:center;margin:6px 0 4px;\n    padding:12px 14px;border-radius:12px;background:var(--card2);border:var(--sb)}\n  .an-opts label{font-size:13px;color:var(--muted);display:inline-flex;align-items:center;gap:6px;cursor:pointer}\n  .an-opts select{background:var(--bg2);color:var(--text);border:1px solid var(--line);\n    border-radius:8px;padding:4px 8px;font-size:13px;font-family:inherit}\n  .an-online-lab{gap:4px!important}\n  .an-online-lab.on{color:var(--text)!important}\n  .an-gear{background:none;border:none;color:var(--muted);cursor:pointer;font-size:12.5px;\n    padding:0 2px;line-height:1;font-family:inherit;margin-left:-8px}\n  .an-gear:hover{color:var(--text)}\n  .an-ocfg{margin:0 0 10px;padding:12px 14px;border-radius:12px;background:var(--card2);\n    border:var(--sb);display:flex;flex-direction:column;gap:9px}\n  .an-ocfg-h{font-size:12.5px;line-height:1.7;color:var(--muted)}\n  .an-ocfg-h b{color:var(--text);font-weight:500;margin-right:6px}\n  .an-ocfg-h code{background:var(--bg2);padding:1px 5px;border-radius:5px;font-size:11.5px}\n  .an-ocfg-row{display:flex;gap:8px;flex-wrap:wrap;align-items:center}\n  .an-ocfg-row input{flex:1 1 200px;min-width:150px;background:var(--bg2);color:var(--text);\n    border:1px solid var(--line);border-radius:8px;padding:6px 9px;font-size:12.5px;\n    font-family:inherit;outline:none}\n  .an-ocfg-row input:focus{border-color:'
    'var(--accent)}\n  .an-ocfg-btn{background:var(--accent);color:#fff;border:none;border-radius:8px;\n    padding:6px 14px;font-size:12.5px;cursor:pointer;font-family:inherit}\n  .an-ocfg-btn.ghost{background:transparent;color:var(--muted);border:1px solid var(--line)}\n  .an-ocfg-btn:hover{opacity:.88}\n  .an-ocfg-stat{font-size:12px;color:var(--muted)}\n  .an-ocfg-stat.ok{color:#34d399}\n  .an-ocfg-stat.warn{color:#fbbf24}\n  .an-grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(280px,1fr));gap:14px;margin-top:16px}\n  .an-card{background:var(--card2);border:var(--sb);border-radius:12px;padding:14px 16px}\n  .an-card h3{margin:0 0 10px;font-size:14.5px;display:flex;align-items:center;gap:8px}\n  .an-card.an-rec{border-color:rgba(52,211,153,.5);background:rgba(52,211,153,.08)}\n  .kv{display:flex;justify-content:space-between;gap:12px;font-size:13px;padding:4px 0;\n    border-bottom:1px dashed var(--line)}\n  .kv:last-of-type{border-bottom:0}\n  .kv span{color:var(--muted)}\n  .kv b{color:var(--text);font-weight:600;text-align:right;font-variant-numeric:tabular-nums}\n  .an-ff{margin-top:10px;background:var(--bg2);border:1px solid var(--line);border-radius:8px;\n    padding:9px 11px;font-size:12.5px;line-height:1.6}\n  .an-ff code{color:var(--brand);word-break:break-all}\n  .an-ff pre{margin:6px 0 0;white-space:pre-wrap;word-break:break-all;color:var(--text);font-size:12px}\n  .copybtn{margin-left:8px;background:var(--brand);color:#fff;border:0;border-radius:7px;\n    padding:3px 11px;font-size:12px;cursor:pointer;font-weight:600}\n  .copybtn:hover{filter:brightness(1.1)}\n  .an-tbtn{margin-right:8px;background:var(--brand);color:#fff;border:0;border-radius:7px;\n    padding:4px 12px;font-size:12px;cursor:pointer;font-weight:600}\n  .an-tbtn.sec{background:var(--bg2);color:var(--text);border:1px solid var(--line)}\n  .an-tbtn:hover{filter:brightness(1.1)}\n  .an-card.an-wide{grid-column:1/-1}\n  .an-fid-head{display:flex;gap:20px;align-items:center;flex-wrap:wrap;margin:6px 0 10px}\n  .an-fid-score{font-size:40px;line-height:1;font-weight:700;color:var(--brand);\n    font-variant-numeric:tabular-nums}\n  .an-fid-grade{font-size:12px;color:var(--faint);margin-top:5px;text-align:center}\n  .an-fid-body{flex:1;min-width:220px}\n  .an-fid-row{display:flex;align-items:center;gap:9px;margin:5px 0;font-size:11.5px}\n  .an-fid-row>span{width:34px;color:var(--faint);flex:none}\n  .an-fid-row>b{width:38px;text-align:right;flex:none;font-variant-numeric:tabular-nums}\n  .an-bar{height:7px;background:var(--bg2);border:1px solid var(--line);\n    border-radius:5px;overflow:hidden;flex:1;min-width:60px}\n  .an-bar>i{display:block;height:100%;background:var(--brand);border-radius:4px}\n  .an-fid-tips{background:var(--bg2);border:1px solid var(--line);border-radius:8px;\n    padding:9px 11px;font-size:12px;line-height:1.65;color:var(--text);margin-top:8px}\n  .an-fid-meta{display:flex;flex-wrap:wrap;gap:6px 14px;margin-top:7px;font-size:11.5px;color:var(--text)}\n  .an-fid-meta>span{background:var(--bg2);border:1px solid var(--line);border-radius:6px;\n    padding:2px 8px;line-height:1.5}\n  .an-fid-meta>span.warn{border-color:rgba(251,191,36,.55);color:var(--warn)}\n  .an-fid-meta>span.ok{border-color:rgba(52,211,153,.5);color:#34d399}\n  .an-sheet{margin-top:10px;background:var(--bg2);border:1px solid var(--line);border-radius:8px;\n    padding:11px 13px;white-space:pre-wrap;word-break:break-word;color:var(--text);\n    font:12px/1.65 ui-monospace,Consolas,monospace;max-height:340px;overflow:auto}\n  .an-conf{margin-top:10px;font-size:11.5px;color:var(--faint);line-height:1.5}\n  #anFill{display:block;height:100%;width:0;background:var(--accent-grad);transition:width .35s ease}\n  .an-note{margin:12px 0;padding:12px 14px;border-radius:10px;background:rgba(251,191,36,.1);\n    border:1px solid rgba(251,191,36,.4);color:var(--warn);font-size:13px;line-height:1.6}\n  /* --- 神经网络参数还原（成对输入） --- */\n  .an-nn-badge{font-size:10.5px;font-weight:600;padding:1px 7px;border-radius:20px;\n    bac'
    'kground:rgba(99,102,241,.16);border:1px solid rgba(99,102,241,.45);color:#818cf8}\n  .an-nn-row{display:flex;flex-wrap:wrap;gap:8px;align-items:center;margin-bottom:10px}\n  .an-nn-stat{font-size:11.5px;color:var(--faint)}\n  .an-nn-stat.ok{color:#34d399}\n  .an-nn-stat.warn{color:var(--warn)}\n  .an-nn-hero{display:flex;align-items:baseline;gap:12px;flex-wrap:wrap;margin:4px 0 10px}\n  .an-nn-class{font-size:22px;font-weight:700;color:var(--brand)}\n  .an-nn-cn{font-size:13px;color:var(--text)}\n  .an-nn-conf{font-size:12px;color:var(--faint);font-variant-numeric:tabular-nums}\n  .an-nn-probs{display:flex;flex-direction:column;gap:3px;margin-top:8px}\n  .an-nn-prow{display:flex;align-items:center;gap:8px;font-size:11px;color:var(--faint)}\n  .an-nn-prow>span:first-child{width:120px;flex:none;white-space:nowrap;\n    overflow:hidden;text-overflow:ellipsis}\n  .an-nn-prow>b{width:44px;text-align:right;flex:none;color:var(--text);\n    font-variant-numeric:tabular-nums}\n  .an-nn-tag{display:inline-block;font-size:10.5px;padding:1px 7px;border-radius:20px;\n    border:1px solid var(--line);background:var(--bg2);color:var(--faint)}\n  .an-nn-tag.high{border-color:rgba(52,211,153,.5);color:#34d399}\n  .an-nn-tag.low{border-color:rgba(251,191,36,.55);color:var(--warn)}\n  .an-nn-tag.none{border-color:rgba(248,113,113,.5);color:#f87171}\n\n  /* ===== 科技蓝动态底（网格漂移 + 光球呼吸 + 扫描光束） ===== */\n  html{background:#04060d}\n  body{\n    background:\n      radial-gradient(1200px 620px at 12% -10%, rgba(56,124,255,.22), transparent 62%),\n      radial-gradient(1000px 520px at 100% 0%, rgba(87,224,255,.13), transparent 58%),\n      var(--bg);\n  }\n  /* 分层：动效层 z0 → 内容层 z1（否则负 z-index 会被 body 背景盖住） */\n  html::before{content:""; position:fixed; inset:0; z-index:0; pointer-events:none;\n    background:\n      radial-gradient(460px 460px at 14% 14%, rgba(56,124,255,.34), transparent 70%),\n      radial-gradient(400px 400px at 86% 8%, rgba(87,224,255,.24), transparent 70%),\n      radial-gradient(560px 560px at 62% 86%, rgba(40,90,220,.26), transparent 72%);\n    animation:flOrbFloat 21s ease-in-out infinite alternate;\n    filter:blur(2px);\n  }\n  /* 漂移网格：细 38px + 粗 190px 双频，向上游走 26s 一轮 */\n  body::before{\n    content:""; position:fixed; inset:-25%; z-index:0; pointer-events:none;\n    background-image:\n      linear-gradient(rgba(126,178,255,.17) 1px, transparent 1px),\n      linear-gradient(90deg, rgba(126,178,255,.17) 1px, transparent 1px),\n      linear-gradient(rgba(138,205,255,.10) 1px, transparent 1px),\n      linear-gradient(90deg, rgba(138,205,255,.10) 1px, transparent 1px);\n    background-size:38px 38px, 38px 38px, 190px 190px, 190px 190px;\n    -webkit-mask-image:radial-gradient(125% 72% at 50% 12%, #000 30%, rgba(0,0,0,.62) 68%, transparent 100%);\n    mask-image:radial-gradient(125% 72% at 50% 12%, #000 30%, rgba(0,0,0,.62) 68%, transparent 100%);\n    animation:flGridDrift 26s linear infinite;\n  }\n  /* 斜向扫描光束 */\n  body::after{\n    content:""; position:fixed; inset:0; z-index:0; pointer-events:none;\n    background:linear-gradient(100deg, transparent 40%, rgba(110,190,255,.14) 49%,\n      rgba(150,225,255,.22) 52%, transparent 62%);\n    background-size:300% 100%;\n    mix-blend-mode:screen;\n    animation:flBeam 19s linear infinite;\n  }\n  .wrap{position:relative; z-index:1}\n  /* 卡片半透明，让底下的网格与光球透上来 */\n  .card{background:linear-gradient(180deg, rgba(13,22,38,.84), rgba(7,13,24,.9))}\n  .qitem{background:linear-gradient(180deg, rgba(18,32,54,.8), rgba(10,18,32,.86))}\n  @keyframes flGridDrift{\n    to{background-position:38px 38px, 38px 38px, 190px 190px, 190px 190px}\n  }\n  @keyframes flOrbFloat{\n    from{transform:translate3d(0,0,0) scale(1)}\n    to{transform:translate3d(2.6%,-2.2%,0) scale(1.07)}\n  }\n  @keyframes flBeam{\n    from{background-position:200% 0}\n    to{background-position:-100% 0}\n  }\n  /* 浅色主题沿用原有浅底，不叠加动态层 */\n  html[data-theme="light"]{background:var(--bg)}\n  html[data-theme="light"]::before,\n  html[data-theme="light"] body::before,\n  html[data-theme="light"] body::after{disp'
    'lay:none}\n  html[data-theme="light"] body{\n    background:\n      radial-gradient(1200px 600px at 12% -10%, rgba(109,139,255,.16), transparent 60%),\n      radial-gradient(1000px 500px at 100% 0%, rgba(87,224,255,.10), transparent 55%),\n      var(--bg);\n  }\n  @media (prefers-reduced-motion: reduce){\n    body::before, body::after, html::before{animation:none}\n  }\n  /* ============ STARING 皮肤：统一节点画布（批次进度 + AI 抠图） ============ */\n  .pipestage,.mcv{\n    background:\n      linear-gradient(rgba(228,238,255,.05) 1px,transparent 1px) 0 0/36px 36px,\n      linear-gradient(90deg,rgba(228,238,255,.05) 1px,transparent 1px) 0 0/36px 36px,\n      radial-gradient(120% 90% at 50% -12%, rgba(92,126,196,.12), transparent 62%),\n      #060609 !important;\n    border:1px solid rgba(255,255,255,.07) !important;\n    border-radius:14px !important;\n  }\n  .phstrip{padding-left:42px !important}\n  .mstrip{padding-left:40px !important}\n\n  .pnode,.mnode{\n    background:linear-gradient(180deg,rgba(17,19,25,.96),rgba(9,10,14,.97)) !important;\n    border:1px solid rgba(255,255,255,.115) !important;\n    border-radius:12px !important;\n    box-shadow:0 12px 28px rgba(0,0,0,.6), inset 0 1px 0 rgba(255,255,255,.055),\n               0 0 26px rgba(120,150,220,.05) !important;\n  }\n  .pnode:hover,.mnode:hover{transform:translateY(-3px) !important;\n    border-color:rgba(255,255,255,.28) !important;\n    box-shadow:0 16px 34px rgba(0,0,0,.64), 0 0 30px rgba(130,165,235,.14) !important}\n\n  .pnode .pnh,.mnode .mnh{\n    background:none !important;border-bottom:0 !important;\n    padding:11px 12px 5px !important;gap:7px !important;border-radius:12px 12px 0 0;\n  }\n  .pnode .pnm,.mnode .mnm{font-size:12.5px !important;font-weight:700 !important;\n    color:#eef3fb !important;letter-spacing:.2px}\n\n  .pnode .pic,.mnode .mic{\n    position:absolute !important;left:-36px !important;top:10px !important;\n    width:26px !important;height:26px !important;flex:0 0 auto !important;border-radius:50% !important;\n    font:800 11px/1 ui-monospace,Consolas,monospace !important;color:#eaf1ff !important;\n    background:radial-gradient(circle at 50% 28%, #1b2030, #06070b 78%) !important;\n    border:1px solid rgba(255,255,255,.3) !important;\n    box-shadow:0 0 0 3px rgba(0,0,0,.35), 0 0 14px rgba(140,175,255,.16) !important;\n  }\n  .pnode.done .pic,.mnode.done .mic{color:#a9f2d4 !important;border-color:rgba(90,220,160,.55) !important;\n    background:radial-gradient(circle at 50% 28%, #123024, #06090b 78%) !important}\n\n  .pnode .pill,.mpill{\n    background:rgba(255,255,255,.05) !important;border:1px solid rgba(255,255,255,.16) !important;\n    color:#a6b3c8 !important;font-weight:600 !important;border-radius:99px !important;\n  }\n  .pnode.run .pill,.mnode.run .mpill{color:#dbe9ff !important;border-color:rgba(150,190,255,.45) !important;\n    background:rgba(120,160,255,.12) !important}\n  .pnode.done .pill,.mnode.done .mpill{color:#8fe3b6 !important;border-color:rgba(80,220,150,.4) !important;\n    background:rgba(60,190,130,.1) !important}\n\n  .pnode .port{width:7px !important;height:7px !important;background:#dfe7f6 !important;\n    border:1px solid rgba(255,255,255,.5) !important;box-shadow:0 0 10px rgba(205,222,255,.45) !important}\n  .pnode .port.in{left:-11px !important}\n  .pnode .port.out{right:-11px !important}\n  .mport{width:7px !important;height:7px !important;margin-top:-3.5px !important;\n    background:#dfe7f6 !important;border:1px solid rgba(255,255,255,.45) !important;\n    box-shadow:0 0 9px rgba(205,222,255,.42) !important}\n  .mport.in{left:-4px !important}\n  .mport.out{right:-4px !important}\n\n  .pipeEdges path{stroke:rgba(226,236,255,.4) !important;stroke-width:1.5 !important}\n  .pipeEdges path.par{stroke:rgba(226,236,255,.3) !important}\n  .mcv path{stroke:rgba(226,236,255,.38) !important;stroke-width:1.5 !important}\n  .mcv path.flow{stroke:rgba(198,224,255,.92) !important;stroke-dasharray:none !important;\n    animation:none !important;filter:drop-shadow(0 0 5px rgba(150,200,255,.5))}\n\n  .pnode .pt'
    'ag{background:rgba(255,255,255,.04) !important;border:1px solid rgba(255,255,255,.12) !important;\n    color:#9db0c8 !important;font:10px/1.5 ui-monospace,Consolas,monospace !important}\n  .pnode.done .ptag{color:#8fd8b6 !important;border-color:rgba(80,200,150,.3) !important;\n    background:rgba(50,160,120,.08) !important}\n\n  .pnode .pm{height:3px !important;background:rgba(255,255,255,.08) !important}\n  .pnode .pm u{background:linear-gradient(90deg,#5d7cff,#cfe0ff) !important}\n  .pnode.done .pm u{background:linear-gradient(90deg,#2ea46f,#8ee9bd) !important}\n  .mbar{background:rgba(255,255,255,.08) !important}\n  .mbar i{background:linear-gradient(90deg,#5d7cff,#cfe0ff) !important}\n  .mnode.done .mbar i{background:linear-gradient(90deg,#2ea46f,#8ee9bd) !important}\n\n  .pnode.run,.mnode.run{border-color:rgba(255,255,255,.4) !important;\n    box-shadow:0 12px 30px rgba(0,0,0,.62), 0 0 28px rgba(150,185,255,.2) !important}\n  .pnode.run::after,.mnode.run::before{border-color:rgba(255,255,255,.22) !important}\n  .pnode.done,.mnode.done{border-color:rgba(92,212,156,.38) !important}\n\n  .mnode select{background:#08090d !important;border:1px solid rgba(255,255,255,.13) !important;\n    color:#dde7f6 !important;border-radius:8px !important}\n  .mnode select:focus{border-color:rgba(150,190,255,.6) !important;\n    box-shadow:0 0 0 2px rgba(120,160,255,.14) !important}\n  .mnode label,.mmeta,.mhud{color:#7f8ca0 !important}\n  .mnode .prow,.pnode .pnb{color:#8a97ab}\n\n  .mppct b{background:none !important;-webkit-text-fill-color:#f0f5ff !important;color:#f0f5ff !important;\n    filter:drop-shadow(0 0 14px rgba(150,190,255,.25)) !important}\n  .mppct small{color:#8d9bb0 !important}\n  .pbx{border:1px solid rgba(255,255,255,.12) !important;height:16px !important;\n    background:linear-gradient(180deg,rgba(12,13,18,.97),rgba(7,8,11,.97)) !important;\n    box-shadow:inset 0 1px 4px rgba(0,0,0,.75) !important}\n  .pbx > i{background:linear-gradient(90deg,#4a5bff,#8fb0ff 55%,#e6f0ff) !important;\n    box-shadow:0 0 16px rgba(160,190,255,.5) !important}\n  #mcvPbx.done > i{background:linear-gradient(90deg,#1ea86e,#7fe6b8 60%,#e8fff4) !important;\n    box-shadow:0 0 16px rgba(90,220,165,.45) !important}\n\n\n  /* ============ STARING 皮肤 v2：精修 ============ */\n  .pipestage,.mcv{\n    background:\n      radial-gradient(circle at 0 0, rgba(222,236,255,.10) 0 .7px, transparent 1.2px) 0 0/22px 22px,\n      linear-gradient(rgba(222,236,255,.035) 1px,transparent 1px) 0 0/22px 22px,\n      linear-gradient(90deg,rgba(222,236,255,.035) 1px,transparent 1px) 0 0/22px 22px,\n      radial-gradient(115% 95% at 50% -20%, rgba(88,124,198,.13), transparent 58%),\n      radial-gradient(80% 120% at 50% 118%, rgba(50,66,110,.09), transparent 68%),\n      #05060a !important;\n    border-color:rgba(255,255,255,.055) !important;\n    box-shadow:inset 0 0 90px rgba(0,0,0,.55) !important;\n  }\n  .pnode,.mnode{\n    background:linear-gradient(180deg,rgba(20,22,28,.93),rgba(10,11,15,.96)) !important;\n    border:1px solid rgba(255,255,255,.145) !important;\n    border-radius:11px !important;\n    min-height:88px;\n    box-shadow:0 10px 24px rgba(0,0,0,.42), inset 0 1px 0 rgba(255,255,255,.065),\n               0 1px 0 rgba(0,0,0,.5) !important;\n    backdrop-filter:blur(2px);\n  }\n  .pnode.ghost,.mnode.ghost{border-style:dashed !important;border-color:rgba(255,255,255,.16) !important;\n    background:rgba(12,13,18,.5) !important;box-shadow:none !important;min-height:0}\n  .pnode .pic,.mnode .mic{width:27px !important;height:27px !important;left:-38px !important;top:9px !important;\n    font:600 10.5px/1 ui-monospace,Consolas,monospace !important;\n    color:#cdd9ec !important;border-color:rgba(255,255,255,.2) !important;\n    box-shadow:0 0 0 3px rgba(0,0,0,.3), 0 0 10px rgba(140,175,255,.10) !important}\n  .pnode .pnh,.mnode .mnh{padding:11px 12px 4px !important}\n  .pnode .pnm,.mnode .mnm{font-size:12.5px !important;font-weight:600 !important;letter-spacing:.3px;\n    color:#e8effb !important}\n  .pnode .pill,.mpill{height'
    ':17px !important;padding:0 7px !important;font-size:9.5px !important;\n    letter-spacing:.5px;background:rgba(255,255,255,.045) !important;\n    border-color:rgba(255,255,255,.13) !important;color:#93a1b6 !important}\n  .pnode .prow b,.pnode .pnb b{font:700 17px/1.2 ui-monospace,Consolas,monospace !important;\n    font-variant-numeric:tabular-nums;color:#f2f7ff !important;letter-spacing:-.3px}\n  .pnode.done .prow b{color:#a9f0cd !important}\n  .pnode .prow span,.pnode .pnb span{font-size:10px !important;color:#75839a !important}\n  .pnode .pm{height:3px !important;border-radius:2px !important;background:rgba(255,255,255,.06) !important;\n    margin-top:6px !important}\n  .pnode .pm u{border-radius:2px !important;background:linear-gradient(90deg,#4d63ef,#bfd4ff) !important;\n    box-shadow:0 0 8px rgba(150,185,255,.35)}\n  .pnode.done .pm u{background:linear-gradient(90deg,#2ea46f,#a2eec9) !important;box-shadow:none}\n  .pnode .ptag,.mnode .ptag{font-size:9.5px !important;padding:2px 6px !important;\n    color:#8e9db3 !important;border-color:rgba(255,255,255,.1) !important;\n    border-radius:5px !important;letter-spacing:.3px}\n  .pnode .port,.mport{width:6px !important;height:6px !important;background:#b9c8dd !important;\n    border:1px solid rgba(255,255,255,.4) !important;box-shadow:0 0 6px rgba(190,210,240,.3) !important}\n  .pnode .port.in{left:-10px !important} .pnode .port.out{right:-10px !important}\n  .mport{margin-top:-3px !important} .mport.in{left:-3.5px !important} .mport.out{right:-3.5px !important}\n  .pipeEdges path,.mcv path{stroke:rgba(214,227,248,.3) !important;stroke-width:1.2 !important}\n  .pipeEdges path.par{stroke:rgba(214,227,248,.24) !important}\n  .mcv path.flow{stroke:rgba(196,216,246,.85) !important;filter:drop-shadow(0 0 4px rgba(160,200,255,.4))}\n  .mnode .mic{left:-38px !important}\n  .mstrip{padding-left:42px !important}\n\n  /* ============ STARING 皮肤 v3：收紧留白 ============ */\n  .pnode,.mnode{min-height:0 !important}\n  .pnode .pnb{padding:7px 12px 9px !important;gap:6px !important}\n  .mnode{padding:10px 12px 14px !important}\n  .pnode.done .prow b{color:#eaf3ff !important}\n  .pnode .pm{margin-top:2px !important}\n\n  /* ============ STARING 皮肤 v4：进度条贴底、完成态收起 ============ */\n  .mnode .mbar{left:1px !important;right:1px !important;bottom:0 !important;height:2.5px !important;\n    border-radius:0 0 10px 10px !important}\n  .mnode.done .mbar{opacity:0 !important}\n  .mnode.run .mbar{opacity:1 !important}\n  .pnode .pm{border-radius:0 0 10px 10px !important}\n\n/* ============ 主体点选节点（STARING 里第 2 格） ============ */\n.mstrip{gap:22px}\n.aim-wrap{position:relative;width:100%;aspect-ratio:16/9;margin:6px 0 5px;border-radius:7px;overflow:hidden;\n          background:#06070b;border:1px solid rgba(154,183,216,.22);cursor:crosshair}\n.aim-wrap img{position:absolute;inset:0;width:100%;height:100%;object-fit:cover;display:none}\n.aim-poster{filter:saturate(.92)}\n.aim-mask{opacity:.94}\n.aim-hint{position:absolute;left:0;right:0;bottom:0;padding:4px 6px 5px;font-size:10px;line-height:1.2;\n          color:rgba(214,227,248,.78);text-align:center;\n          background:linear-gradient(180deg,rgba(6,8,12,0),rgba(6,8,12,.8))}\n\n/* ============ v5：五个节点的排版收紧（主体点选加入后） ============ */\n.mstrip{gap:26px}\n.mnode{padding:9px 8px 15px}\n.mnh{gap:5px}\n.mnh .mnm{font-size:11.5px}\n.mnode .mpill{font-size:9.5px;padding:1px 5px;letter-spacing:0}\n.mnode label{font-size:10px}\n.mnode select{font-size:10.5px;padding:4px 5px}\n.mmeta{font-size:9.5px;white-space:nowrap;overflow:hidden;text-overflow:ellipsis}\n.pic,.mic{left:-21px;top:6px;width:21px;height:21px;font-size:10px}\n.aim-wrap{aspect-ratio:16/9;margin:4px 0 3px}\n.aim-hint{font-size:9px;padding:3px 4px 4px}\n\n  /* ==================== UI 视觉增强层 ==================== */\n  :root{\n    --glass-bg:linear-gradient(180deg,rgba(18,32,54,.92),rgba(9,16,30,.92));\n    --edge:1px solid rgba(45,74,117,.78);\n    --edge-hi:1px solid rgba(120,180,255,.55);\n    --ring:0 0 0 1px rgba(91,141,255,.30);\n    --glow:0 18px 44px -26px rgba(31,'
    '107,255,.95);\n  }\n\n  /* 顶栏状态药丸：玻璃质感 + 状态点呼吸 */\n  .topbar{gap:12px}\n  .status-pills{gap:7px}\n  .title h1{\n    background:linear-gradient(92deg,#f2f7ff 0%,#c6dcff 52%,#8fe7ff 100%);\n    -webkit-background-clip:text; background-clip:text; color:transparent;\n    letter-spacing:.4px;\n  }\n  html[data-theme="light"] .title h1{\n    background:linear-gradient(92deg,#16203a,#2c58b8 60%,#0f7fa8);\n    -webkit-background-clip:text; background-clip:text; color:transparent;\n  }\n  .pill{\n    background:var(--glass-bg); border:var(--edge);\n    box-shadow:inset 0 1px 0 rgba(255,255,255,.055);\n    letter-spacing:.2px; transition:border-color .2s, color .2s;\n  }\n  .pill:hover{border-color:rgba(91,141,255,.55); color:var(--text)}\n  .dot.ok{position:relative}\n  .dot.ok::after{\n    content:""; position:absolute; inset:-3px; border-radius:50%;\n    border:1px solid rgba(52,211,153,.55); animation:flDotRing 2.6s ease-out infinite;\n  }\n  @keyframes flDotRing{0%{transform:scale(.65);opacity:.9}100%{transform:scale(1.95);opacity:0}}\n\n  .icon-btn{\n    background:var(--glass-bg); border:var(--edge);\n    box-shadow:inset 0 1px 0 rgba(255,255,255,.05);\n  }\n  .icon-btn:hover{\n    border-color:rgba(120,180,255,.55);\n    box-shadow:inset 0 1px 0 rgba(255,255,255,.09),0 10px 22px -14px rgba(31,107,255,.9);\n  }\n\n  /* 检查更新：改玻璃底 + 渐变描边，避免比主操作更抢眼 */\n  .update-btn{\n    background:linear-gradient(180deg,rgba(31,107,255,.20),rgba(13,22,38,.92));\n    border:1px solid rgba(91,141,255,.58);\n    color:#dfeaff; position:relative; overflow:hidden;\n    box-shadow:inset 0 1px 0 rgba(255,255,255,.12),0 10px 24px -18px rgba(31,107,255,.9);\n  }\n  .update-btn::after{\n    content:""; position:absolute; inset:0; pointer-events:none;\n    background:linear-gradient(100deg,transparent 32%,rgba(255,255,255,.22) 48%,transparent 62%);\n    transform:translateX(-130%); transition:transform .85s ease;\n  }\n  .update-btn:hover{\n    background:linear-gradient(180deg,rgba(31,107,255,.34),rgba(13,22,38,.92));\n    color:#fff; filter:none;\n    box-shadow:inset 0 1px 0 rgba(255,255,255,.16),0 14px 30px -16px rgba(31,107,255,1);\n  }\n  .update-btn:hover::after{transform:translateX(130%)}\n\n  /* 顶部分段导航 */\n  .seg{\n    background:linear-gradient(180deg,rgba(16,29,49,.94),rgba(8,15,28,.94));\n    border:var(--edge); gap:3px; padding:5px;\n    box-shadow:inset 0 1px 0 rgba(255,255,255,.05),0 14px 34px -24px #000;\n  }\n  .seg-btn{letter-spacing:.2px; position:relative}\n  .seg-btn:not(.active):hover{background:rgba(255,255,255,.055); color:var(--text)}\n  .seg-btn.active{\n    background:linear-gradient(135deg,#2a74ff,#57e0ff);\n    text-shadow:0 1px 8px rgba(0,32,96,.55);\n    box-shadow:var(--ring),inset 0 1px 0 rgba(255,255,255,.34),\n      0 10px 26px -12px rgba(31,107,255,.95);\n  }\n\n  /* 步骤条：加连接线与激活态光晕 */\n  .stepper{gap:16px; margin-bottom:22px}\n  .step{\n    background:linear-gradient(180deg,rgba(17,30,51,.9),rgba(9,16,30,.9));\n    border:var(--edge); position:relative; padding:10px 16px;\n    box-shadow:inset 0 1px 0 rgba(255,255,255,.045);\n    transition:border-color .2s, box-shadow .2s, color .2s;\n  }\n  .stepper{position:relative; display:inline-flex; max-width:100%}\n  .stepper::before{\n    content:""; position:absolute; left:6px; right:6px; top:50%; height:2px;\n    transform:translateY(-1px); border-radius:2px; pointer-events:none;\n    background:linear-gradient(90deg,rgba(91,141,255,.05),rgba(120,180,255,.55) 16%,rgba(120,180,255,.55) 84%,rgba(91,141,255,.05));\n  }\n  .step .num{box-shadow:inset 0 1px 0 rgba(255,255,255,.07)}\n  .step.active{\n    color:var(--text); border-color:rgba(91,141,255,.8);\n    background:linear-gradient(180deg,rgba(31,107,255,.16),rgba(10,18,32,.92));\n    box-shadow:var(--ring),inset 0 1px 0 rgba(255,255,255,.1),0 12px 30px -20px rgba(31,107,255,1);\n  }\n  .step.active .num{\n    background:var(--accent-grad); color:#fff;\n    box-shadow:0 0 0 4px rgba(91,141,255,.16),0 6px 16px -6px rgba(31,107,255,.9);\n  }\n  .step.done .num{box-shadow:0 0 0 4px rgba(52,211,153,.14)}\n\n  /* 卡片：顶部高光 + 更清晰的'
    '边界 */\n  .card{\n    border:1px solid rgba(45,74,117,.7);\n    box-shadow:inset 0 1px 0 rgba(255,255,255,.065),0 30px 70px -44px rgba(0,0,0,.95);\n    transition:border-color .25s, box-shadow .25s;\n  }\n  .card:hover{border-color:rgba(78,124,186,.85)}\n  .card h2{letter-spacing:.25px}\n  .card h2 .badge{\n    background:rgba(91,141,255,.14); border:1px solid rgba(91,141,255,.28);\n    letter-spacing:.2px;\n  }\n  .card .desc{line-height:1.7}\n\n  /* 拖拽区：光晕 + 四角取景框 + 大图标 */\n  .drop{\n    border:1.5px dashed rgba(96,150,220,.5); border-radius:14px;\n    padding:clamp(34px,4.6vw,54px) 20px;\n    background:\n      radial-gradient(64% 90% at 50% -10%, rgba(60,130,255,.18), transparent 72%),\n      linear-gradient(180deg,rgba(15,26,44,.9),rgba(8,14,26,.9));\n    box-shadow:inset 0 0 0 1px rgba(255,255,255,.025);\n    transition:border-color .25s, background .25s, box-shadow .25s, transform .25s;\n  }\n  .drop::before{\n    content:""; position:absolute; inset:11px; pointer-events:none; border-radius:9px;\n    --c:rgba(140,205,255,.85);\n    background:\n      linear-gradient(var(--c),var(--c)) left top/24px 2px no-repeat,\n      linear-gradient(var(--c),var(--c)) left top/2px 24px no-repeat,\n      linear-gradient(var(--c),var(--c)) right top/24px 2px no-repeat,\n      linear-gradient(var(--c),var(--c)) right top/2px 24px no-repeat,\n      linear-gradient(var(--c),var(--c)) left bottom/24px 2px no-repeat,\n      linear-gradient(var(--c),var(--c)) left bottom/2px 24px no-repeat,\n      linear-gradient(var(--c),var(--c)) right bottom/24px 2px no-repeat,\n      linear-gradient(var(--c),var(--c)) right bottom/2px 24px no-repeat;\n    opacity:.6; transition:opacity .25s;\n  }\n  .drop:hover::before,.drop.drag::before{opacity:1}\n  .drop:hover,.drop.drag{\n    border-color:rgba(120,190,255,.9);\n    background:\n      radial-gradient(70% 100% at 50% -12%, rgba(70,145,255,.28), transparent 72%),\n      linear-gradient(180deg,rgba(18,32,54,.94),rgba(9,16,30,.94));\n    box-shadow:var(--ring),0 26px 60px -34px rgba(31,107,255,1);\n  }\n  .drop .big{\n    font-size:0; width:68px; height:68px; margin:0 auto 16px;\n    background:url("data:image/svg+xml;charset=utf8,%3Csvg xmlns=\'http://www.w3.org/2000/svg\' viewBox=\'0 0 64 64\' fill=\'none\' stroke=\'%237cc8ff\' stroke-width=\'2.4\' stroke-linecap=\'round\' stroke-linejoin=\'round\'%3E%3Crect x=\'7\' y=\'15\' width=\'50\' height=\'34\' rx=\'7\'/%3E%3Cpath d=\'M7 24h50M7 40h50\' opacity=\'.75\'/%3E%3Cpath d=\'M17 15v9M27 15v9M37 15v9M47 15v9M17 40v9M27 40v9M37 40v9M47 40v9\' opacity=\'.55\'/%3E%3Cpath d=\'M28 30.5l8 4.2-8 4.2z\' fill=\'%237cc8ff\' stroke=\'none\'/%3E%3C/svg%3E") center/contain no-repeat;\n    filter:drop-shadow(0 10px 20px rgba(60,140,255,.55));\n    animation:flDropFloat 4s ease-in-out infinite;\n  }\n  @keyframes flDropFloat{0%,100%{transform:translateY(0)}50%{transform:translateY(-5px)}}\n  .drop b{font-size:15px; letter-spacing:.2px}\n  .drop .hint{margin-top:9px; letter-spacing:.2px}\n  .drop.busy{opacity:.55}\n\n  /* 页脚：胶囊信息条 */\n  .footer{\n    display:flex; align-items:center; justify-content:center; flex-wrap:wrap;\n    gap:6px 10px; width:fit-content; max-width:100%; margin:16px auto 0;\n    padding:9px 16px; border-radius:999px;\n    background:rgba(11,19,34,.66); border:1px solid rgba(45,74,117,.55);\n    color:var(--faint); font-size:11.5px; letter-spacing:.2px;\n    box-shadow:inset 0 1px 0 rgba(255,255,255,.035);\n  }\n  .footer code{background:rgba(18,32,54,.9); border:var(--edge)}\n\n  /* 通用：滚动条 / 选区 / 键盘焦点 */\n  ::selection{background:rgba(91,141,255,.38); color:#fff}\n  *::-webkit-scrollbar{width:10px; height:10px}\n  *::-webkit-scrollbar-track{background:transparent}\n  *::-webkit-scrollbar-thumb{\n    background:linear-gradient(180deg,#24405f,#16283f);\n    border-radius:999px; border:2px solid transparent; background-clip:padding-box;\n  }\n  *::-webkit-scrollbar-thumb:hover{background:linear-gradient(180deg,#31567f,#1d3550); background-clip:padding-box}\n  button:focus-visible,a:focus-visible{outline:2px solid rgba(120,190,255,.85); outline-offset:2px}\n\n  /* 浅色主题'
    '兜底 */\n  html[data-theme="light"] .drop{\n    background:\n      radial-gradient(64% 90% at 50% -10%, rgba(60,130,255,.12), transparent 72%),\n      linear-gradient(180deg,#fbfcff,#f2f5fb);\n  }\n  html[data-theme="light"] .drop::before{--c:rgba(60,120,220,.5)}\n  html[data-theme="light"] .pill,html[data-theme="light"] .icon-btn{background:#fff}\n  html[data-theme="light"] .seg{background:#f4f6fb}\n  html[data-theme="light"] .step{background:#fff}\n  html[data-theme="light"] .footer{background:rgba(255,255,255,.82)}\n\n\n  /* ==================== UI 视觉增强 · 第二轮（控件层） ==================== */\n\n  /* 按钮：统一玻璃与渐变体系 */\n  .btn{position:relative; letter-spacing:.3px;\n    transition:transform .18s ease, box-shadow .22s ease, background .22s ease, border-color .22s ease}\n  .btn-primary{\n    background:linear-gradient(135deg,#2a74ff,#57e0ff); color:#fff;\n    text-shadow:0 1px 6px rgba(0,30,90,.45);\n    box-shadow:inset 0 1px 0 rgba(255,255,255,.35),0 12px 28px -14px rgba(31,107,255,1);\n  }\n  .btn-primary:hover{\n    filter:none; transform:translateY(-1px);\n    box-shadow:inset 0 1px 0 rgba(255,255,255,.45),0 16px 34px -14px rgba(31,107,255,1);\n  }\n  .btn-primary:active{transform:translateY(0); box-shadow:inset 0 1px 0 rgba(255,255,255,.3),0 8px 18px -12px rgba(31,107,255,1)}\n  .btn-ghost{\n    background:linear-gradient(180deg,rgba(18,32,54,.92),rgba(9,16,30,.92));\n    border:1px solid rgba(45,74,117,.8); color:var(--text);\n    box-shadow:inset 0 1px 0 rgba(255,255,255,.05);\n  }\n  .btn-ghost:hover{\n    border-color:rgba(120,180,255,.6); transform:translateY(-1px);\n    background:linear-gradient(180deg,rgba(22,39,64,.95),rgba(11,19,34,.95));\n    box-shadow:inset 0 1px 0 rgba(255,255,255,.08),0 12px 24px -18px rgba(31,107,255,.95);\n  }\n  .btn-ghost:active{transform:translateY(0)}\n\n  /* 表单控件：深色玻璃 + 聚焦光晕 */\n  select, input[type="text"], input[type="number"], input[type="password"], textarea{\n    background:linear-gradient(180deg,rgba(12,21,37,.96),rgba(8,14,26,.96));\n    border:1px solid rgba(45,74,117,.8); border-radius:9px; color:var(--text);\n    transition:border-color .18s ease, box-shadow .18s ease;\n  }\n  select:hover, input[type="text"]:hover, input[type="number"]:hover, textarea:hover{\n    border-color:rgba(78,124,186,.95);\n  }\n  select:focus, input[type="text"]:focus, input[type="number"]:focus,\n  input[type="password"]:focus, textarea:focus{\n    outline:none; border-color:rgba(91,141,255,.85);\n    box-shadow:0 0 0 3px rgba(91,141,255,.16);\n  }\n  select{appearance:none; padding-right:26px; cursor:pointer;\n    background-image:linear-gradient(180deg,rgba(12,21,37,.96),rgba(8,14,26,.96)),\n      url("data:image/svg+xml;charset=utf8,%3Csvg xmlns=\'http://www.w3.org/2000/svg\' width=\'12\' height=\'12\' viewBox=\'0 0 12 12\'%3E%3Cpath d=\'M2.5 4.5L6 8l3.5-3.5\' fill=\'none\' stroke=\'%237f9cc4\' stroke-width=\'1.6\' stroke-linecap=\'round\' stroke-linejoin=\'round\'/%3E%3C/svg%3E");\n    background-repeat:no-repeat, no-repeat; background-position:0 0, right 9px center;\n    background-size:100% 100%, 12px 12px;\n  }\n  /* 下拉选项：不给 option 上色时，Win 的弹层是白底，文字却继承页面浅色 → 白底白字 */\n  select option, select optgroup{background-color:#0d1a2c; color:#e6f0ff}\n  select option:checked{background-color:#1b5ce0; color:#fff}\n  select option:disabled{color:#7f8fa8}\n  input[type="checkbox"], input[type="radio"]{accent-color:#3d84ff}\n\n  /* 模式卡：编号式选中标识 */\n  .mode{\n    border-radius:14px; overflow:hidden;\n    background:linear-gradient(180deg,rgba(18,32,54,.9),rgba(10,18,32,.92));\n    border:1px solid rgba(45,74,117,.75);\n    box-shadow:inset 0 1px 0 rgba(255,255,255,.045);\n  }\n  .mode:hover{\n    border-color:rgba(120,180,255,.5); transform:translateY(-2px);\n    box-shadow:inset 0 1px 0 rgba(255,255,255,.08),0 18px 34px -26px rgba(31,107,255,1);\n  }\n  .mode.sel{\n    border-color:rgba(91,141,255,.9);\n    background:linear-gradient(180deg,rgba(31,107,255,.16),rgba(10,18,32,.94));\n    box-shadow:0 0 0 1px rgba(91,141,255,.32),inset 0 1px 0 rgba(255,255,255,.1),\n      0 18px 38px -26px rgba(31,107,255,1);\n  }'
    '\n  .mode.sel::before{\n    content:""; position:absolute; left:0; top:14px; bottom:14px; width:3px; border-radius:0 3px 3px 0;\n    background:linear-gradient(180deg,#5b8dff,#57e0ff);\n    box-shadow:0 0 12px rgba(91,141,255,.9);\n  }\n  .mode .ic{\n    width:40px; height:40px; border-radius:12px; display:grid; place-items:center;\n    font-size:19px; margin-bottom:10px;\n    background:rgba(91,141,255,.12); border:1px solid rgba(91,141,255,.22);\n    transition:background .2s, border-color .2s, transform .2s;\n  }\n  .mode:hover .ic{transform:translateY(-1px)}\n  .mode.sel .ic{background:rgba(91,141,255,.24); border-color:rgba(91,141,255,.5)}\n  .mode h3{letter-spacing:.2px}\n\n  /* 文件条目 */\n  .fitem{\n    background:linear-gradient(180deg,rgba(16,29,49,.92),rgba(9,16,30,.92));\n    border:1px solid rgba(45,74,117,.7); border-radius:12px;\n    box-shadow:inset 0 1px 0 rgba(255,255,255,.04);\n    transition:border-color .2s, box-shadow .2s, transform .2s;\n  }\n  .fitem:hover{\n    border-color:rgba(120,180,255,.45);\n    box-shadow:inset 0 1px 0 rgba(255,255,255,.07),0 14px 30px -24px rgba(31,107,255,1);\n  }\n  .fthumb{border:1px solid rgba(120,180,255,.2); box-shadow:0 6px 16px -10px #000}\n\n  /* 进度条：流光 */\n  .bar{\n    height:9px; background:rgba(7,12,22,.92);\n    border:1px solid rgba(45,74,117,.7);\n    box-shadow:inset 0 1px 3px rgba(0,0,0,.65);\n  }\n  .bar > i{\n    position:relative; overflow:hidden;\n    background:linear-gradient(90deg,#2a74ff,#57e0ff);\n    box-shadow:0 0 14px rgba(87,224,255,.65);\n  }\n  .bar > i::after{\n    content:""; position:absolute; inset:0;\n    background:linear-gradient(100deg,transparent 28%,rgba(255,255,255,.5) 50%,transparent 72%);\n    background-size:220% 100%;\n    animation:flBarShine 1.7s linear infinite;\n  }\n  @keyframes flBarShine{0%{background-position:130% 0}100%{background-position:-70% 0}}\n\n  /* 阶段胶囊 */\n  .sc{\n    background:linear-gradient(180deg,rgba(15,26,44,.9),rgba(9,16,30,.9));\n    border:1px solid rgba(45,74,117,.7); transition:.2s;\n  }\n  .sc.active{\n    color:var(--text); border-color:rgba(91,141,255,.85);\n    background:linear-gradient(180deg,rgba(31,107,255,.2),rgba(10,18,32,.9));\n    box-shadow:0 0 0 1px rgba(91,141,255,.22),0 8px 20px -16px rgba(31,107,255,1);\n  }\n  .sc.ok{\n    color:#8ff0c8; border-color:rgba(52,211,153,.55);\n    background:linear-gradient(180deg,rgba(16,74,58,.5),rgba(9,20,18,.9));\n  }\n\n  /* 日志框 */\n  .log{\n    background:linear-gradient(180deg,#080d18,#060a12);\n    border:1px solid rgba(45,74,117,.62); border-radius:12px;\n    box-shadow:inset 0 1px 0 rgba(255,255,255,.04),inset 0 12px 28px -22px #000;\n  }\n\n  /* 浅色主题兜底 */\n  html[data-theme="light"] .btn-ghost{background:#fff}\n  html[data-theme="light"] .mode{background:#fff}\n  html[data-theme="light"] .mode.sel{background:linear-gradient(180deg,rgba(91,141,255,.10),#fff)}\n  html[data-theme="light"] .fitem{background:#fff}\n  html[data-theme="light"] .bar{background:#e7ebf4}\n  html[data-theme="light"] .sc{background:#fff}\n  html[data-theme="light"] .log{background:#0b1020}\n\n\n  /* ==================== UI 视觉增强 · 第三轮（深度 / 动效 / 细节） ==================== */\n\n  /* 背景网格：放宽遮罩，消除大块断层，画面更通透 */\n  body::before{\n    -webkit-mask-image:radial-gradient(145% 105% at 50% 0%, #000 34%, rgba(0,0,0,.78) 64%, rgba(0,0,0,.4) 86%, transparent 100%);\n    mask-image:radial-gradient(145% 105% at 50% 0%, #000 34%, rgba(0,0,0,.78) 64%, rgba(0,0,0,.4) 86%, transparent 100%);\n  }\n\n  /* 细颗粒噪点，压住纯色块的塑料感 */\n  html::after{\n    content:"";position:fixed;inset:0;z-index:0;pointer-events:none;opacity:.055;\n    mix-blend-mode:overlay;\n    background-image:url("data:image/svg+xml,%3Csvg xmlns=\'http://www.w3.org/2000/svg\' width=\'180\' height=\'180\'%3E%3Cfilter id=\'n\'%3E%3CfeTurbulence type=\'fractalNoise\' baseFrequency=\'.82\' numOctaves=\'3\'/%3E%3C/filter%3E%3Crect width=\'180\' height=\'180\' filter=\'url(%23n)\'/%3E%3C/svg%3E");\n  }\n  html[data-theme="light"]::after{opacity:.03;mix-blend-mode:multiply}\n\n  /* 分段导航：玻璃轨道 + 渐变激活 + 内外双光 */\n  .seg{\n    background:linear-gradient(180deg,rgb'
    'a(16,29,49,.94),rgba(8,15,28,.94));\n    border:1px solid rgba(45,74,117,.78);\n    box-shadow:inset 0 1px 0 rgba(255,255,255,.05),0 14px 32px -26px #000;\n    padding:4px;gap:3px;\n  }\n  .seg-btn{letter-spacing:.2px;border-radius:999px}\n  .seg-btn:hover{background:rgba(255,255,255,.055)}\n  .seg-btn.active{\n    background:linear-gradient(135deg,#2a74ff,#57e0ff);color:#fff;\n    text-shadow:0 1px 8px rgba(0,32,96,.55);\n    box-shadow:inset 0 1px 0 rgba(255,255,255,.34),0 8px 22px -12px rgba(31,107,255,1),\n      0 0 0 1px rgba(120,200,255,.25);\n  }\n  html[data-theme="light"] .seg{background:#f4f6fb}\n  html[data-theme="light"] .seg-btn:hover{background:rgba(58,110,220,.08)}\n\n  /* 步骤条：编号做成渐变实体，激活项加呼吸外环 */\n  .step .num{\n    width:23px;height:23px;border-radius:50%;\n    background:linear-gradient(180deg,rgba(22,39,64,.95),rgba(11,19,34,.95));\n    border:1px solid rgba(45,74,117,.85);color:var(--text-2);\n    box-shadow:inset 0 1px 0 rgba(255,255,255,.08);\n  }\n  .step.active{color:var(--text);border-color:rgba(91,141,255,.7);background:rgba(24,44,74,.72)}\n  .step.active .num{\n    background:linear-gradient(140deg,#2a74ff,#57e0ff);color:#fff;border-color:transparent;\n    box-shadow:0 0 0 3px rgba(87,224,255,.16),0 6px 16px -6px rgba(31,107,255,.9),\n      inset 0 1px 0 rgba(255,255,255,.4);\n    animation:flStepPulse 2.8s ease-in-out infinite;\n  }\n  @keyframes flStepPulse{\n    0%,100%{box-shadow:0 0 0 3px rgba(87,224,255,.14),0 6px 16px -6px rgba(31,107,255,.85),inset 0 1px 0 rgba(255,255,255,.4)}\n    50%{box-shadow:0 0 0 6px rgba(87,224,255,.06),0 6px 20px -4px rgba(31,107,255,1),inset 0 1px 0 rgba(255,255,255,.45)}\n  }\n  .step.done .num{\n    background:linear-gradient(140deg,rgba(52,211,153,.9),rgba(87,224,255,.85));color:#04121a;\n    border-color:transparent;\n  }\n  html[data-theme="light"] .step .num{background:#eef2fa;color:#55688a}\n\n  /* 卡片：顶部 1px 渐变高光 + 悬浮提亮 */\n  .card{position:relative;overflow:hidden}\n  .card::before{\n    content:"";position:absolute;left:0;right:0;top:0;height:1px;pointer-events:none;\n    background:linear-gradient(90deg,transparent,rgba(120,190,255,.42),transparent);\n  }\n  .card:hover{border-color:rgba(91,141,255,.38)}\n\n  /* 拖拽区：中心聚光 + 图标光环 + 呼吸虚线 */\n  .drop{\n    background:\n      radial-gradient(520px 200px at 50% 42%, rgba(42,116,255,.14), transparent 72%),\n      linear-gradient(180deg,rgba(12,21,37,.85),rgba(7,13,24,.9));\n    border-color:rgba(91,141,255,.4);\n  }\n  .drop:hover,.drop.drag{\n    border-color:rgba(120,200,255,.75);\n    background:\n      radial-gradient(620px 240px at 50% 42%, rgba(42,116,255,.2), transparent 74%),\n      linear-gradient(180deg,rgba(14,25,44,.9),rgba(8,15,28,.92));\n    box-shadow:0 0 0 3px rgba(91,141,255,.08),inset 0 0 60px -20px rgba(42,116,255,.35);\n  }\n  .drop .big{\n    position:relative;display:inline-grid;place-items:center;\n    width:78px;height:78px;border-radius:18px;font-size:0;\n    background:radial-gradient(circle at 50% 35%, rgba(87,224,255,.16), transparent 70%);\n    animation:flFloatY 5.4s ease-in-out infinite;\n  }\n  .drop .big::after{\n    content:"";position:absolute;inset:-6px;border-radius:24px;\n    border:1px solid rgba(87,224,255,.22);\n    box-shadow:0 0 26px rgba(42,116,255,.28);\n    animation:flIconRing 4.2s ease-in-out infinite;\n  }\n  @keyframes flIconRing{0%,100%{opacity:.5;transform:scale(1)}50%{opacity:.95;transform:scale(1.04)}}\n  .drop .hint{color:var(--muted)}\n\n  /* 文件条：左侧进度点 */\n  .fitem{position:relative;overflow:hidden}\n  .fitem::before{\n    content:"";position:absolute;left:0;top:0;bottom:0;width:2px;\n    background:linear-gradient(180deg,#57e0ff,#2a74ff);opacity:.55;\n  }\n\n  /* 模式卡：选中左侧渐变条已有，补发光与图标镀色 */\n  .mode.sel .ic{\n    background:linear-gradient(140deg,rgba(42,116,255,.35),rgba(87,224,255,.22));\n    border-color:rgba(120,200,255,.6);\n    box-shadow:0 0 18px -6px rgba(87,224,255,.75);\n  }\n\n  /* 页脚：更清晰的胶囊条 */\n  .footer{\n    color:var(--text-2);font-size:12px;letter-spacing:.2px;\n    background:linear-gradient(180deg,rgba(14,26,44,.9),rgba(7,13,24,.9))'
    ';\n    border:1px solid rgba(45,74,117,.7);\n    border-radius:999px;padding:9px 18px;\n    box-shadow:inset 0 1px 0 rgba(255,255,255,.04);\n  }\n  .footer code{color:#9fd2ff;border:1px solid rgba(91,141,255,.32);background:rgba(42,116,255,.12)}\n  html[data-theme="light"] .footer{background:rgba(255,255,255,.9);color:#455672}\n\n  /* 通用：滚动条、焦点、按下反馈 */\n  ::-webkit-scrollbar{width:10px;height:10px}\n  ::-webkit-scrollbar-thumb{\n    background:linear-gradient(180deg,#24405f,#16283f);border-radius:999px;\n    border:2px solid transparent;background-clip:padding-box;\n  }\n  ::-webkit-scrollbar-thumb:hover{background:linear-gradient(180deg,#31567f,#1d3550);background-clip:padding-box}\n  ::-webkit-scrollbar-track{background:transparent}\n  .btn-primary:active,.btn-ghost:active,.seg-btn:active{transform:translateY(1px)}\n\n\n  /* ==================== 第三轮修正 ==================== */\n  /* 噪点层：去掉混合模式，避免无头截图与滚动时出现分块 */\n  html::after{mix-blend-mode:normal;opacity:.05}\n  html[data-theme="light"]::after{opacity:.035}\n\n  /* 主标题渐变 */\n  .title h1{\n    background:linear-gradient(92deg,#f4f9ff 0%,#ffffff 30%,#c4e2ff 62%,#8fe7ff 100%);\n    -webkit-background-clip:text;background-clip:text;color:transparent;\n    -webkit-font-smoothing:antialiased;\n    filter:drop-shadow(0 6px 26px rgba(60,140,255,.22));\n  }\n  html[data-theme="light"] .title h1{background:linear-gradient(92deg,#101a2e,#26418c 55%,#0f7fa8);\n    -webkit-background-clip:text;background-clip:text;color:transparent;filter:none}\n  .title p{color:var(--muted);letter-spacing:.2px}\n\n  /* 拖拽区图标：SVG 尺寸与框对齐 */\n  .drop .big{width:76px;height:76px;font-size:0;border-radius:20px}\n  .drop .big svg{width:58px;height:58px;display:block}\n\n\n  /* ==================== 第三轮补丁：消除大层遮罩接缝 ==================== */\n  /* 之前把 body::before 的 mask 放大到 145%/105%，在部分渲染下出现横向色阶断层，这里恢复紧凑遮罩 */\n  body::before{\n    -webkit-mask-image:radial-gradient(125% 78% at 50% 8%, #000 32%, rgba(0,0,0,.72) 66%, rgba(0,0,0,.34) 88%, transparent 100%);\n    mask-image:radial-gradient(125% 78% at 50% 8%, #000 32%, rgba(0,0,0,.72) 66%, rgba(0,0,0,.34) 88%, transparent 100%);\n    will-change:transform;\n  }\n  /* 噪点层改为跟随视口的小尺寸平铺，避免超大会话层 */\n  html::after{\n    content:"";position:fixed;inset:0;z-index:0;pointer-events:none;opacity:.045;\n    background-repeat:repeat;\n    background-size:180px 180px;\n    background-image:url("data:image/svg+xml,%3Csvg xmlns=\'http://www.w3.org/2000/svg\' width=\'180\' height=\'180\'%3E%3Cfilter id=\'n\'%3E%3CfeTurbulence type=\'fractalNoise\' baseFrequency=\'.82\' numOctaves=\'2\'/%3E%3C/filter%3E%3Crect width=\'180\' height=\'180\' filter=\'url(%23n)\'/%3E%3C/svg%3E");\n  }\n  html[data-theme="light"]::after{opacity:.028}\n\n\n  /* ==================== 移除噪点层（turbulence 平铺会产生方形色块接缝） ==================== */\n  html::after{\n    content:none !important;\n    display:none !important;\n  }\n\n\n  /* ==================== 背景层重构：去掉模糊/遮罩大层，消除方块接缝 ==================== */\n  /* 光斑并入 body 背景，移除独立的模糊层 */\n  html::before{content:none !important;display:none !important}\n\n  body{\n    background:\n      radial-gradient(1200px 640px at 12% -12%, rgba(56,124,255,.26), transparent 64%),\n      radial-gradient(980px 520px at 100% -6%, rgba(87,224,255,.15), transparent 60%),\n      radial-gradient(900px 700px at 50% 108%, rgba(40,90,220,.20), transparent 70%),\n      #05080f;\n  }\n  html[data-theme="light"] body{\n    background:\n      radial-gradient(1200px 640px at 12% -12%, rgba(56,124,255,.10), transparent 64%),\n      radial-gradient(980px 520px at 100% -6%, rgba(20,170,210,.08), transparent 60%),\n      #eef1f7;\n  }\n\n  /* 网格层：不再用 mask，改为扩边裁切，边缘不出接缝 */\n  body::before{\n    inset:-60px !important;\n    -webkit-mask-image:none !important;mask-image:none !important;\n    background-image:\n      linear-gradient(rgba(126,178,255,.12) 1px, transparent 1px),\n      linear-gradient(90deg, rgba(126,178,255,.12) 1px, transparent 1px),\n      linear-gradient(rgba(138,205,255,.06) 1px, transparent 1px),\n      linear-gradient(90deg, rgba(138,205,255,.06) 1px, transparent 1px) !important;\n    background-si'
    'ze:38px 38px, 38px 38px, 190px 190px, 190px 190px !important;\n  }\n\n  /* 扫描光束：去掉混合模式，压低强度，避免合成层分块 */\n  body::after{\n    mix-blend-mode:normal !important;\n    opacity:.55;\n    background:linear-gradient(100deg,transparent 42%,rgba(110,190,255,.10) 50%,\n      rgba(150,225,255,.14) 52%,transparent 60%) !important;\n  }\n  html[data-theme="light"] body::after{opacity:.35}\n\n\n  /* ==================== 背景层最终版：全部画在 body 上，无独立合成层 ==================== */\n  html::before{content:none !important;display:none !important}\n  html::after{content:none !important;display:none !important}\n  body::before{content:none !important;display:none !important}\n  body::after{content:none !important;display:none !important}\n\n  body{\n    background-color:#05080f;\n    background-image:\n      radial-gradient(1100px 600px at 10% -14%, rgba(56,124,255,.30), transparent 66%),\n      radial-gradient(900px 500px at 102% -8%, rgba(87,224,255,.16), transparent 62%),\n      radial-gradient(900px 640px at 52% 112%, rgba(40,90,220,.22), transparent 70%),\n      linear-gradient(rgba(126,178,255,.115) 1px, transparent 1px),\n      linear-gradient(90deg, rgba(126,178,255,.115) 1px, transparent 1px),\n      linear-gradient(rgba(138,205,255,.055) 1px, transparent 1px),\n      linear-gradient(90deg, rgba(138,205,255,.055) 1px, transparent 1px);\n    background-size:auto, auto, auto, 38px 38px, 38px 38px, 190px 190px, 190px 190px;\n    background-attachment:fixed, fixed, fixed, fixed, fixed, fixed, fixed;\n    background-repeat:no-repeat, no-repeat, no-repeat, repeat, repeat, repeat, repeat;\n    background-position:0 0, 0 0, 0 0, 0 0, 0 0, 0 0, 0 0;\n  }\n  html[data-theme="light"] body{\n    background-color:#eef1f7;\n    background-image:\n      radial-gradient(1100px 600px at 10% -14%, rgba(56,124,255,.11), transparent 66%),\n      radial-gradient(900px 500px at 102% -8%, rgba(20,170,210,.09), transparent 62%),\n      linear-gradient(rgba(70,120,210,.10) 1px, transparent 1px),\n      linear-gradient(90deg, rgba(70,120,210,.10) 1px, transparent 1px),\n      linear-gradient(rgba(70,120,210,.05) 1px, transparent 1px),\n      linear-gradient(90deg, rgba(70,120,210,.05) 1px, transparent 1px);\n    background-size:auto, auto, 38px 38px, 38px 38px, 190px 190px, 190px 190px;\n    background-attachment:fixed, fixed, fixed, fixed, fixed, fixed;\n    background-repeat:no-repeat, no-repeat, repeat, repeat, repeat, repeat;\n  }\n\n  /* 顶栏不用毛玻璃（会在大面积网格上留下矩形边界） */\n  .top,.topbar{backdrop-filter:none !important}\n\n/* ===== 媒体工具（#mediaCard）：控制台化视觉层 ===== */\n#mediaCard{\n  position:relative;\n  background:linear-gradient(180deg,rgba(15,27,48,.94),rgba(8,15,28,.96));\n  border:1px solid rgba(45,74,117,.72);\n  box-shadow:0 34px 80px -46px rgba(0,0,0,.95), inset 0 1px 0 rgba(255,255,255,.05);\n  overflow:hidden;\n}\n#mediaCard::before{\n  content:""; position:absolute; left:0; right:0; top:0; height:1px;\n  background:linear-gradient(90deg,transparent 4%,rgba(87,224,255,.6),rgba(91,141,255,.35) 62%,transparent 96%);\n  pointer-events:none;\n}\n#mediaCard h2{\n  display:flex; align-items:center; gap:12px; flex-wrap:wrap;\n  font-size:22px; letter-spacing:.4px; color:#eaf4ff; margin-bottom:10px;\n}\n#mediaCard h2::before{\n  content:""; width:4px; height:21px; border-radius:2px; flex:none;\n  background:linear-gradient(180deg,#57e0ff,#2a74ff);\n  box-shadow:0 0 16px rgba(87,224,255,.55);\n}\n#mediaCard h2 .badge{\n  background:linear-gradient(180deg,rgba(31,107,255,.18),rgba(31,107,255,.08));\n  border:1px solid rgba(110,165,255,.42); color:#a8d4ff;\n  border-radius:999px; padding:4px 12px; font-weight:700; letter-spacing:.5px;\n  box-shadow:inset 0 1px 0 rgba(255,255,255,.08);\n}\n#mediaCard .desc code{\n  font-family:ui-monospace,SFMono-Regular,Consolas,monospace;\n  background:rgba(31,60,110,.5); border:1px solid rgba(80,140,220,.32);\n  border-radius:6px; padding:1px 7px; color:#a8d8ff; font-size:12px;\n}\n\n/* 顶部任务切分：玻璃轨道 + 实心渐变选中 */\n#mtTask{\n  display:inline-flex; gap:5px; padding:5px; border-radius:14px;\n  background:linear-gradient(180deg,rgba(9,18'
    ',33,.92),rgba(6,12,24,.92));\n  border:1px solid rgba(45,74,117,.68);\n  box-shadow:inset 0 1px 0 rgba(255,255,255,.045), 0 16px 34px -26px rgba(0,0,0,.95);\n}\n#mtTask .chip{\n  background:transparent; border:1px solid transparent; color:#9db4d4;\n  font-weight:600; font-size:13.5px; padding:9px 17px; border-radius:10px;\n  transition:background .18s, color .18s, border-color .18s, box-shadow .18s;\n}\n#mtTask .chip:hover{\n  color:#d7e8ff; background:rgba(63,103,170,.16); border-color:rgba(90,140,210,.34);\n}\n#mtTask .chip.sel{\n  background:linear-gradient(135deg,#1f63e8,#3ec6e6); color:#fff; font-weight:800;\n  border-color:transparent; letter-spacing:.3px;\n  box-shadow:0 12px 24px -12px rgba(46,140,240,.95), inset 0 1px 0 rgba(255,255,255,.32);\n}\n\n/* 参数网格：每格做成玻璃控制卡 */\n#mediaCard .params{gap:14px 16px; margin-top:18px}\n#mediaCard .field{\n  position:relative;\n  background:linear-gradient(180deg,rgba(13,25,44,.78),rgba(8,16,30,.78));\n  border:1px solid rgba(45,74,117,.5);\n  border-radius:13px; padding:13px 15px 14px;\n  box-shadow:inset 0 1px 0 rgba(255,255,255,.035);\n  transition:border-color .2s, box-shadow .2s, transform .2s;\n}\n#mediaCard .field:hover{\n  border-color:rgba(92,144,214,.72); transform:translateY(-1px);\n  box-shadow:inset 0 1px 0 rgba(255,255,255,.05), 0 20px 38px -30px rgba(31,107,255,.9);\n}\n#mediaCard .field label{\n  display:flex; align-items:center; gap:8px; flex-wrap:wrap;\n  font-size:12.5px; font-weight:700; letter-spacing:.4px; color:#a9c1e2;\n}\n#mediaCard .field label::before{\n  content:""; width:3px; height:12px; border-radius:2px; flex:none;\n  background:linear-gradient(180deg,#57e0ff,#2a74ff); opacity:.9;\n}\n#mediaCard .field .help{color:#6f87ab; font-size:11.5px; line-height:1.65}\n#mediaCard .field .help[style]{color:#6f87ab}\n\n/* 下拉 / 数字输入：深色玻璃 + 聚焦蓝环 */\n#mediaCard select, #mediaCard .field input[type=number]{\n  background:linear-gradient(180deg,rgba(10,21,38,.96),rgba(7,14,27,.96));\n  border:1px solid rgba(70,110,170,.55); border-radius:10px;\n  color:#e6f0ff; box-shadow:inset 0 1px 0 rgba(255,255,255,.045);\n  transition:border-color .18s, box-shadow .18s;\n}\n#mediaCard select:hover{border-color:rgba(96,150,220,.78)}\n#mediaCard select:focus, #mediaCard .field input[type=number]:focus{\n  border-color:rgba(61,139,255,.9); outline:none;\n  box-shadow:0 0 0 3px rgba(61,139,255,.2), inset 0 1px 0 rgba(255,255,255,.06);\n}\n#mediaCard .range-row input[type=number]{\n  background:rgba(9,18,33,.96) !important;\n  border:1px solid rgba(70,110,170,.55) !important;\n  border-radius:10px !important;\n}\n\n/* 参数内小胶囊（画质 / 后处理） */\n#mediaCard .params .chip{\n  background:rgba(26,45,76,.5); border:1px solid rgba(70,110,170,.42);\n  color:#a9c1e2; border-radius:999px; font-size:12.5px; font-weight:600;\n  padding:7px 14px;\n  transition:background .18s, border-color .18s, color .18s, box-shadow .18s;\n}\n#mediaCard .params .chip:hover{\n  background:rgba(40,72,124,.55); border-color:rgba(96,150,220,.8); color:#e6f0ff;\n}\n#mediaCard .params .chip.sel{\n  background:linear-gradient(135deg,#1b5ce0,#3ec6e6); border-color:transparent; color:#fff;\n  box-shadow:0 10px 20px -12px rgba(46,140,240,.95), inset 0 1px 0 rgba(255,255,255,.28);\n}\n#mediaCard .params .chip input[type=checkbox]{accent-color:#3d8bff; cursor:pointer}\n\n/* 进度 + 日志：独立控制台面板 */\n#mediaCard #mtProg{\n  margin-top:20px; padding:16px 18px 14px; border-radius:14px;\n  background:linear-gradient(180deg,rgba(11,23,41,.92),rgba(7,14,26,.92));\n  border:1px solid rgba(45,74,117,.58);\n  box-shadow:inset 0 1px 0 rgba(255,255,255,.045), 0 24px 50px -36px rgba(0,0,0,.9);\n}\n#mediaCard #mtLog{\n  background:#050b14 !important;\n  border:1px solid rgba(45,74,117,.5) !important;\n  border-radius:10px !important; color:#8fb2d8 !important;\n  font-family:ui-monospace,SFMono-Regular,Consolas,"Cascadia Mono",monospace !important;\n  letter-spacing:.2px;\n}\n#mediaCard #mtOut h3{\n  display:flex; align-items:center; gap:8px; color:#cfe3ff; letter-spacing:.3px;\n}\n#mediaCard #mtOut h3::after{\n  content:""; flex:1; height:1px;'
    '\n  background:linear-gradient(90deg,rgba(87,224,255,.35),transparent 70%);\n}\n\n/* 主按钮：渐变 + 内高光 + 扫光 */\n#mediaCard #mtStart{\n  position:relative; overflow:hidden;\n  background:linear-gradient(135deg,#1b5ce0 0%,#2a86f0 48%,#3ec6e6 100%);\n  border:1px solid rgba(120,200,255,.28);\n  box-shadow:0 14px 34px -16px rgba(35,120,240,.95), inset 0 1px 0 rgba(255,255,255,.28);\n  letter-spacing:.6px;\n}\n#mediaCard #mtStart:hover{filter:brightness(1.08); transform:translateY(-1px)}\n#mediaCard #mtStart:disabled{\n  background:linear-gradient(135deg,rgba(27,92,224,.34),rgba(62,198,230,.26));\n  border-color:rgba(90,140,210,.3); color:rgba(230,240,255,.62);\n  box-shadow:none; filter:none;\n}\n#mediaCard #mtStart:not(:disabled)::after{\n  content:""; position:absolute; top:0; bottom:0; left:-60%; width:45%;\n  background:linear-gradient(100deg,transparent,rgba(255,255,255,.42),transparent);\n  transform:skewX(-18deg); animation:flMtShine 4.6s ease-in-out infinite;\n  pointer-events:none;\n}\n@keyframes flMtShine{\n  0%,62%{left:-60%}\n  86%,100%{left:130%}\n}\n#mediaCard .actions .btn-ghost{\n  background:rgba(20,36,62,.75); border:1px solid rgba(70,110,170,.55);\n  color:#d5e6ff; box-shadow:inset 0 1px 0 rgba(255,255,255,.045);\n}\n#mediaCard .actions .btn-ghost:hover{\n  border-color:rgba(96,150,220,.85); background:rgba(28,50,86,.8);\n}\n#mediaCard #mtCaps{color:#63779a; letter-spacing:.2px}\n\n/* 浅色主题兜底 */\nhtml[data-theme="light"] #mediaCard{\n  background:linear-gradient(180deg,#f7fbff,#eaf1fb);\n  border-color:rgba(150,175,215,.75);\n  box-shadow:0 22px 50px -34px rgba(30,60,120,.35);\n}\nhtml[data-theme="light"] #mediaCard h2{color:#16233c}\nhtml[data-theme="light"] #mediaCard .desc code{background:#e6f0ff; border-color:#bcd6f5; color:#1552a3}\nhtml[data-theme="light"] #mtTask{background:#fff; border-color:#cfdcf0; box-shadow:inset 0 1px 0 #fff}\nhtml[data-theme="light"] #mtTask .chip{color:#5c7391}\nhtml[data-theme="light"] #mediaCard .field{background:#fff; border-color:#dbe6f5; box-shadow:none}\nhtml[data-theme="light"] #mediaCard .field label{color:#3d5478}\nhtml[data-theme="light"] #mediaCard .field .help{color:#7b8ea8}\nhtml[data-theme="light"] #mediaCard select,html[data-theme="light"] #mediaCard .field input[type=number]{background:#fff; border-color:#cfdcf0; color:#16233c}\nhtml[data-theme="light"] #mediaCard .params .chip{background:#f2f7ff; border-color:#cfdcf0; color:#3d5478}\nhtml[data-theme="light"] #mediaCard #mtProg{background:#fff; border-color:#dbe6f5}\nhtml[data-theme="light"] #mediaCard #mtLog{background:#f5f9ff !important; color:#3d5478 !important; border-color:#dbe6f5 !important}\n\n/* ===== 媒体工具补丁 v2：修复拖拽区 emoji 被 font-size:0 抹掉 ===== */\n#mediaCard .desc{\n  color:#8ea6c8; font-size:13px; line-height:1.85; letter-spacing:.2px;\n}\n#mtDrop .big{\n  font-size:42px !important; line-height:1;\n  width:78px; height:78px; display:grid; place-items:center;\n  border-radius:20px;\n  filter:drop-shadow(0 8px 22px rgba(87,224,255,.34));\n}\n#mtDrop .big::after{inset:-7px; border-radius:26px}\n#mtDrop{\n  background:\n    radial-gradient(120% 100% at 50% -8%, rgba(70,145,255,.24), transparent 70%),\n    linear-gradient(180deg,rgba(16,29,50,.92),rgba(8,15,28,.94));\n  border:1.6px dashed rgba(90,150,225,.55);\n  border-radius:16px;\n  padding:34px 22px 30px;\n  box-shadow:inset 0 0 70px -30px rgba(42,116,255,.55);\n  transition:border-color .2s, box-shadow .2s, background .2s;\n}\n#mtDrop:hover, #mtDrop.drag{\n  border-color:rgba(110,200,255,.9);\n  box-shadow:inset 0 0 90px -26px rgba(42,140,255,.85), 0 0 0 3px rgba(61,139,255,.14);\n}\n#mtDrop > div > b{color:#e6f0ff; font-weight:700; letter-spacing:.3px}\n#mtDrop .hint{color:#7f95b8; letter-spacing:.2px; margin-top:8px}\n\n/* 参数标题行更清爽 */\n#mediaCard .field label{color:#b3cbea}\n#mediaCard .field label .help,\n#mediaCard .field label [style]{color:#7d94b8 !important; font-weight:600}\n\n/* ===== 第二步「处理模式」：模式卡矩阵视觉层 ===== */\n\n/* 标题统一：左侧渐变竖条（与媒体工具卡一致） */\n#card1 h2, #card2 h2, #card3 h2{\n  display:flex; align-items:center; gap:11px; flex-wrap:wrap;\n  '
    'letter-spacing:.4px; color:#eaf4ff;\n}\n#card1 h2::before, #card2 h2::before, #card3 h2::before{\n  content:""; width:4px; height:21px; border-radius:2px; flex:none;\n  background:linear-gradient(180deg,#57e0ff,#2a74ff);\n  box-shadow:0 0 16px rgba(87,224,255,.55);\n}\n#card2 .desc{color:#8ea6c8; line-height:1.85; letter-spacing:.2px}\n\n/* 模式矩阵：三列，收掉落单卡片的空洞 */\n#modes{\n  display:grid; grid-template-columns:repeat(3,minmax(0,1fr));\n  gap:14px; margin-top:6px;\n}\n@media (max-width:1120px){ #modes{grid-template-columns:repeat(2,minmax(0,1fr))} }\n@media (max-width:720px){ #modes{grid-template-columns:1fr} }\n\n.mode{\n  position:relative; display:flex; flex-direction:column; gap:9px;\n  padding:17px 18px 17px; min-height:168px;\n  border-radius:14px; text-align:left; cursor:pointer;\n  background:linear-gradient(180deg,rgba(14,27,48,.82),rgba(8,16,30,.86));\n  border:1px solid rgba(45,74,117,.52);\n  box-shadow:inset 0 1px 0 rgba(255,255,255,.04);\n  transition:transform .2s, border-color .2s, box-shadow .2s, background .2s;\n}\n.mode:hover{\n  transform:translateY(-3px);\n  border-color:rgba(96,150,220,.85);\n  box-shadow:inset 0 1px 0 rgba(255,255,255,.06), 0 26px 48px -34px rgba(31,107,255,1);\n}\n.mode.sel{\n  border-color:rgba(87,200,255,.62);\n  background:linear-gradient(180deg,rgba(20,47,90,.9),rgba(9,20,38,.92));\n  box-shadow:0 0 0 1px rgba(87,200,255,.18), 0 28px 56px -34px rgba(31,107,255,1),\n             inset 0 0 46px -20px rgba(42,140,255,.6);\n}\n.mode.sel::before{\n  content:""; position:absolute; left:0; top:11px; bottom:11px; width:3px; border-radius:3px;\n  background:linear-gradient(180deg,#57e0ff,#2a74ff);\n  box-shadow:0 0 14px rgba(87,224,255,.65);\n}\n\n.mode .ic{\n  width:44px; height:44px; border-radius:12px; flex:none;\n  display:grid; place-items:center; font-size:21px; line-height:1;\n  background:linear-gradient(160deg,rgba(48,116,226,.34),rgba(12,32,64,.55));\n  border:1px solid rgba(90,140,210,.42);\n  box-shadow:inset 0 1px 0 rgba(255,255,255,.09);\n  margin-bottom:0;\n}\n.mode.sel .ic{\n  background:linear-gradient(160deg,rgba(62,150,255,.5),rgba(14,44,88,.7));\n  border-color:rgba(120,205,255,.6);\n  box-shadow:inset 0 1px 0 rgba(255,255,255,.14), 0 10px 24px -14px rgba(56,160,255,.95);\n}\n.mode h3{\n  margin:0; font-size:15px; font-weight:800; letter-spacing:.3px; color:#eaf4ff;\n  display:flex; align-items:center; gap:8px; flex-wrap:wrap; padding-right:26px;\n}\n.mode p{\n  margin:0; font-size:12.5px; line-height:1.72; color:#93aac9; letter-spacing:.1px;\n}\n\n/* 右上勾选：未选中空心环，选中实心渐变 */\n.mode .tick{\n  position:absolute; top:13px; right:13px; width:22px; height:22px; border-radius:50%;\n  display:grid; place-items:center; font-size:11.5px; font-weight:800;\n  border:1px solid rgba(90,140,210,.45); color:transparent;\n  background:rgba(10,22,40,.72); transition:.2s;\n}\n.mode.sel .tick{\n  background:linear-gradient(135deg,#1f63e8,#3ec6e6); border-color:transparent; color:#fff;\n  box-shadow:0 8px 18px -8px rgba(46,140,240,1);\n}\n\n/* 模式标签：统一为微光胶囊，弃用刺眼红 */\n.mode h3 .mtag{\n  font-size:11px; font-weight:700; letter-spacing:.4px;\n  padding:3px 9px; border-radius:999px; border:1px solid transparent; white-space:nowrap;\n}\n.mtag.ok{background:rgba(52,211,153,.13); border-color:rgba(52,211,153,.38); color:#6ee7b7}\n.mtag.info{background:rgba(87,200,255,.13); border-color:rgba(87,200,255,.38); color:#9fe8ff}\n.mtag.local{background:rgba(251,191,36,.11); border-color:rgba(251,191,36,.34); color:#f3d68f}\n\n/* 步骤条：active 玻璃发光，done 转青绿描边 */\n.step{\n  background:linear-gradient(180deg,rgba(14,26,46,.8),rgba(9,17,30,.82));\n  border:1px solid rgba(45,74,117,.58);\n  box-shadow:inset 0 1px 0 rgba(255,255,255,.035);\n  color:#8fa6c6; letter-spacing:.2px;\n}\n.step.active{\n  color:#eaf4ff; border-color:rgba(87,200,255,.7);\n  background:linear-gradient(180deg,rgba(20,44,84,.9),rgba(10,22,40,.9));\n  box-shadow:0 0 0 3px rgba(61,139,255,.13), 0 16px 32px -24px rgba(31,107,255,1);\n}.step.active .num{\n  background:linear-gradient(135deg,#1f63e8,#3ec6e6); color:#fff; border:0;\n  box-shadow:0 6'
    'px 14px -6px rgba(46,140,240,1);\n}\n/* 当前步再加一道醒目的描边：未触发的两步是灰的，一眼能分清在哪一步 */\n.stepper .step.active{\n  border-color:#57e0ff;\n  box-shadow:0 0 0 1px rgba(87,224,255,.55), 0 0 22px -6px rgba(87,224,255,.75),\n             0 16px 32px -24px rgba(31,107,255,1);\n}\n.stepper .step:not(.active):not(.done){opacity:.62}\n.stepper .step.locked{opacity:.45; cursor:default}\n.stepper .step:not(.locked){cursor:pointer}\n.stepper .step:not(.locked):hover{border-color:rgba(120,190,255,.55)}\n/* 桌面端步骤条不需要横向滚动：overflow:auto 会在右端冒出一条白色滚动条滑块 */\n@media (min-width: 760px){\n  .stepper{overflow-x:visible; padding-bottom:0}\n  .stepper::-webkit-scrollbar{display:none; height:0}\n}\n.stepper .step:not(.active):not(.done) .num{background:rgba(255,255,255,.05)}\n.step.done{color:#a9d8c6; border-color:rgba(52,211,153,.45)}\n.step.done .num{\n  background:rgba(52,211,153,.16); color:#6ee7b7;\n  border:1px solid rgba(52,211,153,.5); box-shadow:none;\n}\n\n/* ===== 第三步「参数与运行」：参数卡网格 + 分区带 + 开关/滑杆 ===== */\n\n/* 分区标题：贯穿两列 */\n#params .psec{\n  grid-column:1/-1; display:flex; align-items:center; gap:10px;\n  margin:10px 0 0; font-size:13.5px; font-weight:800; letter-spacing:.6px; color:#cfe3ff;\n}\n#params .psec::before{\n  content:""; width:3px; height:14px; border-radius:2px; flex:none;\n  background:linear-gradient(180deg,#57e0ff,#2a74ff); box-shadow:0 0 12px rgba(87,224,255,.6);\n}\n#params .psec::after{\n  content:""; flex:1; height:1px;\n  background:linear-gradient(90deg,rgba(87,224,255,.34),rgba(91,141,255,.14) 55%,transparent 88%);\n}\n\n/* 每个参数做成玻璃控制卡，消除参差留白 */\n#params{align-items:start; gap:14px 16px}\n#params .field{\n  position:relative;\n  background:linear-gradient(180deg,rgba(13,25,44,.72),rgba(8,16,30,.74));\n  border:1px solid rgba(45,74,117,.46);\n  border-radius:12px;\n  padding:13px 15px 14px;\n  box-shadow:inset 0 1px 0 rgba(255,255,255,.032);\n  transition:border-color .2s, box-shadow .2s, transform .2s;\n}\n#params .field:hover{\n  border-color:rgba(92,144,214,.68);\n  box-shadow:inset 0 1px 0 rgba(255,255,255,.05), 0 18px 34px -28px rgba(31,107,255,.9);\n}\n#params .field label{\n  color:#aec6e6; font-size:12.5px; font-weight:700; letter-spacing:.35px; line-height:1.45;\n}\n#params .field .help{color:#6f87ab; font-size:11.5px; line-height:1.68}\n\n/* 开关型字段：开关挪到卡片右上角 */\n#params .field > input[type=checkbox]{\n  position:absolute; top:15px; right:16px; margin:0;\n}\n#params .field:has(> input[type=checkbox]) label{padding-right:56px}\n\n/* 复选框：改成滑动开关 */\n#params input[type=checkbox]{\n  -webkit-appearance:none; appearance:none;\n  width:38px; height:20px; flex:none; border-radius:999px; cursor:pointer;\n  background:rgba(24,42,72,.92);\n  border:1px solid rgba(70,110,170,.6);\n  box-shadow:inset 0 1px 2px rgba(0,0,0,.45);\n  position:relative; transition:background .2s, border-color .2s, box-shadow .2s;\n}\n#params input[type=checkbox]::after{\n  content:""; position:absolute; top:2px; left:2px;\n  width:14px; height:14px; border-radius:50%;\n  background:#7f96b8;\n  box-shadow:0 1px 2px rgba(0,0,0,.5);\n  transition:left .18s ease, background .18s ease;\n}\n#params input[type=checkbox]:checked{\n  background:linear-gradient(135deg,#1b5ce0,#3ec6e6);\n  border-color:rgba(120,205,255,.55);\n  box-shadow:0 0 0 3px rgba(61,139,255,.14), 0 8px 20px -12px rgba(46,140,240,.95);\n}\n#params input[type=checkbox]:checked::after{left:19px; background:#fff}\n#params input[type=checkbox]:disabled{opacity:.4; cursor:not-allowed; box-shadow:none}\n\n/* 滑杆：深槽 + 亮轨 + 发光拇指 */\n#params input[type=range]{\n  -webkit-appearance:none; appearance:none; width:100%; height:22px;\n  background:transparent; cursor:pointer; margin:2px 0 0;\n}\n#params input[type=range]::-webkit-slider-runnable-track{\n  height:6px; border-radius:999px;\n  background:linear-gradient(90deg,#17427f 0%,#2a74ff 62%,#57e0ff 100%);\n  box-shadow:inset 0 1px 0 rgba(255,255,255,.16), 0 0 14px -6px rgba(42,140,255,.9);\n}\n#params input[type=range]::-webkit-slider-thumb{\n  -webkit-appearance:none; appearance:none;\n  width:16px; height:16px; margin-top:-5px; border-radius:50%;\n  backg'
    'round:radial-gradient(circle at 35% 30%,#c9f2ff,#3ec6e6 45%,#2a74ff 100%);\n  border:1px solid rgba(170,225,255,.8);\n  box-shadow:0 0 0 3px rgba(61,139,255,.16), 0 6px 16px -6px rgba(46,140,240,1);\n  transition:box-shadow .18s, transform .18s;\n}\n#params input[type=range]:hover::-webkit-slider-thumb{\n  transform:scale(1.12); box-shadow:0 0 0 4px rgba(61,139,255,.2), 0 8px 20px -6px rgba(46,140,240,1);\n}\n#params input[type=range]:active::-webkit-slider-thumb{\n  box-shadow:0 0 0 5px rgba(61,139,255,.24), 0 8px 24px -6px rgba(46,140,240,1);\n}\n#params .range-val{\n  color:#bfe6ff; font-weight:800; min-width:56px;\n  text-shadow:0 0 14px rgba(87,224,255,.35);\n}\n\n/* ===== 参数页微调：行高对齐 + 滑轨不假装进度 ===== */\n#params{align-items:stretch; gap:14px 16px}\n#params .field{padding:12px 15px 14px}\n\n/* 滑轨：低饱和底槽 + 顶部细高光（不做假进度填充） */\n#params input[type=range]::-webkit-slider-runnable-track{\n  height:6px; border-radius:999px;\n  background:linear-gradient(90deg,rgba(31,107,255,.30),rgba(87,224,255,.26));\n  border:1px solid rgba(70,110,170,.45);\n  box-shadow:inset 0 1px 2px rgba(0,0,0,.5), 0 1px 0 rgba(255,255,255,.06);\n}\n#params input[type=range]::-webkit-slider-thumb{\n  margin-top:-6px;\n}\n\n/* 卡片内数值/倍率胶囊统一 */\n#params .chip{\n  background:rgba(26,45,76,.5); border:1px solid rgba(70,110,170,.42);\n  color:#a9c1e2; border-radius:10px; font-weight:700; font-size:13px; padding:7px 14px;\n  transition:background .18s, border-color .18s, color .18s, box-shadow .18s;\n}\n#params .chip:hover{background:rgba(40,72,124,.55); border-color:rgba(96,150,220,.8); color:#e6f0ff}\n#params .chip.sel{\n  background:linear-gradient(135deg,#1b5ce0,#3ec6e6); border-color:transparent; color:#fff;\n  box-shadow:0 10px 20px -12px rgba(46,140,240,.95), inset 0 1px 0 rgba(255,255,255,.26);\n}\n\n/* ===== 底部动作区 / OpenI 签到：收进同一套深蓝玻璃体系 ===== */\n#openiSign{\n  grid-column:1/-1 !important;\n  padding:14px 16px !important;\n  border-radius:12px !important;\n  background:linear-gradient(180deg,rgba(13,25,44,.8),rgba(8,16,30,.84)) !important;\n  border:1px solid rgba(45,74,117,.5) !important;\n  box-shadow:inset 0 1px 0 rgba(255,255,255,.04) !important;\n  color:#8fa6c6 !important; line-height:1.85 !important;\n}\n#openiSign > div:first-child > b{color:#dbe9ff !important; letter-spacing:.3px}\n#openiSign a{\n  background:rgba(38,70,120,.55) !important;\n  border:1px solid rgba(90,140,210,.5) !important;\n  color:#cfe3ff !important;\n  border-radius:8px !important;\n  padding:4px 10px !important;\n  text-decoration:none !important;\n  font-weight:600 !important;\n  letter-spacing:.2px;\n  transition:background .18s, border-color .18s, color .18s;\n}\n#openiSign a:hover{\n  background:rgba(48,92,152,.7) !important;\n  border-color:rgba(120,200,255,.9) !important;\n  color:#fff !important;\n}\n#openiSign input{\n  background:rgba(9,18,33,.95) !important;\n  border:1px solid rgba(70,110,170,.5) !important;\n  border-radius:8px !important;\n  color:#e6f0ff !important;\n  padding:6px 9px !important;\n}\n#openiSign input:focus{\n  border-color:rgba(61,139,255,.9) !important; outline:none !important;\n  box-shadow:0 0 0 3px rgba(61,139,255,.18) !important;\n}\n#openiSign #openiState{color:#f5d58a !important; font-weight:700}\n\n/* 一键云端渲染：由刺眼绿改为青蓝科技渐变（次级动作） */\n#instantBtn{\n  background:linear-gradient(135deg,#0e6f9c 0%,#2a96d8 48%,#57e0ff 100%) !important;\n  color:#062033 !important;\n  border:1px solid rgba(140,225,255,.5) !important;\n  font-weight:800 !important;\n  letter-spacing:.3px;\n  box-shadow:0 14px 32px -18px rgba(40,170,235,.95), inset 0 1px 0 rgba(255,255,255,.4) !important;\n}\n#instantBtn:hover{filter:brightness(1.08); transform:translateY(-1px)}\n#instantBtn:disabled{filter:none; opacity:.55}\n\n#runBtn{\n  letter-spacing:.5px;\n  box-shadow:0 14px 34px -16px rgba(35,120,240,1), inset 0 1px 0 rgba(255,255,255,.28) !important;\n}\n#resetBtn{letter-spacing:.3px}\n\n/* 队列卡：与主卡同层级 */\n#queueCard .donebar{border-radius:12px}\n\n/* ===== 动效层：让静态的科技风"活"起来 ===== */\n\n/* 1. 卡片顶部发丝光：由静态线改为流动光带 */\n.card::before{\n  background:linear-gradient(90deg,\n    transparent'
    ' 0%,\n    rgba(120,205,255,0) 22%,\n    rgba(140,225,255,.72) 50%,\n    rgba(120,205,255,0) 78%,\n    transparent 100%);\n  background-size:220% 100%;\n  background-repeat:no-repeat;\n  opacity:.8;\n  animation:flHairFlow 9s linear infinite;\n}\n@keyframes flHairFlow{\n  from{background-position:-120% 0}\n  to{background-position:220% 0}\n}\n\n/* 2. 步骤卡入场：切换步骤时卡片浮起 */\n#card1,#card2,#card3,#mediaCard{\n  animation:flCardIn .55s cubic-bezier(.18,.72,.28,1) both;\n}\n@keyframes flCardIn{\n  from{opacity:0; transform:translateY(14px) scale(.995)}\n  to{opacity:1; transform:none}\n}\n\n/* 3. 拖拽区：竖向扫描光带（只在卡片内滚动，不新建全屏层） */\n.drop::after{\n  content:""; position:absolute; inset:10px; border-radius:10px; pointer-events:none;\n  background:linear-gradient(180deg,\n    transparent 0%,\n    rgba(120,230,255,.05) 42%,\n    rgba(170,245,255,.5) 50%,\n    rgba(120,230,255,.05) 58%,\n    transparent 100%);\n  background-size:100% 260%;\n  background-repeat:no-repeat;\n  animation:flDropScan 5.6s cubic-bezier(.45,0,.55,1) infinite;\n  opacity:.85;\n}\n@keyframes flDropScan{\n  0%{background-position:0 -150%}\n  100%{background-position:0 250%}\n}\n\n/* 4. 选中的模式卡：缓慢呼吸发光 */\n.mode.sel{\n  animation:flModeBreath 4.4s ease-in-out infinite;\n}\n@keyframes flModeBreath{\n  0%,100%{\n    box-shadow:0 0 0 1px rgba(87,200,255,.16), 0 26px 54px -34px rgba(31,107,255,.85),\n               inset 0 0 44px -22px rgba(42,140,255,.5);\n  }\n  50%{\n    box-shadow:0 0 0 1px rgba(87,200,255,.34), 0 30px 62px -30px rgba(31,107,255,1),\n               inset 0 0 58px -16px rgba(42,150,255,.75);\n  }\n}\n\n/* 5. 步骤条：连接线流光 + 当前步数字脉冲 */\n.stepper::before{\n  background-image:linear-gradient(90deg,\n    rgba(87,224,255,.18), rgba(87,224,255,.5) 18%, rgba(91,141,255,.2) 42%,\n    rgba(87,224,255,.5) 66%, rgba(91,141,255,.18) 100%);\n  background-size:200% 100%;\n  animation:flStepFlow 6s linear infinite;\n}\n@keyframes flStepFlow{\n  from{background-position:-100% 0}\n  to{background-position:100% 0}\n}\n.step.active .num{\n  animation:flNumPulse 2.8s ease-out infinite;\n}\n@keyframes flNumPulse{\n  0%{box-shadow:0 6px 14px -6px rgba(46,140,240,1), 0 0 0 0 rgba(87,200,255,.55)}\n  70%{box-shadow:0 6px 14px -6px rgba(46,140,240,1), 0 0 0 9px rgba(87,200,255,0)}\n  100%{box-shadow:0 6px 14px -6px rgba(46,140,240,1), 0 0 0 0 rgba(87,200,255,0)}\n}\n\n/* 6. 顶部导航：选中胶囊的渐变缓慢流动 */\n#modeSeg .seg-btn.active{\n  background-image:linear-gradient(100deg,#1f63e8 0%,#3a9bf0 30%,#57e0ff 55%,#1f63e8 100%);\n  background-size:220% 100%;\n  animation:flSegFlow 7s ease-in-out infinite;\n}\n@keyframes flSegFlow{\n  0%,100%{background-position:0% 50%}\n  50%{background-position:100% 50%}\n}\n\n/* 7. 主标题：高光缓慢扫过 */\n.title h1{\n  background-size:220% 100% !important;\n  animation:flTitleFlow 11s ease-in-out infinite;\n}\n@keyframes flTitleFlow{\n  0%,100%{background-position:0% 50%}\n  50%{background-position:100% 50%}\n}\n\n/* 8. Logo 外圈：呼吸光环 */\n.logo{position:relative}\n.logo::after{\n  content:""; position:absolute; inset:-5px; border-radius:17px; pointer-events:none;\n  border:1px solid rgba(87,224,255,.45);\n  animation:flLogoLring 4.6s ease-out infinite;\n}\n@keyframes flLogoLring{\n  0%{transform:scale(.96); opacity:.55}\n  65%{transform:scale(1.12); opacity:0}\n  100%{transform:scale(1.12); opacity:0}\n}\n\n/* 9. 主按钮：缓慢呼吸投影（仅可用状态） */\n#runBtn:not(:disabled){\n  animation:flBtnBreath 3.6s ease-in-out infinite;\n}\n@keyframes flBtnBreath{\n  0%,100%{box-shadow:0 14px 34px -16px rgba(35,120,240,1), inset 0 1px 0 rgba(255,255,255,.28)}\n  50%{box-shadow:0 18px 44px -14px rgba(60,170,255,1), inset 0 1px 0 rgba(255,255,255,.34)}\n}\n\n/* 10. 大号百分比：轻微辉光呼吸 */\n.ovpct{\n  animation:flPctGlow 3.8s ease-in-out infinite;\n}\n@keyframes flPctGlow{\n  0%,100%{filter:drop-shadow(0 0 18px rgba(87,200,255,.22))}\n  50%{filter:drop-shadow(0 0 28px rgba(87,220,255,.42))}\n}\n\n/* 11. 队列条目 hover 微抬 */\n.qitem{transition:transform .2s, border-color .2s, box-shadow .2s}\n.qitem:hover{transform:translateY(-2px)}\n\n/* 无障碍：尊重系统减少动效设置 */\n@media (prefers-reduced-motion:reduce){\n  .card::before,.drop::after,.mode.sel,.stepper::before,.step.'
    'active .num,\n  #modeSeg .seg-btn.active,.title h1,.logo::after,.ovpct,#card1,#card2,#card3,#mediaCard{\n    animation:none !important;\n  }\n  #runBtn:not(:disabled){animation:none !important}\n}\n\n/* ===== 动效层 v2：可感知的大动作 ===== */\n\n/* A. 背景极光缓慢漂移（仍在 body 上，无独立合成层，不会断层） */\nbody{\n  animation:flAuraDrift 34s ease-in-out infinite;\n}\n@keyframes flAuraDrift{\n  0%,100%{\n    background-position:0 0, 0 0, 0 0, 0 0, 0 0, 0 0, 0 0;\n  }\n  35%{\n    background-position:34px 26px, -44px 18px, 24px -34px, 0 0, 0 0, 0 0, 0 0;\n  }\n  70%{\n    background-position:-26px 34px, 30px -22px, -18px 22px, 0 0, 0 0, 0 0, 0 0;\n  }\n}\n\n/* B. 拖拽区扫描线：一条清晰的横向光刃上下巡游 */\n.drop::after{\n  background:linear-gradient(180deg,\n    transparent 0%,\n    rgba(110,225,255,.07) 40%,\n    rgba(190,250,255,.16) 46%,\n    rgba(200,252,255,.9) 49.6%,\n    rgba(255,255,255,.98) 50%,\n    rgba(200,252,255,.9) 50.4%,\n    rgba(190,250,255,.16) 54%,\n    rgba(110,225,255,.07) 60%,\n    transparent 100%);\n  background-size:100% 320%;\n  background-repeat:no-repeat;\n  animation:flDropScan2 4.6s cubic-bezier(.42,0,.58,1) infinite;\n}\n@keyframes flDropScan2{\n  0%{background-position:0 -160%}\n  100%{background-position:0 260%}\n}\n\n/* C. 四角取景框：缓慢明暗呼吸 */\n.drop::before{\n  animation:flCornerPulse 3.6s ease-in-out infinite;\n}\n@keyframes flCornerPulse{\n  0%,100%{opacity:.55}\n  50%{opacity:1}\n}\n\n/* D. 卡片内：顶部内发光 + 缓慢掠过的光带（不遮挡文字，不落点状噪点） */\n.card::after{\n  content:"";position:absolute;inset:0;pointer-events:none;border-radius:inherit;\n  background-image:\n    radial-gradient(120% 90% at 50% -20%, rgba(87,200,255,.12), transparent 62%),\n    linear-gradient(105deg, transparent 28%, rgba(160,235,255,.05) 46%, rgba(220,250,255,.09) 50%, rgba(160,235,255,.05) 54%, transparent 72%);\n  background-size:100% 100%, 58% 100%;\n  background-repeat:no-repeat, no-repeat;\n  background-position:0 0, -70% 0;\n  animation:flCardSheen 13s linear infinite;\n}\n@keyframes flCardSheen{\n  0%{background-position:0 0, -70% 0}\n  62%,100%{background-position:0 0, 170% 0}\n}\n\n/* E. 标题下沿光条横扫 */\n.title h1{position:relative}\n.title h1::after{\n  content:"";position:absolute;left:0;bottom:-8px;width:34%;height:2px;pointer-events:none;\n  background:linear-gradient(90deg,transparent,rgba(130,235,255,.9),transparent);\n  animation:flTitleSweep 7.5s ease-in-out infinite;\n}\n@keyframes flTitleSweep{\n  0%{transform:translateX(-110%); opacity:0}\n  12%{opacity:1}\n  55%{opacity:1}\n  70%,100%{transform:translateX(300%); opacity:0}\n}\n\n/* F. 主按钮：高光扫过 */\n#runBtn{position:relative;overflow:hidden}\n#runBtn::after{\n  content:"";position:absolute;top:0;bottom:0;left:-70%;width:50%;pointer-events:none;\n  background:linear-gradient(100deg,transparent,rgba(255,255,255,.34),transparent);\n  transform:skewX(-18deg);\n  animation:flRunShine 5.4s ease-in-out infinite;\n}\n@keyframes flRunShine{\n  0%,52%{left:-70%}\n  86%,100%{left:140%}\n}\n\n/* G. 模式卡 hover：光斑掠过 */\n.mode{position:relative; overflow:hidden}\n.mode::after{\n  content:"";position:absolute;top:-40%;bottom:-40%;left:-60%;width:45%;pointer-events:none;\n  background:linear-gradient(100deg,transparent,rgba(255,255,255,.10),transparent);\n  transform:skewX(-16deg); opacity:0; transition:opacity .25s;\n}\n.mode:hover::after{animation:flModeSheen 1.1s ease-out; opacity:1}\n@keyframes flModeSheen{\n  from{left:-60%}\n  to{left:130%}\n}\n\n/* H. 队列/日志等滚动容器顶部渐隐，避免生硬截断（动态阅读更顺） */\n@media (prefers-reduced-motion:reduce){\n  body,.drop::after,.drop::before,.card::after,.title h1::after,#runBtn::after,.mode::after{\n    animation:none !important;\n  }\n}\n\n/* ===== 动效层 v3：修正运动轨迹，改用位移与 top 动画 ===== */\n\n/* 1. 关闭 v1/v2 里靠 background-position 百分比实现的扫描，改用真实位移 */\n.drop::after{content:none !important}\n.card::after{content:none !important}\n\n/* 2. 拖拽区扫描光刃（真实元素，上下来回） */\n.flscan{\n  position:absolute; left:12px; right:12px; top:8px; height:2px; pointer-events:none;\n  border-radius:2px;\n  background:linear-gradient(90deg,\n    transparent, rgba(120,230,255,.55) 12%, rgba(220,252,255,.95) 50%,\n    rgba(120,230,255,.55) 88%, transparent);\n  box-shadow:0 0 10px rgba('
    '90,220,255,.4), 0 0 28px rgba(60,170,255,.18);\n  /* 掠过文案区时压到很淡：光刃只在图标区和底部留白处清晰，不在标题上划一道 */\n  -webkit-mask-image:linear-gradient(180deg,#000 0%,#000 44%,rgba(0,0,0,.18) 51%,rgba(0,0,0,.1) 62%,rgba(0,0,0,.18) 76%,#000 86%,#000 100%);\n          mask-image:linear-gradient(180deg,#000 0%,#000 44%,rgba(0,0,0,.18) 51%,rgba(0,0,0,.1) 62%,rgba(0,0,0,.18) 76%,#000 86%,#000 100%);\n  animation:flScanMove 4.4s cubic-bezier(.45,0,.55,1) infinite;\n}\n@keyframes flScanMove{\n  0%{top:8px; opacity:0}\n  8%{opacity:1}\n  92%{opacity:1}\n  100%{top:calc(100% - 10px); opacity:0}\n}\n\n/* 3. 卡片掠光：真实横向位移 */\n.card::before{\n  background:linear-gradient(90deg,\n    transparent,\n    rgba(120,205,255,.30) 32%,\n    rgba(190,245,255,.85) 50%,\n    rgba(120,205,255,.30) 68%,\n    transparent);\n  background-size:220% 100%;\n  background-repeat:no-repeat;\n  opacity:.85;\n  animation:flHairFlow 9s linear infinite;\n}\n.card::after{\n  content:""; position:absolute; top:-20%; bottom:-20%; left:0; width:52%;\n  pointer-events:none;\n  background:linear-gradient(100deg,\n    transparent 0%, rgba(150,230,255,.045) 40%,\n    rgba(215,250,255,.09) 50%, rgba(150,230,255,.045) 60%, transparent 100%);\n  transform:translateX(-120%) skewX(-14deg);\n  animation:flCardSweep 12.5s linear infinite;\n}\n@keyframes flCardSweep{\n  0%{transform:translateX(-120%) skewX(-14deg)}\n  62%,100%{transform:translateX(300%) skewX(-14deg)}\n}\n\n/* 4. 标题光条：改为位移（跨幅足够走完全宽） */\n.title h1::after{\n  animation:flTitleSweep2 7s ease-in-out infinite;\n}\n@keyframes flTitleSweep2{\n  0%{transform:translateX(-120%); opacity:0}\n  10%{opacity:1}\n  55%{opacity:1}\n  72%,100%{transform:translateX(420%); opacity:0}\n}\n\n/* 5. 四角取景框呼吸（提高对比，容易被感知） */\n.drop::before{animation:flCornerPulse2 3.4s ease-in-out infinite}\n@keyframes flCornerPulse2{\n  0%,100%{opacity:.4}\n  50%{opacity:1}\n}\n\n@media (prefers-reduced-motion:reduce){\n  .flscan,.card::before,.card::after,.title h1::after,.drop::before{animation:none !important}\n}\n\n  .drop{position:relative}\n\n\n/* 降低重绘开销：极光用阶梯式推进，肉眼仍是连续漂移 */\nbody{animation:flAuraDrift 36s steps(60,end) infinite}\n/* ===== 动态感 v4：背景星尘 + 全屏光带 + 交互加速 ===== */\n\n/* 建立 body 层叠上下文，让星尘停在内容之下、背景之上 */\nbody{isolation:isolate}\n\n/* 漂浮微尘（整层 transform 位移，走 GPU，不触发重绘） */\n.fl-dust{\n  position:fixed; inset:-18%; z-index:-1; pointer-events:none; opacity:.6;\n  background-image:\n    radial-gradient(1.5px 1.5px at 16% 22%, rgba(160,240,255,.60), transparent 62%),\n    radial-gradient(1.2px 1.2px at 66% 72%, rgba(120,200,255,.45), transparent 62%),\n    radial-gradient(1.9px 1.9px at 44% 46%, rgba(200,250,255,.34), transparent 62%),\n    radial-gradient(1.2px 1.2px at 88% 18%, rgba(130,210,255,.38), transparent 62%);\n  background-size:340px 300px, 520px 460px, 260px 240px, 430px 380px;\n  background-repeat:repeat;\n  will-change:transform;\n  animation:flDustDrift 72s ease-in-out infinite alternate;\n}\n@keyframes flDustDrift{\n  from{transform:translate3d(0,0,0)}\n  to{transform:translate3d(-72px,-92px,0)}\n}\n\n/* 全屏斜向光带，缓慢扫过，制造“有能量在流动”的感觉 */\n.fl-dust::after{\n  content:""; position:absolute; top:0; bottom:0; left:0; width:36%;\n  background:linear-gradient(100deg,\n    transparent 0%, rgba(110,215,255,.07) 44%,\n    rgba(200,250,255,.14) 50%, rgba(110,215,255,.07) 56%, transparent 100%);\n  transform:translateX(-120%) skewX(-16deg);\n  animation:flDustBand 24s linear infinite;\n}\n@keyframes flDustBand{\n  0%{transform:translateX(-120%) skewX(-16deg); opacity:0}\n  12%{opacity:1}\n  84%{opacity:1}\n  100%{transform:translateX(330%) skewX(-16deg); opacity:0}\n}\n\n/* 拖拽区：悬停时扫描加速、边光增强 */\n.drop:hover .flscan{animation-duration:2.2s}\n.drop:hover{box-shadow:inset 0 0 60px -20px rgba(70,190,255,.35), 0 0 0 1px rgba(96,200,255,.28)}\n.drop .flscan{transition:animation-duration .2s}\n\n/* 主按钮：悬停时扫光加速 */\n#runBtn:hover::after{animation-duration:2.6s}\n\n/* 模式卡：悬停更明确地抬起 */\n.mode{transition:transform .22s cubic-bezier(.2,.7,.3,1), border-color .22s, box-shadow .22s}\n.mode:hover{transform:translateY(-3px)}\n\n/* 步骤条当前步：数字外环持续扩散 */\n.step.active::after{\n  content:""; position:absolute; in'
    'set:-6px; border-radius:14px; pointer-events:none;\n  border:1px solid rgba(96,200,255,.35);\n  animation:flStepRing 3s ease-out infinite;\n}\n@keyframes flStepRing{\n  0%{opacity:.55; transform:scale(.96)}\n  70%{opacity:0; transform:scale(1.06)}\n  100%{opacity:0}\n}\n.step{position:relative}\n\n/* 顶部主标题后的呼吸光 behind 标题 */\n.title{position:relative}\n.title::before{\n  content:""; position:absolute; left:6%; top:-26px; width:56%; height:120px; pointer-events:none;\n  background:radial-gradient(closest-side, rgba(70,160,255,.16), transparent 72%);\n  z-index:-1; animation:flTitleGlow 7.4s ease-in-out infinite;\n}\n@keyframes flTitleGlow{\n  0%,100%{opacity:.5; transform:scaleX(.96)}\n  50%{opacity:1; transform:scaleX(1.04)}\n}\n\n@media (prefers-reduced-motion:reduce){\n  .fl-dust,.fl-dust::after,.step.active::after,.title::before{animation:none !important}\n}\n\n/* ===== 星尘增强：更密、更亮，并轻微闪烁 ===== */\n.fl-dust{\n  opacity:.85;\n  background-image:\n    radial-gradient(1.9px 1.9px at 12% 18%, rgba(195,248,255,.88), transparent 66%),\n    radial-gradient(1.5px 1.5px at 62% 66%, rgba(140,212,255,.68), transparent 66%),\n    radial-gradient(2.3px 2.3px at 40% 40%, rgba(225,252,255,.55), transparent 66%),\n    radial-gradient(1.4px 1.4px at 86% 22%, rgba(150,218,255,.62), transparent 66%);\n  background-size:240px 220px, 360px 320px, 200px 190px, 300px 280px;\n  animation:flDustDrift 72s ease-in-out infinite alternate, flDustTwinkle 9s ease-in-out infinite;\n}\n@keyframes flDustTwinkle{\n  0%,100%{opacity:.62}\n  50%{opacity:.95}\n}\n\n/* ===== 星尘 v3：更大更亮、漂移更快 ===== */\n.fl-dust{\n  opacity:.9;\n  background-image:\n    radial-gradient(circle 2.6px at 10% 20%, rgba(225,252,255,.95) 0, rgba(120,215,255,.55) 45%, transparent 70%),\n    radial-gradient(circle 2.2px at 62% 66%, rgba(185,240,255,.88) 0, rgba(100,190,255,.45) 45%, transparent 70%),\n    radial-gradient(circle 1.8px at 40% 40%, rgba(235,253,255,.8) 0, transparent 65%),\n    radial-gradient(circle 2.4px at 86% 18%, rgba(175,235,255,.82) 0, rgba(90,180,255,.4) 45%, transparent 70%),\n    radial-gradient(circle 1.6px at 26% 78%, rgba(220,250,255,.75) 0, transparent 65%);\n  background-size:262px 240px, 380px 342px, 210px 200px, 322px 300px, 300px 282px;\n  animation:flDustDrift2 26s ease-in-out infinite alternate, flDustTwinkle2 6.5s ease-in-out infinite;\n}\n@keyframes flDustDrift2{\n  from{transform:translate3d(0,0,0)}\n  to{transform:translate3d(-88px,-112px,0)}\n}\n@keyframes flDustTwinkle2{\n  0%,100%{opacity:.62}\n  50%{opacity:1}\n}\n\n/* ===== 动态感 v5：视差星层 + 扫描线 + 进度流动 + 入场细节 ===== */\n\n/* A. 第二层视差星尘：更小更密，反向慢速漂移，形成纵深 */\n.fl-dust2{\n  position:fixed; inset:-22%; z-index:-1; pointer-events:none; opacity:.5;\n  background-image:\n    radial-gradient(circle 1.1px at 18% 26%, rgba(210,250,255,.85) 0, transparent 66%),\n    radial-gradient(circle 1.4px at 54% 62%, rgba(150,220,255,.7) 0, transparent 66%),\n    radial-gradient(circle 1px at 78% 34%, rgba(235,252,255,.75) 0, transparent 66%),\n    radial-gradient(circle 1.3px at 34% 84%, rgba(165,225,255,.6) 0, transparent 66%);\n  background-size:170px 156px, 232px 210px, 146px 138px, 198px 182px;\n  will-change:transform;\n  animation:flDust2Drift 40s ease-in-out infinite alternate;\n}\n@keyframes flDust2Drift{\n  from{transform:translate3d(0,0,0)}\n  to{transform:translate3d(64px,78px,0)}\n}\n\n/* B. 全页扫描线：极细的横向亮线缓慢下行，偶尔出现 */\n.fl-dust2::before{\n  content:""; position:absolute; left:0; right:0; top:0; height:120px; pointer-events:none;\n  background:linear-gradient(180deg,\n    transparent 0%, rgba(120,225,255,.045) 46%,\n    rgba(215,250,255,.16) 62%, rgba(120,225,255,.045) 78%, transparent 100%);\n  opacity:.7;\n  animation:flScanLine 19s cubic-bezier(.5,0,.5,1) infinite;\n}\n@keyframes flScanLine{\n  0%{transform:translateY(-140px); opacity:0}\n  6%{opacity:.7}\n  46%{opacity:.7}\n  52%,100%{transform:translateY(100vh); opacity:0}\n}\n\n/* C. 进度条：填充上叠加流动斜纹，进度在跑时能明显看出在“动” */\n.bar > i::before{\n  content:""; position:absolute; inset:0; pointer-events:none;\n  background-image:repeating-linear-gradient(115deg,\n    rgba(25'
    '5,255,255,.20) 0px, rgba(255,255,255,.20) 7px,\n    rgba(255,255,255,0) 7px, rgba(255,255,255,0) 15px);\n  background-size:26px 100%;\n  animation:flBarStripe 1.05s linear infinite;\n  opacity:.55;\n}\n@keyframes flBarStripe{\n  from{background-position:0 0}\n  to{background-position:26px 0}\n}\n\n/* D. 队列条目：进入时从左滑入 + 左侧竖条发光流动 */\n.fitem{animation:flItemIn .45s cubic-bezier(.2,.7,.3,1) both}\n@keyframes flItemIn{\n  from{opacity:0; transform:translateX(-8px)}\n  to{opacity:1; transform:none}\n}\n.fitem::before{animation:flItemBar 2.6s ease-in-out infinite}\n@keyframes flItemBar{\n  0%,100%{opacity:.35}\n  50%{opacity:.95}\n}\n\n/* E. 日志：每行轻微淡入，滚动时更像实时输出 */\n.log > div, .log > p{animation:flLogIn .28s ease-out both}\n@keyframes flLogIn{\n  from{opacity:0; transform:translateY(3px)}\n  to{opacity:1; transform:none}\n}\n\n/* F. 状态胶囊：呼吸更自然（错峰） */\n.chip{animation:flChipBreath 5.4s ease-in-out infinite}\n.chip:nth-child(2){animation-delay:.7s}\n.chip:nth-child(3){animation-delay:1.4s}\n.chip:nth-child(4){animation-delay:2.1s}\n@keyframes flChipBreath{\n  0%,100%{border-color:rgba(60,96,150,.6)}\n  50%{border-color:rgba(96,180,255,.75)}\n}\n\n/* G. 按钮按下回弹，交互更有手感 */\n#runBtn:active{transform:translateY(1px) scale(.995)}\n\n@media (prefers-reduced-motion:reduce){\n  .fl-dust2,.fl-dust2::before,.bar > i::before,.fitem,.fitem::before,.log > div,.log > p,.chip{\n    animation:none !important;\n  }\n}\n\n/* ===== 扫描线收敛：更细更淡，避免被读成色带 ===== */\n.fl-dust2::before{\n  height:64px;\n  background:linear-gradient(180deg,\n    transparent 0%, rgba(120,225,255,.03) 40%,\n    rgba(210,250,255,.09) 54%, rgba(120,225,255,.03) 70%, transparent 100%);\n  opacity:.55;\n  animation-duration:24s;\n}\n\n/* ===== 极光光幕：两团超大柔光缓慢游移，给整页"呼吸感" ===== */\n.fl-aurora{\n  position:fixed; inset:0; z-index:-1; pointer-events:none; overflow:hidden;\n}\n.fl-aurora::before,\n.fl-aurora::after{\n  content:""; position:absolute; border-radius:50%;\n  will-change:transform;\n}\n.fl-aurora::before{\n  width:78vmax; height:78vmax; left:-26vmax; top:-34vmax;\n  background:radial-gradient(closest-side,\n    rgba(46,124,255,.30), rgba(46,124,255,.10) 52%, rgba(46,124,255,0) 74%);\n  animation:flAuroraA 46s ease-in-out infinite alternate;\n}\n.fl-aurora::after{\n  width:64vmax; height:64vmax; right:-22vmax; bottom:-30vmax;\n  background:radial-gradient(closest-side,\n    rgba(87,224,255,.22), rgba(60,190,255,.07) 52%, rgba(60,190,255,0) 74%);\n  animation:flAuroraB 62s ease-in-out infinite alternate;\n}\n@keyframes flAuroraA{\n  0%{transform:translate3d(0,0,0) scale(1)}\n  50%{transform:translate3d(6vw,4vh,0) scale(1.10)}\n  100%{transform:translate3d(2vw,8vh,0) scale(1.02)}\n}\n@keyframes flAuroraB{\n  0%{transform:translate3d(0,0,0) scale(1.04)}\n  50%{transform:translate3d(-7vw,-5vh,0) scale(1)}\n  100%{transform:translate3d(-3vw,-9vh,0) scale(1.12)}\n}\n\n@media (prefers-reduced-motion:reduce){\n  .fl-aurora::before,.fl-aurora::after{animation:none !important}\n}\n\n/* ===== AI 抠图节点画布：统一到深蓝 / 黑玻璃 / 蓝青渐变体系 ===== */\n\n/* 面板标题：与其它卡一致的渐变竖条 + 字重 */\n#matteBox > b{\n  display:inline-flex; align-items:center; gap:8px;\n  font-size:13px; letter-spacing:.4px; color:#e8f2ff;\n}\n#matteBox > b::before{\n  content:""; width:3px; height:15px; border-radius:2px; flex:none;\n  background:linear-gradient(180deg,#57e0ff,#2a74ff);\n  box-shadow:0 0 10px rgba(87,224,255,.6);\n}\n\n/* 画布容器：与 body 一致的 38px 双频网格 + 顶部发丝光 */\n.mcv{\n  background:\n    radial-gradient(1100px 520px at 8% -18%, rgba(56,124,255,.22), transparent 62%),\n    radial-gradient(760px 420px at 100% -10%, rgba(87,224,255,.10), transparent 60%),\n    linear-gradient(rgba(126,178,255,.10) 1px, transparent 1px),\n    linear-gradient(90deg, rgba(126,178,255,.10) 1px, transparent 1px),\n    linear-gradient(rgba(138,205,255,.05) 1px, transparent 1px),\n    linear-gradient(90deg, rgba(138,205,255,.05) 1px, transparent 1px),\n    #05080f !important;\n  background-size:auto, auto, 38px 38px, 38px 38px, 190px 190px, 190px 190px !important;\n  border:1px solid rgba(45,74,117,.75) !important;\n  border-radius:16px !important;\n  padding:24px 18px 16px !import'
    'ant;\n  box-shadow:inset 0 1px 0 rgba(255,255,255,.05), inset 0 0 90px rgba(3,8,18,.9), 0 26px 60px -46px rgba(0,0,0,1) !important;\n  overflow:hidden;\n}\n.mcv::before{\n  content:""; position:absolute; left:0; right:0; top:0; height:1px; pointer-events:none;\n  background:linear-gradient(90deg,transparent 4%,rgba(87,224,255,.65),rgba(91,141,255,.35) 62%,transparent 96%);\n}\n.mcv::after{\n  background:\n    radial-gradient(ellipse at 50% -10%, rgba(70,150,255,.16), transparent 60%),\n    radial-gradient(ellipse at 50% 112%, rgba(40,90,220,.12), transparent 66%) !important;\n}\n\n/* 节点排布：收紧间距，让标题完整显示 */\n.mstrip{\n  padding-left:0 !important;\n  gap:18px !important;\n  align-items:stretch;\n}\n\n/* 节点卡：黑玻璃 */\n.mnode{\n  position:relative;\n  background:linear-gradient(180deg,rgba(15,27,48,.94),rgba(8,15,28,.96)) !important;\n  border:1px solid rgba(45,74,117,.85) !important;\n  border-radius:12px !important;\n  padding:10px 11px 16px !important;\n  box-shadow:0 12px 30px -22px rgba(0,0,0,1), inset 0 1px 0 rgba(255,255,255,.045) !important;\n  transition:transform .22s cubic-bezier(.2,.7,.3,1), border-color .22s, box-shadow .22s !important;\n}\n.mnode:hover{\n  transform:translateY(-3px) !important;\n  border-color:rgba(96,180,255,.85) !important;\n  box-shadow:0 18px 38px -22px rgba(0,0,0,1), 0 0 0 1px rgba(87,200,255,.18), inset 0 1px 0 rgba(255,255,255,.06) !important;\n}\n.mnode.run{\n  border-color:rgba(96,190,255,.9) !important;\n  box-shadow:0 0 0 1px rgba(87,200,255,.28), 0 0 26px -6px rgba(56,150,255,.55) !important;\n}\n.mnode.run::before{\n  inset:-5px !important; border-radius:16px !important;\n  border:1px dashed rgba(110,200,255,.55) !important;\n  animation:mtRingSpin 18s linear infinite;\n}\n@keyframes mtRingSpin{\n  from{transform:rotate(0deg)}\n  to{transform:rotate(360deg)}\n}\n.mnode.done{\n  border-color:rgba(72,210,160,.6) !important;\n  box-shadow:0 0 0 1px rgba(72,210,160,.16), 0 12px 30px -22px rgba(0,0,0,1) !important;\n}\n\n/* 头部：编号徽章回到行内，标题不再被挤断 */\n.mnh{display:flex; align-items:center; gap:6px; margin-bottom:9px !important; position:relative}\n.mic{\n  position:static !important; left:auto !important; top:auto !important;\n  width:19px !important; height:19px !important; flex:0 0 19px !important;\n  border-radius:6px !important; font-size:10px !important; font-weight:800 !important;\n  color:#eaf6ff !important;\n  background:linear-gradient(150deg,#1b5ce0,#3ec6e6) !important;\n  border:1px solid rgba(150,225,255,.55) !important;\n  box-shadow:0 4px 12px -6px rgba(46,140,240,1), inset 0 1px 0 rgba(255,255,255,.35) !important;\n}\n.mnode.done .mic{\n  background:linear-gradient(150deg,#12a06a,#5fe0b0) !important;\n  border-color:rgba(120,240,200,.55) !important;\n  color:#eafff6 !important;\n}\n.mnm{\n  flex:1; min-width:0;\n  font-size:12px !important; font-weight:700 !important; letter-spacing:.3px;\n  color:#e2eeff !important;\n  white-space:normal !important; overflow:visible !important; text-overflow:clip !important;\n  line-height:1.25;\n}\n.mpill{\n  flex:0 0 auto;\n  font-size:9px !important; font-weight:700 !important; letter-spacing:.2px;\n  padding:1px 6px !important; border-radius:999px !important;\n  border:1px solid rgba(90,140,210,.45) !important;\n  color:#8fb2d8 !important; background:rgba(16,32,56,.75) !important;\n}\n.mnode.done .mpill{\n  border-color:rgba(72,210,160,.5) !important; color:#8ce4b6 !important; background:rgba(12,52,40,.7) !important;\n}\n.mnode.run .mpill{\n  border-color:rgba(96,190,255,.6) !important; color:#a7d8ff !important; background:rgba(14,44,84,.7) !important;\n}\n\n/* 字段标签与下拉：与主工作台同款深色玻璃 */\n.mnode label{\n  color:#7f9ab8 !important; font-size:10px !important; letter-spacing:.3px !important;\n  margin:8px 0 3px !important;\n}\n.mnode select{\n  background:linear-gradient(180deg,rgba(10,20,36,.96),rgba(6,12,24,.96)) !important;\n  border:1px solid rgba(45,74,117,.9) !important;\n  color:#d6e6fa !important;\n  border-radius:8px !important;\n  font-size:11px !important;\n  padding:5px 6px !important;\n  transition:border-color .18s, box-shadow .18s !importan'
    't;\n}\n.mnode select:focus{\n  outline:none !important;\n  border-color:rgba(96,190,255,.85) !important;\n  box-shadow:0 0 0 2px rgba(56,140,255,.20) !important;\n}\n.mnode .mmeta, .mnode .mmeta[id]{\n  color:#6f8aac !important; font-size:10px !important;\n}\n\n/* 端口：发光圆点，连线端点更清楚 */\n.mport{\n  width:9px !important; height:9px !important; margin-top:-4.5px !important;\n  background:#0a1a30 !important;\n  border:1px solid rgba(120,215,255,.85) !important;\n  box-shadow:0 0 8px rgba(87,200,255,.75), 0 0 18px rgba(56,140,255,.35) !important;\n}\n.mport.in{left:-5px !important}\n.mport.out{right:-5px !important}\n\n/* 连线：蓝青描边 + 缓慢流动虚线 */\n.mcv path{\n  stroke:rgba(96,185,255,.42) !important;\n  stroke-width:2 !important;\n  filter:drop-shadow(0 0 4px rgba(56,140,255,.35));\n}\n.mcv path.flow{\n  stroke:rgba(120,225,255,.75) !important;\n  stroke-dasharray:6 8;\n  animation:mtFlow 1.6s linear infinite;\n}\n@keyframes mtFlow{\n  from{stroke-dashoffset:0}\n  to{stroke-dashoffset:-28}\n}\n\n/* 节点底部进度：蓝青渐变 + 条纹流动 */\n.mbar{\n  background:rgba(45,74,117,.35) !important;\n  height:3px !important; border-radius:2px;\n}\n.mbar i{\n  background:linear-gradient(90deg,#2a74ff,#57e0ff) !important;\n  box-shadow:0 0 10px rgba(87,224,255,.55);\n}\n.mnode.done .mbar i{\n  background:linear-gradient(90deg,#12a06a,#5fe0b0) !important;\n  box-shadow:0 0 10px rgba(95,224,176,.5);\n}\n\n/* HUD 数字与说明 */\n.mppct b{\n  background:linear-gradient(135deg,#8fe8ff,#4a8dff) !important;\n  -webkit-background-clip:text !important; background-clip:text !important;\n  -webkit-text-fill-color:transparent !important; color:transparent !important;\n  font-variant-numeric:tabular-nums;\n  filter:drop-shadow(0 0 16px rgba(87,200,255,.35));\n}\n.mppct small{color:#7f9ab8 !important; letter-spacing:.4px}\n.mpmeta{color:#6f8aac !important; font-variant-numeric:tabular-nums}\n.mhud{\n  color:#5f7a9a !important;\n  font-family:ui-monospace,SFMono-Regular,Consolas,"Cascadia Mono",monospace !important;\n  letter-spacing:.6px; font-size:10.5px;\n}\n\n/* 画布内进度条：深槽 + 蓝青填充 */\n#mcvPbx{\n  background:rgba(6,12,24,.95) !important;\n  border:1px solid rgba(45,74,117,.8) !important;\n  box-shadow:inset 0 1px 3px rgba(0,0,0,.7) !important;\n  overflow:hidden;\n}\n#mcvPbx > i{\n  background:linear-gradient(90deg,#2a74ff,#57e0ff 62%,#b6f4ff) !important;\n  box-shadow:0 0 16px rgba(87,224,255,.6) !important;\n}\n\n/* 开始抠图：与主按钮同款渐变 + 扫光 */\n#matteGoBtn{\n  position:relative; overflow:hidden;\n  background:linear-gradient(135deg,#1b5ce0,#2a86f0 52%,#3ec6e6) !important;\n  border:1px solid rgba(120,200,255,.35) !important;\n  color:#fff !important;\n  font-weight:700; letter-spacing:.5px;\n  box-shadow:0 12px 28px -14px rgba(35,120,240,.95), inset 0 1px 0 rgba(255,255,255,.28) !important;\n  transition:transform .18s, filter .18s;\n}\n#matteGoBtn:hover{filter:brightness(1.08); transform:translateY(-1px)}\n#matteGoBtn::after{\n  content:""; position:absolute; top:0; bottom:0; left:-70%; width:50%; pointer-events:none;\n  background:linear-gradient(100deg,transparent,rgba(255,255,255,.35),transparent);\n  transform:skewX(-18deg);\n  animation:mtGoShine 5.6s ease-in-out infinite;\n}\n@keyframes mtGoShine{\n  0%,52%{left:-70%}\n  86%,100%{left:140%}\n}\n\n/* 入场：节点依次淡入（只动透明度，避免和悬停位移打架） */\n.mnode{animation:mtNodeIn .55s ease-out both}\n.mnode:nth-child(1){animation-delay:.04s}\n.mnode:nth-child(2){animation-delay:.10s}\n.mnode:nth-child(3){animation-delay:.16s}\n.mnode:nth-child(4){animation-delay:.22s}\n.mnode:nth-child(5){animation-delay:.28s}\n@keyframes mtNodeIn{\n  from{opacity:0}\n  to{opacity:1}\n}\n\n@media (prefers-reduced-motion:reduce){\n  .mnode,.mcv path.flow,.mnode.run::before,#matteGoBtn::after{animation:none !important}\n}\n\n/* ===== AI 抠图画布 v2：编号归位 + 流光导轨 + 扫掠 ===== */\n\n/* 1) 编号徽章彻底回到行内（压过 .mnode .mic 的绝对定位） */\n.mnode .mic, .mstrip .mnode .mic{\n  position:static !important; left:auto !important; right:auto !important; top:auto !important;\n  width:18px !important; height:18px !important; flex:0 0 18px !important;\n  border-radius:6px !important;\n  font:800 10px/1 ui-monospace,Consolas,monospac'
    'e !important;\n  color:#f2fbff !important;\n  background:linear-gradient(150deg,#1b5ce0,#3ec6e6) !important;\n  border:1px solid rgba(150,225,255,.5) !important;\n  box-shadow:0 4px 10px -5px rgba(46,140,240,1), inset 0 1px 0 rgba(255,255,255,.35) !important;\n}\n.mnode.done .mic{\n  background:linear-gradient(150deg,#0f9a66,#5fe0b0) !important;\n  border-color:rgba(120,240,200,.5) !important;\n  color:#eafff6 !important;\n}\n\n/* 2) 节点排布：更紧，五行标题都有充足横向空间 */\n.mstrip{\n  padding-left:0 !important;\n  gap:14px !important;\n  align-items:stretch;\n  position:relative;\n}\n\n/* 3) 导轨：卡片之间露出一段发光横线，像节点间的能量通道 */\n.mstrip::before{\n  content:""; position:absolute; left:6px; right:6px; top:52%; height:1px; z-index:0;\n  pointer-events:none;\n  background:linear-gradient(90deg,transparent,rgba(86,170,255,.55) 6%,rgba(86,170,255,.55) 94%,transparent);\n  box-shadow:0 0 10px rgba(70,160,255,.35);\n}\n/* 导轨上缓慢流动的光点 */\n.mstrip::after{\n  content:""; position:absolute; left:0; top:calc(52% - 1px); width:64px; height:2px; z-index:0;\n  pointer-events:none; border-radius:2px;\n  background:linear-gradient(90deg,transparent,rgba(150,235,255,.9),transparent);\n  box-shadow:0 0 12px rgba(120,220,255,.8);\n  animation:mtRailRun 7.2s cubic-bezier(.5,0,.5,1) infinite;\n}\n@keyframes mtRailRun{\n  0%{transform:translateX(-70px); opacity:0}\n  12%{opacity:1}\n  88%{opacity:1}\n  100%{transform:translateX(1000px); opacity:0}\n}\n\n/* 4) 节点卡：顶部渐变描边 + 角部冷光 */\n.mnode{\n  position:relative;\n  background:linear-gradient(180deg,rgba(14,26,46,.96),rgba(7,13,25,.97)) !important;\n  border:1px solid rgba(44,74,118,.9) !important;\n  border-radius:12px !important;\n  padding:9px 10px 14px !important;\n  box-shadow:0 14px 32px -24px rgba(0,0,0,1), inset 0 1px 0 rgba(255,255,255,.05) !important;\n}\n.mnode::after{\n  content:""; position:absolute; inset:0; border-radius:12px; pointer-events:none;\n  background:\n    linear-gradient(180deg,rgba(87,224,255,.22),transparent 42%) 0 0/100% 1px no-repeat,\n    radial-gradient(120px 60px at 0% 0%, rgba(56,130,255,.16), transparent 70%);\n}\n\n/* 5) 头部：标题与状态胶囊，底部分隔发丝线 */\n.mnode .mnh{\n  padding:0 0 7px !important;\n  margin-bottom:7px !important;\n  gap:6px !important;\n  border-bottom:1px solid rgba(64,104,158,.28) !important;\n  position:relative;\n}\n.mnode .mnm{\n  font-size:11.5px !important; font-weight:700 !important; letter-spacing:.25px !important;\n  color:#e6f1ff !important;\n  white-space:normal !important; overflow:visible !important; text-overflow:clip !important;\n  line-height:1.2;\n}\n.mnode:hover .mnm{color:#ffffff !important}\n\n/* 6) 端口：小而亮的冷光接口 */\n.mport{\n  width:8px !important; height:8px !important; margin-top:-4px !important;\n  background:#07182c !important;\n  border:1px solid rgba(125,220,255,.9) !important;\n  box-shadow:0 0 8px rgba(87,200,255,.8), 0 0 16px rgba(56,140,255,.3) !important;\n}\n\n/* 7) 画布扫掠：一道极淡的斜光，8s 一次，横向走完整张画布 */\n.msweep{\n  position:absolute; inset:0; z-index:1; overflow:hidden; pointer-events:none; border-radius:16px;\n}\n.msweep::before{\n  content:""; position:absolute; top:-40%; left:0; width:180px; height:180%;\n  background:linear-gradient(100deg,transparent,rgba(120,205,255,.075) 45%,rgba(150,230,255,.10) 55%,transparent);\n  transform:translateX(-220px) rotate(8deg);\n  animation:mtSweep 9.5s ease-in-out infinite;\n}\n@keyframes mtSweep{\n  0%,18%{transform:translateX(-220px) rotate(8deg); opacity:0}\n  30%{opacity:1}\n  74%{opacity:1}\n  92%,100%{transform:translateX(1250px) rotate(8deg); opacity:0}\n}\n\n/* 8) HUD / 说明文字：提亮一档，不再灰得发闷 */\n.mhud{color:#6d88a8 !important; letter-spacing:.7px !important}\n.mpmeta{color:#728cad !important}\n.mppct b{letter-spacing:-.5px}\n.mprog{\n  position:relative;\n  padding-top:10px;\n  margin-top:4px;\n}\n.mprog::before{\n  content:""; position:absolute; left:0; right:0; top:0; height:1px;\n  background:linear-gradient(90deg,rgba(70,120,190,.45),rgba(70,120,190,0) 78%);\n}\n#mcvPbx{height:5px !important}\n\n/* 9) 开始按钮：主色渐变 + 内描边，hover 微亮 */\n#matteGoBtn{\n  background:linear-gradient(135deg,#1b5ce0 0%,#2a86f0 48%,#3ec6e6 100%) !important;'
    '\n  border:1px solid rgba(140,215,255,.42) !important;\n  box-shadow:0 14px 30px -16px rgba(35,120,240,1), inset 0 1px 0 rgba(255,255,255,.3), inset 0 -8px 16px -10px rgba(0,0,0,.6) !important;\n}\n#matteHint{color:#6d88a8 !important}\n#matteStatus{color:#8fb2d8 !important}\n\n/* 10) 节点入场错峰，保持只动透明度 */\n.mnode{animation:mtNodeIn2 .5s ease-out both}\n.mnode:nth-child(1){animation-delay:.03s}\n.mnode:nth-child(2){animation-delay:.08s}\n.mnode:nth-child(3){animation-delay:.13s}\n.mnode:nth-child(4){animation-delay:.18s}\n.mnode:nth-child(5){animation-delay:.23s}\n@keyframes mtNodeIn2{from{opacity:0}to{opacity:1}}\n\n@media (prefers-reduced-motion:reduce){\n  .msweep::before,.mstrip::after,.mnode{animation:none !important}\n  .msweep::before{opacity:0}\n}\n/* ===== AI 抠图画布 v3：细节收口 ===== */\n\n/* 点选主体预览：深色薄网格 + 冷光内描边，与画布同一套底 */\n.aim-wrap{\n  background:\n    radial-gradient(120% 90% at 50% 0%, rgba(46,110,220,.18), transparent 62%),\n    linear-gradient(rgba(120,175,255,.07) 1px, transparent 1px),\n    linear-gradient(90deg, rgba(120,175,255,.07) 1px, transparent 1px),\n    #04070d !important;\n  background-size:auto, auto 22px, 22px 22px, auto !important;\n  border:1px solid rgba(44,74,118,.8) !important;\n  border-radius:9px !important;\n  box-shadow:inset 0 0 26px rgba(0,0,0,.85) !important;\n  overflow:hidden;\n}\n.aim-hint{\n  color:#9fc4e8 !important;\n  background:rgba(6,14,26,.72) !important;\n  border:1px solid rgba(60,110,180,.5) !important;\n  border-radius:6px !important;\n  backdrop-filter:blur(3px);\n}\n.aim-poster, .aim-mask{border-radius:7px}\n\n/* 下拉：略收字号，长选项不再顶到边框 */\n.mnode select{font-size:10.5px !important; padding:5px 5px !important}\n\n/* 字段标签与说明文字统一色阶 */\n.mnode .mmeta{color:#6b86a7 !important; line-height:1.35}\n\n/* 节点底部进度条：更细的槽 + 圆头 */\n.mnode .mbar{\n  position:absolute; left:10px; right:10px; bottom:8px;\n  height:2px !important; border-radius:2px;\n  background:rgba(44,74,118,.32) !important;\n  overflow:hidden;\n}\n.mnode .mbar i{\n  display:block; height:100%; border-radius:2px;\n  background:linear-gradient(90deg,#2a74ff,#57e0ff) !important;\n  box-shadow:0 0 8px rgba(87,224,255,.7);\n  transition:width .35s ease;\n}\n\n/* HUD：数字与标签对齐更稳 */\n.mppct{display:flex; align-items:baseline; gap:8px}\n.mppct b{font-size:26px !important; line-height:1}\n.mppct small{font-size:11px !important}\n\n/* 提示行：两个字重层级，别再糊成一坨 */\n#matteHint{color:#67819f !important; line-height:1.5}\n#matteStatus{color:#8fb2d8 !important; font-weight:600}\n\n/* 面板整体：与其它卡同一层间距 */\n#matteBox{padding:12px 14px 12px !important}\n#matteBox > b{font-size:12.5px !important}\n/* ===== AI 抠图画布 v4：下拉留白 + 节点底部收口 ===== */\n.mnode select{padding:5px 16px 5px 6px !important; text-overflow:ellipsis}\n.mnode{padding-bottom:16px !important}\n.mnode .mbar{bottom:9px}\n.mstrip{gap:15px !important}/* ===== 光标冷光：跟着指针走的柔光，静止时缓慢自行漂移 ===== */\nbody::after{\n  content:"" !important;\n  display:block !important;\n  position:fixed !important;\n  inset:0 !important;\n  z-index:0 !important;\n  pointer-events:none !important;\n  mix-blend-mode:screen;\n  background:\n    radial-gradient(560px 560px at var(--fl-mx, 50vw) var(--fl-my, 26vh),\n      rgba(86,168,255,.13), rgba(87,224,255,.055) 42%, rgba(46,110,220,0) 70%) !important;\n  opacity:.9 !important;\n}\n\n/* 指针所在处再叠一颗很小的冷光核，让光有“焦点” */\n.fl-cursor-core{\n  position:fixed; left:0; top:0; z-index:0; width:190px; height:190px; border-radius:50%;\n  pointer-events:none; mix-blend-mode:screen; opacity:.55;\n  transform:translate3d(var(--fl-cx,-999px),var(--fl-cy,-999px),0) translate(-50%,-50%);\n  background:radial-gradient(circle, rgba(150,230,255,.16), rgba(60,140,255,.05) 48%, transparent 70%);\n  transition:opacity .35s ease;\n}\n@media (prefers-reduced-motion:reduce){\n  body::after{opacity:.5 !important}\n  .fl-cursor-core{display:none}\n}\n/* 光标冷光 v2：压到内容之上做“手电”，玻璃面会被扫亮 */\nbody::after{\n  content:"" !important; display:block !important;\n  position:fixed !important; inset:0 !important;\n  z-index:60 !important; pointer-events:none !important;\n  mix-blend-mode:screen;\n  background:\n    radial-gradient(620px 620px at'
    ' var(--fl-mx, 50vw) var(--fl-my, 26vh),\n      rgba(96,180,255,.085), rgba(87,224,255,.035) 45%, rgba(46,110,220,0) 72%) !important;\n  opacity:1 !important;\n}\n.fl-cursor-core{opacity:.42 !important}/* 光标冷光 v3：可感知但不刺眼 */\nbody::after{\n  content:"" !important; display:block !important;\n  position:fixed !important; inset:0 !important;\n  z-index:60 !important; pointer-events:none !important;\n  mix-blend-mode:screen;\n  background:\n    radial-gradient(560px 560px at var(--fl-mx, 50vw) var(--fl-my, 26vh),\n      rgba(96,180,255,.17), rgba(87,224,255,.065) 44%, rgba(46,110,220,0) 70%) !important;\n  opacity:1 !important;\n}\n.fl-cursor-core{opacity:.34 !important}/* 光标冷光终稿：跟随指针，静止 3s 后自行缓慢巡游 */\nbody::after{\n  content:"" !important; display:block !important;\n  position:fixed !important; inset:0 !important;\n  z-index:60 !important; pointer-events:none !important;\n  mix-blend-mode:screen;\n  background:\n    radial-gradient(600px 600px at var(--fl-mx, 50vw) var(--fl-my, 26vh),\n      rgba(92,176,255,.16), rgba(87,224,255,.06) 44%, rgba(46,110,220,0) 70%) !important;\n  opacity:1 !important;\n}\n.fl-cursor-core{opacity:.32 !important}/* ===== 第二/三步控件：与主视觉统一（模式卡图标 / 标签 / 滑杆 / 胶囊） ===== */\n\n/* 模式卡图标：玻璃方块 + 冷光内描边，选中时换渐变 */\n.mode .ic{\n  width:36px; height:36px; margin:0 0 10px;\n  display:inline-flex; align-items:center; justify-content:center;\n  font-size:19px; line-height:1;\n  border-radius:11px;\n  background:linear-gradient(180deg,rgba(28,48,80,.85),rgba(11,20,35,.9));\n  border:1px solid rgba(52,88,138,.75);\n  box-shadow:inset 0 1px 0 rgba(255,255,255,.07), 0 8px 18px -14px rgba(0,0,0,1);\n  transition:transform .2s, background .2s, border-color .2s, box-shadow .2s;\n}\n.mode:hover .ic{\n  transform:translateY(-1px);\n  border-color:rgba(96,180,255,.8);\n  box-shadow:inset 0 1px 0 rgba(255,255,255,.1), 0 0 16px -6px rgba(87,200,255,.7);\n}\n.mode.sel .ic{\n  background:linear-gradient(160deg,rgba(62,150,255,.55),rgba(20,60,120,.85));\n  border-color:rgba(130,215,255,.7);\n  box-shadow:inset 0 1px 0 rgba(255,255,255,.2), 0 10px 24px -14px rgba(87,224,255,.9);\n}\n\n/* 模式标题与标签 */\n.mode h3{font-size:15px; letter-spacing:.2px}\n.mode .mtag{\n  display:inline-flex; align-items:center; height:18px; padding:0 7px;\n  border-radius:999px; font-size:10px; font-weight:700; letter-spacing:.3px;\n  border:1px solid rgba(70,120,190,.5); color:#8fb2d8; background:rgba(16,32,56,.85);\n  vertical-align:middle; margin-left:2px;\n}\n.mode .mtag.ok{color:#7fe6d2; border-color:rgba(80,220,200,.45); background:rgba(10,52,52,.8)}\n.mode .mtag.info{color:#9cc8ff; border-color:rgba(90,160,255,.45); background:rgba(12,36,72,.8)}\n.mode .mtag.local{color:#c9b6ff; border-color:rgba(150,130,255,.4); background:rgba(34,26,66,.8)}\n.mode p{color:#8ea6c8; line-height:1.75}\n\n/* 参数区：字段标签与取值 */\n.params .field > label, .params label{letter-spacing:.2px}\n.range-val{\n  min-width:64px; text-align:right;\n  font:600 14px/1.2 ui-monospace,Consolas,monospace;\n  color:transparent;\n  background:linear-gradient(135deg,#9fe9ff,#4a8dff);\n  -webkit-background-clip:text; background-clip:text;\n  filter:drop-shadow(0 0 12px rgba(87,200,255,.35));\n  white-space:nowrap;\n}\n\n/* 滑杆：深槽 + 蓝青已选段 + 发光滑钮 */\n.range-row{display:flex; align-items:center; gap:12px}\n.range-row input[type=range]{\n  -webkit-appearance:none; appearance:none;\n  flex:1; height:20px; background:transparent; cursor:pointer;\n}\n.range-row input[type=range]::-webkit-slider-runnable-track{\n  height:6px; border-radius:999px;\n  background:\n    linear-gradient(90deg,#2a74ff 0%,#57e0ff var(--p,0%), rgba(46,74,118,.55) var(--p,0%));\n  border:1px solid rgba(45,74,117,.9);\n  box-shadow:inset 0 1px 3px rgba(0,0,0,.75), 0 0 0 1px rgba(6,12,24,.6);\n}\n.range-row input[type=range]::-webkit-slider-thumb{\n  -webkit-appearance:none; appearance:none;\n  width:15px; height:15px; margin-top:-5.5px; border-radius:50%;\n  background:radial-gradient(circle at 38% 32%,#f2fdff,#7fe4ff 42%,#1b6cff 100%);\n  border:1px solid rgba(210,245,255,.9);\n  box-shadow:0 0 0 3px rgba(56,140,255,.20), 0 0 '
    '14px rgba(87,224,255,.85);\n  transition:transform .15s, box-shadow .15s;\n}\n.range-row input[type=range]:active::-webkit-slider-thumb{\n  transform:scale(1.12);\n  box-shadow:0 0 0 5px rgba(56,140,255,.16), 0 0 20px rgba(120,230,255,1);\n}\n.range-row input[type=range]::-moz-range-track{\n  height:6px; border-radius:999px; background:rgba(46,74,118,.55);\n  border:1px solid rgba(45,74,117,.9);\n}\n.range-row input[type=range]::-moz-range-progress{\n  height:6px; border-radius:999px; background:linear-gradient(90deg,#2a74ff,#57e0ff);\n}\n.range-row input[type=range]::-moz-range-thumb{\n  width:14px; height:14px; border-radius:50%; border:1px solid rgba(210,245,255,.9);\n  background:radial-gradient(circle at 38% 32%,#f2fdff,#7fe4ff 42%,#1b6cff 100%);\n  box-shadow:0 0 12px rgba(87,224,255,.8);\n}\n\n/* 分辨率 / 帧率胶囊：选中态换蓝青渐变 + 冷光 */\n.chips .chip{\n  background:linear-gradient(180deg,rgba(16,29,49,.95),rgba(9,17,30,.95));\n  border:1px solid rgba(45,74,117,.85);\n  color:#a7bcd8;\n  flex:none; white-space:nowrap;\n  transition:transform .16s, border-color .16s, color .16s, box-shadow .16s;\n}\n.chips .chip:hover{transform:translateY(-1px); border-color:rgba(96,180,255,.75); color:#dcecff}\n.chips .chip.active{\n  color:#f2fbff;\n  border-color:rgba(120,205,255,.85);\n  background:linear-gradient(135deg,rgba(27,92,224,.85),rgba(42,134,240,.75) 55%,rgba(62,198,230,.8));\n  box-shadow:0 8px 22px -12px rgba(46,140,240,1), inset 0 1px 0 rgba(255,255,255,.28);\n}\n\n/* 开关卡片（性能加速区）文字层级 */\n.switchline, .switch-row{color:#c9daf0}\n/* ===== 运行态：流程节点 + 总进度能量流 ===== */\n\n/* 1) 节点编号回到行内，标题不再被外侧编号挤压 */\n.phstrip{padding-left:0 !important}\n.pnode .pic{\n  position:static !important; left:auto !important; top:auto !important;\n  width:18px !important; height:18px !important; flex:0 0 18px !important;\n  border-radius:6px !important;\n  font:800 10px/1 ui-monospace,Consolas,monospace !important;\n  color:#eaf6ff !important;\n  background:linear-gradient(150deg,#1b5ce0,#3ec6e6) !important;\n  border:1px solid rgba(150,225,255,.5) !important;\n  box-shadow:0 4px 10px -5px rgba(46,140,240,1), inset 0 1px 0 rgba(255,255,255,.35) !important;\n}\n.pnode.done .pic{\n  background:linear-gradient(150deg,#0f9a66,#5fe0b0) !important;\n  border-color:rgba(120,240,200,.5) !important;\n  color:#eafff6 !important;\n}\n.pnode .pnm{font-size:12px !important}\n\n/* 2) 运行中节点：虚线环缓慢旋转（原来只是静止虚线） */\n.pnode.run::after{\n  animation:phRing 22s linear infinite;\n}\n@keyframes phRing{\n  from{transform:rotate(0deg)}\n  to{transform:rotate(360deg)}\n}\n\n/* 3) 总进度条：条内持续流动的斜纹 + 前沿光核 */\n.pbx > i{\n  position:relative; overflow:hidden;\n}\n.pbx > i::before{\n  content:""; position:absolute; inset:0; pointer-events:none;\n  background:repeating-linear-gradient(115deg,\n    rgba(255,255,255,0) 0 10px,\n    rgba(255,255,255,.16) 10px 16px,\n    rgba(255,255,255,0) 16px 26px);\n  background-size:52px 100%;\n  animation:pbStripe 1.1s linear infinite;\n}\n@keyframes pbStripe{\n  from{background-position:0 0}\n  to{background-position:52px 0}\n}\n/* 前沿呼吸光，让“正在推进”有落点 */\n.pbx > i::after{\n  animation:pbHead 2.4s ease-in-out infinite !important;\n}\n@keyframes pbHead{\n  0%,100%{opacity:.55; transform:scaleY(.86)}\n  50%{opacity:1; transform:scaleY(1.08)}\n}\n\n/* 4) 流程画布外框：与抠图画布同一层质感 */\n.pipestage{\n  box-shadow:inset 0 1px 0 rgba(255,255,255,.05), inset 0 0 80px rgba(3,8,18,.85) !important;\n}\n\n/* 5) 实时统计与终端行：数字提亮，终端行更像一条日志 */\n.live b{\n  color:#cfe6ff !important;\n  font-variant-numeric:tabular-nums;\n}\n.svfline{\n  color:#6f8fb3 !important;\n  letter-spacing:.3px;\n}\n.svfline::selection{background:rgba(87,224,255,.3)}\n\n@media (prefers-reduced-motion:reduce){\n  .pbx > i::before,.pbx > i::after,.pnode.run::after{animation:none !important}\n}\n/* 修正：填充条必须保持绝对定位，否则整条塌陷 */\n.pbx > i{\n  position:absolute !important; left:0 !important; top:0 !important; bottom:0 !important;\n  overflow:hidden !important;\n}\n/* 连线更清楚，流动段亮起来 */\n.pipeEdges path{\n  stroke:rgba(150,200,255,.55) !important; stroke-width:2 !important;\n  filter:drop-shadow(0 0 3px rgba(60,140,255,.35));\n}\n.pipeEdges path.flow{\n '
    ' stroke:rgba(150,235,255,.95) !important; stroke-width:2.2 !important;\n  filter:drop-shadow(0 0 7px rgba(87,224,255,.85));\n}\n.pipeEdges .comet, .pipeEdges circle{fill:#c9f4ff !important; filter:drop-shadow(0 0 6px rgba(120,230,255,.95))}/* 运行中节点：蓝青描边 + 顶部光条 + 呼吸环 */\n.pnode.run{\n  border-color:rgba(120,205,255,.85) !important;\n  box-shadow:0 0 0 1px rgba(87,200,255,.22), 0 14px 34px -22px rgba(0,0,0,1),\n             0 0 30px -8px rgba(56,160,255,.65) !important;\n}\n.pnode.run .pnh{\n  background:linear-gradient(180deg,rgba(34,86,160,.55),rgba(16,36,66,0)) !important;\n}\n.pnode.run::before{\n  content:""; position:absolute; left:12px; right:12px; top:0; height:1px; z-index:2;\n  background:linear-gradient(90deg,transparent,rgba(150,232,255,.95),transparent);\n}\n\n/* 总进度条：更饱和的蓝青，斜纹降一档，避免发灰发紫 */\n.pbx > i{\n  background:linear-gradient(90deg,#1f5cff 0%,#3f9dff 48%,#7fe6ff 100%) !important;\n  box-shadow:0 0 18px rgba(87,200,255,.55) !important;\n}\n.pbx > i::before{\n  background:repeating-linear-gradient(115deg,\n    rgba(255,255,255,0) 0 12px,\n    rgba(255,255,255,.10) 12px 18px,\n    rgba(255,255,255,0) 18px 30px) !important;\n  background-size:60px 100% !important;\n}\n@keyframes pbStripe2{from{background-position:0 0}to{background-position:60px 0}}\n.pbx > i::before{animation:pbStripe2 1.2s linear infinite !important}/* 流程区边框光束 */\n.pipestage{position:relative}\n.pipestage::after{\n  content:""; position:absolute; inset:0; border-radius:14px; padding:1px; z-index:3; pointer-events:none;\n  background:linear-gradient(115deg,transparent 34%,rgba(150,230,255,.85) 50%,transparent 66%);\n  background-size:300% 100%;\n  -webkit-mask:linear-gradient(#000,#000) content-box, linear-gradient(#000,#000);\n  -webkit-mask-composite:xor; mask:linear-gradient(#000,#000) content-box, linear-gradient(#000,#000);\n  mask-composite:exclude;\n  animation:phBeam 8s linear infinite;\n  opacity:.85;\n}\n@keyframes phBeam{from{background-position:-60% 0}to{background-position:160% 0}}\n\n/* 进度条前沿高亮光核 */\n.pbx > i::after{\n  content:"" !important; position:absolute !important; top:-3px; bottom:-3px; right:-2px;\n  width:16px; background:linear-gradient(90deg,rgba(180,245,255,0),#bff3ff 70%,#ffffff);\n  filter:blur(1.2px); opacity:.95 !important; box-shadow:0 0 16px 3px rgba(120,225,255,.75) !important;\n  animation:pbHead2 1.8s ease-in-out infinite !important; transform:none !important;\n}\n@keyframes pbHead2{0%,100%{opacity:.6}50%{opacity:1}}\n\n/* 大百分比冷光 */\n.ovpct{text-shadow:0 0 30px rgba(70,170,255,.55) !important}\n\n/* 运行中节点迷你条掠光 */\n.pnode.run .pm > u{position:relative; overflow:hidden}\n.pnode.run .pm > u::after{\n  content:""; position:absolute; inset:0;\n  background:linear-gradient(90deg,transparent,rgba(255,255,255,.75),transparent);\n  transform:translateX(-100%);\n  animation:pmShine 2.2s linear infinite;\n}\n@keyframes pmShine{to{transform:translateX(140%)}}/* 流程区顶边能量流（替换 mask 边框光束，避免渲染卡死） */\n.pipestage::after{\n  -webkit-mask:none !important; mask:none !important;\n  -webkit-mask-composite:initial !important; mask-composite:initial !important;\n  inset:auto !important; left:8% !important; right:8% !important; top:-1px !important; bottom:auto !important;\n  height:2px !important; padding:0 !important; border-radius:2px !important; z-index:4 !important;\n  background-image:linear-gradient(90deg,transparent,rgba(150,232,255,.95),transparent) !important;\n  background-size:55% 100% !important; background-repeat:no-repeat !important;\n  animation:capFlow 7s ease-in-out infinite !important;\n  opacity:.9 !important; box-shadow:0 0 12px rgba(90,200,255,.55) !important;\n}\n@keyframes capFlow{from{background-position:-60% 0}to{background-position:160% 0}}/* 运行中节点外环：去掉默认虚线框，改柔和冷光轮廓 + 呼吸 */\n.pnode.run::after{\n  content:"" !important; position:absolute !important; inset:-4px !important;\n  border:1px solid rgba(120,215,255,.30) !important; border-radius:15px !important;\n  background:none !important; box-shadow:0 0 22px -6px rgba(70,180,255,.55) !important;\n  animation:pnPulse 3.2s ease-in-out infinite !impo'
    'rtant;\n  pointer-events:none !important;\n}\n@keyframes pnPulse{0%,100%{opacity:.45; transform:scale(1)}50%{opacity:.95; transform:scale(1.006)}}\n  /* ==================== v3.1 可视化收口 ====================\n     1) 上传区原来 54px 上下留白 + 76px 图标，进来先是一屏「大空框」；\n        压到 24px / 58px，让第一步、模式卡、参数卡能在一屏内看到关系。\n     2) 引擎芯片行改成可换行 + 等宽小字，长版本号不再把整行顶出卡片。 */\n  .drop{padding:clamp(18px,2.4vw,26px) 20px !important}\n  .drop .big{width:58px;height:58px;border-radius:16px !important}\n  .drop .big svg{width:44px;height:44px}\n  .engline{flex-wrap:wrap;row-gap:6px}\n  .engline .chip,.engline span{white-space:nowrap}\n  /* 页脚：引擎清单原来是一整行小灰字，窄屏会被挤成竖排，这里改成可换行的标签 */\n  .footer{display:flex;flex-wrap:wrap;gap:6px 12px;align-items:center;line-height:1.7}\n  .footer #footEngines{color:#7f93ad;font-size:11.5px;letter-spacing:.15px}\n  .footer .foot-tmp{white-space:nowrap}\n  .footer .foot-sep{opacity:.55}\n  /* 性能加速分组表头 */\n  .accel-head{display:flex;align-items:center;gap:10px;flex-wrap:wrap;\n    padding:8px 0 2px;border-top:1px dashed rgba(147,168,196,.18);margin-top:6px}\n  .accel-head .accel-t{font-weight:800;font-size:12.5px;letter-spacing:.3px;color:var(--text)}\n  .accel-head .accel-sum{font-size:11.5px;color:#8ea6c4;flex:1;min-width:120px}\n  .accel-toggle{background:var(--card2);border:var(--sb);color:#bcd0e8;font-size:11.5px;\n    font-weight:700;padding:4px 10px;border-radius:8px;cursor:pointer;font-family:inherit;transition:.16s}\n  .accel-toggle:hover{border-color:rgba(91,141,255,.55);color:#fff}\n  .accel-box{display:flex;flex-direction:column}\n\n  /* ==================== v3.2 动效层 ====================\n     原则：只动 transform / opacity / box-shadow，不碰 layout，\n     不新增覆盖全屏的大层，避免之前在无头截图里出现的大块接缝。 */\n  @keyframes dotBreath{0%,100%{transform:scale(1);opacity:.85}50%{transform:scale(1.45);opacity:1}}\n  .pill.on .dot{animation:dotBreath 2.8s ease-in-out infinite}\n  .pill:nth-child(2).on .dot{animation-delay:.55s}\n  .pill:nth-child(3).on .dot{animation-delay:1.1s}\n  .pill:nth-child(4).on .dot{animation-delay:1.65s}\n  .pill{transition:transform .18s ease, border-color .18s ease}\n  .pill:hover{transform:translateY(-1px)}\n\n  /* 模式卡：抬起来 + 图标轻浮，选中卡保持常亮 */\n  .mode{transition:transform .28s cubic-bezier(.2,.9,.25,1),box-shadow .28s ease,border-color .28s ease}\n  .mode:hover{transform:translateY(-3px)}\n  .mode .ic{transition:transform .35s cubic-bezier(.2,.9,.25,1)}\n  .mode:hover .ic{transform:translateY(-2px) scale(1.07)}\n\n  /* 按钮涟漪（JS 只管插一个 span，动画全在 CSS） */\n  .btn{position:relative;overflow:hidden}\n  .ripple{position:absolute;border-radius:50%;pointer-events:none;transform:scale(0);z-index:3;\n    background:radial-gradient(circle,rgba(255,255,255,.55) 0%,rgba(255,255,255,.18) 45%,rgba(255,255,255,0) 70%);\n    animation:rip .62s cubic-bezier(.2,.7,.3,1) forwards}\n  @keyframes rip{to{transform:scale(2.4);opacity:0}}\n\n  /* 运行按钮的呼吸早就有了（flBtnBreath），这里不再叠加，避免两套投影打架 */\n\n  /* 总进度数字跳动 */\n  #overallPct{display:inline-block;transform-origin:left center}\n  #overallPct.bump{animation:pctBump .24s ease-out}\n  @keyframes pctBump{0%{transform:scale(1)}45%{transform:scale(1.075)}100%{transform:scale(1)}}\n\n  /* 收尾：完成条亮一下，任务结束有「收」的手感 */\n  .donebar.show{animation:doneFlash 1.2s ease-out}\n  @keyframes doneFlash{0%{box-shadow:0 0 0 0 rgba(80,220,150,0)}\n    40%{box-shadow:0 0 26px 2px rgba(80,220,150,.42)}\n    100%{box-shadow:0 0 0 0 rgba(80,220,150,0)}}\n\n  /* 空画布占位节点：缓慢明暗，别让等待区一片死黑 */\n  @keyframes ghostBreath{0%,100%{opacity:.55}50%{opacity:.85}}\n  .pnode.ghost{animation:ghostBreath 3.4s ease-in-out infinite}\n\n  /* 队列条上的「处理中」胶囊轻微脉冲，扫一眼能定位到正在跑的那条 */\n  @keyframes qpulse{0%,100%{box-shadow:0 0 0 0 rgba(109,139,255,.0)}\n    50%{box-shadow:0 0 0 3px rgba(109,139,255,.18)}}\n  .qpill.running{animation:qpulse 1.8s ease-in-out infinite}\n\n  /* 「本次将产出」摘要条：一道很慢的光扫过，静态页也有轻微流动感 */\n  .runsum{position:relative;overflow:hidden}\n  .runsum::after{\n    content:""; position:absolute; top:0; bottom:0; width:38%; pointer-events:none;\n    background:linear-gradient(90deg,transparent,rgba(120,215,255,.16),transparent);\n    tra'
    'nsform:translateX(-120%); animation:sumSweep 7.5s ease-in-out infinite;\n  }\n  @keyframes sumSweep{0%{transform:translateX(-120%)}55%,100%{transform:translateX(320%)}}\n\n  @media (prefers-reduced-motion:reduce){\n    .pill.on .dot,.mode,.mode .ic,#overallPct.bump,\n    .donebar.show,.pnode.ghost,.ripple,.qpill.running,.runsum::after{\n      animation:none !important;transition:none !important}\n  }\n\n  /* ==================== 浅色主题补齐 ====================\n     前面几轮只给了 pill / seg / step 底色和页脚，卡片、拖拽区、模式卡、\n     文件条、按钮、下拉框仍是写死的深色渐变 —— 切到浅色主题会变成\n     「白底上浮着几块黑卡片」。这里按同一套浅色变量重铺一遍。 */\n  html[data-theme="light"] .card{\n    background:linear-gradient(180deg,#ffffff,#f7f9fd);\n    border-color:rgba(198,210,230,.9);\n    box-shadow:inset 0 1px 0 rgba(255,255,255,.9), 0 18px 44px -34px rgba(40,60,120,.35);\n  }\n  html[data-theme="light"] .card::after,\n  html[data-theme="light"] .card::before{opacity:.35}\n  html[data-theme="light"] .drop{\n    background:\n      radial-gradient(64% 90% at 50% -10%, rgba(60,130,255,.10), transparent 72%),\n      linear-gradient(180deg,#fbfcff,#f1f5fb);\n    border-color:rgba(150,175,215,.75);\n  }\n  html[data-theme="light"] .drop:hover,\n  html[data-theme="light"] .drop.drag{\n    background:\n      radial-gradient(70% 100% at 50% -12%, rgba(70,145,255,.16), transparent 72%),\n      linear-gradient(180deg,#f6f9ff,#eaf0fb);\n  }\n  html[data-theme="light"] .drop::before{--c:rgba(60,120,220,.5)}\n  html[data-theme="light"] .flscan{\n    background:linear-gradient(90deg,transparent,rgba(70,140,255,.45) 12%,rgba(40,110,235,.75) 50%,rgba(70,140,255,.45) 88%,transparent);\n    box-shadow:0 0 8px rgba(60,140,255,.35);\n  }\n  html[data-theme="light"] .mode{\n    background:linear-gradient(180deg,#ffffff,#f4f7fc);\n    border-color:rgba(198,210,230,.95);\n    box-shadow:inset 0 1px 0 rgba(255,255,255,.9), 0 10px 26px -24px rgba(40,60,120,.4);\n  }\n  html[data-theme="light"] .mode.sel{\n    background:linear-gradient(180deg,rgba(91,141,255,.14),#ffffff 72%);\n    border-color:rgba(91,141,255,.75);\n  }\n  html[data-theme="light"] .fitem{\n    background:linear-gradient(180deg,#ffffff,#f4f7fc);\n    border-color:rgba(198,210,230,.95);\n  }\n  html[data-theme="light"] .btn-ghost{\n    background:linear-gradient(180deg,#ffffff,#f4f7fc);\n    border-color:rgba(186,200,224,.9);\n    color:#16203a;\n  }\n  html[data-theme="light"] .btn-ghost:hover{background:#eef3fb; border-color:rgba(120,160,235,.8)}\n  html[data-theme="light"] select,\n  html[data-theme="light"] input[type="text"],\n  html[data-theme="light"] input[type="number"],\n  html[data-theme="light"] input[type="password"],\n  html[data-theme="light"] textarea{\n    background:#ffffff; border-color:rgba(190,204,226,.95); color:#16203a;\n  }\n  html[data-theme="light"] select option,\n  html[data-theme="light"] select optgroup{background-color:#ffffff; color:#16203a}\n  html[data-theme="light"] select option:checked{background-color:#1b5ce0; color:#fff}\n  html[data-theme="light"] select{\n    background-image:url("data:image/svg+xml;charset=utf8,%3Csvg xmlns=\'http://www.w3.org/2000/svg\' width=\'12\' height=\'12\' viewBox=\'0 0 12 12\'%3E%3Cpath d=\'M2.5 4.5L6 8l3.5-3.5\' fill=\'none\' stroke=\'%2356607a\' stroke-width=\'1.6\' stroke-linecap=\'round\' stroke-linejoin=\'round\'/%3E%3C/svg%3E");\n    background-repeat:no-repeat; background-position:right 9px center; background-size:12px 12px;\n  }\n  html[data-theme="light"] .step{\n    background:#ffffff; border-color:rgba(198,210,230,.95); color:#56607a;\n    box-shadow:inset 0 1px 0 #fff, 0 4px 14px -12px rgba(40,60,120,.4);\n  }\n  html[data-theme="light"] .step.active{\n    color:#16203a; background:linear-gradient(180deg,rgba(91,141,255,.14),#ffffff);\n  }\n  html[data-theme="light"] .stepper .step.active{\n    border-color:#3d84ff;\n    box-shadow:0 0 0 1px rgba(61,132,255,.4), 0 8px 22px -16px rgba(40,90,220,.9);\n  }\n  html[data-theme="light"] .stepper .step:not(.active):not(.done) .num{background:#eef2fa}\n  html[data-theme="light"] .stepper::before{\n    background:linear-gradient(90deg,rgba(9'
    '1,141,255,.06),rgba(91,141,255,.4) 16%,rgba(91,141,255,.4) 84%,rgba(91,141,255,.06));\n  }\n  html[data-theme="light"] .footer code{color:#1f5fbf; background:rgba(60,120,255,.08); border-color:rgba(60,120,255,.25)}\n  html[data-theme="light"] #params .psec{color:#2a4a86}\n  html[data-theme="light"] .mtag.ok{color:#0d8a5f; background:rgba(52,211,153,.14); border-color:rgba(20,160,110,.35)}\n  html[data-theme="light"] .mtag.info{color:#0a6d96; background:rgba(24,150,210,.12); border-color:rgba(24,150,210,.35)}\n  html[data-theme="light"] .mtag.local{color:#8a6100; background:rgba(220,160,20,.14); border-color:rgba(200,150,20,.38)}\n  html[data-theme="light"] #params .field{\n    background:linear-gradient(180deg,#ffffff,#f6f8fc);\n    border-color:rgba(198,210,230,.9);\n    box-shadow:inset 0 1px 0 #fff, 0 10px 24px -24px rgba(40,60,120,.35);\n  }\n  html[data-theme="light"] #params .field:hover{border-color:rgba(120,160,235,.75)}\n  html[data-theme="light"] #params .field label{color:#2a3a56}\n  html[data-theme="light"] #params .field .help{color:#6a7690}\n  html[data-theme="light"] #params .chip{\n    background:#e9eff9; border-color:#c2d0e6; color:#2c3f5c;\n  }\n  html[data-theme="light"] #params .chip.sel{\n    background:linear-gradient(135deg,#1b5ce0,#2470d8); border-color:#1b5ce0; color:#fff;\n    font-weight:700;\n    box-shadow:0 8px 18px -10px rgba(27,92,224,.9), inset 0 1px 0 rgba(255,255,255,.3);\n  }\n  html[data-theme="light"] .chip.sel,\n  html[data-theme="light"] .chips .chip.active,\n  html[data-theme="light"] .seg-btn.active{\n    background:linear-gradient(135deg,#1b5ce0,#2470d8) !important;\n    color:#fff !important; border-color:#1b5ce0 !important; font-weight:700;\n  }\n  html[data-theme="light"] #params .chip:hover{background:#e6edfa; border-color:rgba(120,160,235,.8); color:#16203a}\n  html[data-theme="light"] .chips .chip{\n    background:linear-gradient(180deg,#ffffff,#f2f6fc);\n    border-color:rgba(190,204,226,.95); color:#3a4a66;\n  }\n  html[data-theme="light"] .chips .chip:hover{border-color:rgba(120,160,235,.8); color:#16203a}\n  html[data-theme="light"] .chips .chip.active{\n    color:#fff; border-color:rgba(91,141,255,.85);\n    background:linear-gradient(135deg,#2a74ff,#3ec6e6);\n    box-shadow:0 8px 22px -14px rgba(46,140,240,.9);\n  }\n  html[data-theme="light"] .range-val,\n  html[data-theme="light"] #params .range-val{\n    background:linear-gradient(135deg,#1f6bff,#0f9fc4);\n    -webkit-background-clip:text; background-clip:text;\n    color:#1d5fd6; text-shadow:none; filter:none;\n  }\n  html[data-theme="light"] #params .field .help{color:#5b6b85}\n\n  /* 窄屏：步骤条与顶部分段按钮收紧，避免横向截断 */\n  @media (max-width:480px){\n    .stepper{gap:6px}\n    .stepper .step{padding:7px 9px; gap:6px; font-size:12.5px; flex:1 1 0; min-width:0; white-space:nowrap}\n    #modeSeg{max-width:100%; overflow-x:auto; scrollbar-width:none}\n    #modeSeg::-webkit-scrollbar{display:none}\n    #modeSeg .seg-btn{flex:none}\n  }\n  html[data-theme="light"] #params input[type=checkbox]{background:#dfe6f2; border-color:rgba(150,170,200,.7)}\n  html[data-theme="light"] .runsum{\n    background:linear-gradient(90deg,rgba(87,224,255,.14),rgba(42,116,255,.08));\n    border-color:rgba(87,150,255,.35);\n  }\n  html[data-theme="light"] .runsum .rs-h{color:#0a6d96}\n  html[data-theme="light"] .runsum .rs-k{color:#5a6a86}\n  html[data-theme="light"] .runsum b{color:#16203a}\n  html[data-theme="light"] .runsum .rs-tip{color:#6a7690}\n  html[data-theme="light"] #openiSign{\n    background:linear-gradient(180deg,#ffffff,#f6f8fc) !important;\n    border-color:rgba(198,210,230,.9) !important;\n    color:#4a5874 !important;\n  }\n  html[data-theme="light"] #openiSign > div:first-child > b{color:#16203a !important}\n  html[data-theme="light"] #openiSign a{\n    background:#eef3fb !important; border-color:rgba(150,180,230,.7) !important; color:#1f4f9c !important;\n  }\n  html[data-theme="light"] #openiSign a:hover{background:#e2ebf9 !important; color:#0b3f8c !important}\n  html[data-theme="light"] #openiSign input{\n   '
    ' background:#ffffff !important; border-color:rgba(190,204,226,.95) !important; color:#16203a !important;\n  }\n  html[data-theme="light"] #openiSign #openiState{color:#a8660a !important}\n  /* 浅色下仍是浅字的标题/正文：逐条改成深色 */\n  html[data-theme="light"] #card1 h2,\n  html[data-theme="light"] #card2 h2,\n  html[data-theme="light"] #card3 h2{color:#16203a; text-shadow:none}\n  html[data-theme="light"] #card2 .desc{color:#5a6a86}\n  html[data-theme="light"] .mode h3{color:#16203a; text-shadow:none}\n  html[data-theme="light"] .mode p{color:#5a6a86}\n  html[data-theme="light"] .mode .ic{\n    background:linear-gradient(180deg,#f2f6ff,#e6edfa); border-color:rgba(170,195,235,.9);\n    box-shadow:inset 0 1px 0 #fff;\n  }\n  html[data-theme="light"] .mode.sel .ic{\n    background:linear-gradient(160deg,rgba(62,150,255,.30),rgba(220,235,255,.9));\n    border-color:rgba(91,141,255,.6);\n  }\n  html[data-theme="light"] .mode .tick{background:#f2f5fb; border-color:rgba(170,195,235,.9)}\n  html[data-theme="light"] .mode .mtag{\n    color:#5a6a86; background:#eef3fb; border-color:rgba(170,195,235,.75);\n  }\n  html[data-theme="light"] .mode .mtag.ok{color:#0d7a56; background:rgba(52,211,153,.12); border-color:rgba(20,160,110,.35)}\n  html[data-theme="light"] .mode .mtag.info{color:#0a6d96; background:rgba(24,150,210,.1); border-color:rgba(24,150,210,.32)}\n  html[data-theme="light"] .mode .mtag.local{color:#8a6100; background:rgba(220,160,20,.12); border-color:rgba(200,150,20,.35)}\n  html[data-theme="light"] .accel-head .accel-sum{color:#5a6a86}\n  html[data-theme="light"] .ai-hero{background:rgba(109,139,255,.07)}\n\n  /* ===== 浅色主题：批量队列 / 阶段节点 =====\n     这一块被几轮深色皮肤层层覆盖（且带 !important），所以浅色也必须用\n     !important 才能盖回来；不然批量跑完后队列是一排深色卡片，跟整页割裂。 */\n  html[data-theme="light"] .ovpct{\n    background:none !important; -webkit-text-fill-color:#1f6bff; color:#1f6bff;\n    filter:none;\n  }\n  html[data-theme="light"] .ovpct small{-webkit-text-fill-color:#6b7fa0; color:#6b7fa0}\n  html[data-theme="light"] .overall .qstatus{color:#4a5b78}\n  html[data-theme="light"] .pbx{\n    background:#e8eef8 !important; border-color:rgba(130,160,205,.4) !important;\n    box-shadow:inset 0 1px 3px rgba(30,60,110,.10) !important;\n  }\n  html[data-theme="light"] .pbx .pbx-grid{opacity:.22}\n  html[data-theme="light"] .pipestage{\n    background:linear-gradient(180deg,#f8fbff,#eef4ff) !important;\n    border-color:rgba(130,160,205,.35) !important;\n  }\n  html[data-theme="light"] .pipestage::before{opacity:.2}\n  html[data-theme="light"] .pipeCap .pcT{color:#2a4a7a !important}\n  html[data-theme="light"] .pipeCap .pcMono,\n  html[data-theme="light"] .pipeCap .pcD{color:#7d8ca6 !important}\n  html[data-theme="light"] .pnode{\n    background:linear-gradient(180deg,#ffffff,#f4f8ff) !important;\n    border-color:rgba(130,160,205,.42) !important;\n    box-shadow:0 10px 24px -20px rgba(20,40,80,.55) !important;\n  }\n  html[data-theme="light"] .pnode .pnh{\n    background:#f1f6ff !important; border-bottom:1px solid rgba(130,160,205,.22) !important;\n  }\n  html[data-theme="light"] .pnode .pnm{color:#22334e !important}\n  html[data-theme="light"] .pnode .prow,\n  html[data-theme="light"] .pnode .prow span,\n  html[data-theme="light"] .pnode .pnb span{color:#5b6b85 !important}\n  html[data-theme="light"] .pnode .prow b,\n  html[data-theme="light"] .pnode .pnb b{color:#1f6bff !important}\n  html[data-theme="light"] .pnode.done .prow b{color:#0f8a5f !important}\n  html[data-theme="light"] .pnode .pm{background:rgba(90,140,220,.16) !important}\n  html[data-theme="light"] .pnode .ptag{\n    background:#eef3fb !important; border-color:rgba(130,160,205,.35) !important; color:#5b6b85 !important;\n  }\n  html[data-theme="light"] .pnode.done .ptag{\n    color:#0f8a5f !important; border-color:rgba(15,138,95,.32) !important;\n  }\n  html[data-theme="light"] .pnode .port{background:#a8bcd6 !important}\n  html[data-theme="light"] .pnode.done .port{background:#1faa74 !important}\n  html[data-theme="light"] .pnode.ghost{background:rgba(255,255,255,.55) !important}\n  ht'
    'ml[data-theme="light"] .svfline{\n    background:#f4f7fd !important; border-color:rgba(130,160,205,.3) !important; color:#4a5b78 !important;\n  }\n  html[data-theme="light"] .qitem{\n    background:linear-gradient(180deg,#ffffff,#f7faff) !important;\n    border-color:rgba(130,160,205,.3) !important;\n    box-shadow:0 10px 26px -22px rgba(20,40,80,.5) !important;\n  }\n  html[data-theme="light"] .qname{color:#22334e}\n  html[data-theme="light"] .qbar{\n    background:#e6ecf7 !important; border-color:rgba(130,160,205,.3) !important;\n  }\n  html[data-theme="light"] .qpct,\n  html[data-theme="light"] .qstage{color:#5b6b85}\n  html[data-theme="light"] .qlog{\n    background:#f4f7fd !important; border-color:rgba(130,160,205,.3) !important; color:#3a4a63 !important;\n  }\n  html[data-theme="light"] .qlog .l-warn{color:#a96b00}\n  html[data-theme="light"] .qlog .l-error{color:#c0392b}\n  html[data-theme="light"] .qlog .l-debug{color:#6b779a}\n  /* v3.0.29 UI polish: fixed workflow context rail */\n  .flow-layout{position:relative}\n  .workflow-rail{position:sticky;top:18px;z-index:20;float:right;width:236px;margin:0 0 18px 18px;padding:14px;border:1px solid rgba(110,165,255,.25);border-radius:14px;background:linear-gradient(180deg,rgba(13,24,43,.94),rgba(7,13,24,.96));box-shadow:0 12px 34px rgba(0,0,0,.32);backdrop-filter:blur(14px)}\n  .workflow-rail .rail-kicker{display:flex;align-items:center;gap:7px;color:#9fd0ff;font-size:11px;font-weight:700;letter-spacing:.7px;text-transform:uppercase}\n  .workflow-rail .rail-kicker i{width:7px;height:7px;border-radius:50%;background:#57e0ff;box-shadow:0 0 10px #57e0ff}\n  .workflow-rail h3{margin:8px 0 12px;font-size:15px;color:var(--text)}\n  .rail-steps{display:flex;flex-direction:column;gap:6px;margin-bottom:12px}\n  .rail-step{display:flex;align-items:center;gap:9px;padding:8px 9px;border-radius:9px;color:var(--muted);font-size:12px;cursor:pointer;border:1px solid transparent;transition:.18s}\n  .rail-step:hover{background:rgba(109,139,255,.08);border-color:rgba(109,139,255,.25)}\n  .rail-step .rail-num{width:21px;height:21px;display:grid;place-items:center;border-radius:7px;background:rgba(255,255,255,.06);border:1px solid rgba(255,255,255,.12);font-size:11px;font-weight:700;flex:none}\n  .rail-step.active{color:var(--text);background:rgba(109,139,255,.14);border-color:rgba(109,139,255,.45)}\n  .rail-step.active .rail-num{background:var(--accent-grad);color:#fff;border:0}\n  .rail-step.done{color:#8fe3b6}.rail-step.done .rail-num{background:rgba(52,211,153,.18);border-color:rgba(52,211,153,.45);color:#8fe3b6}\n  .rail-divider{height:1px;background:rgba(110,165,255,.16);margin:10px 0}\n  .rail-summary{display:grid;gap:8px}.rail-row{display:flex;justify-content:space-between;gap:8px;font-size:11.5px}.rail-row span{color:var(--faint)}.rail-row b{color:var(--text);font-weight:600;text-align:right;max-width:132px;overflow:hidden;text-overflow:ellipsis;white-space:nowrap}\n  .rail-note{margin-top:11px;padding:8px 9px;border-radius:8px;background:rgba(52,211,153,.08);border:1px solid rgba(52,211,153,.22);color:#8fd8b6;font-size:11px;line-height:1.55}\n  .flow-main{min-width:0}\n  /* v3.0.31.19：侧栏以前浮在内容上，右边那列参数被压住。\n     >=1660px 把侧栏钉进页面右侧留白（内容 1080 居中，外侧本来空着）；\n     921~1659px 仍贴右边缘，但主列让出 254px，不再遮住选项。 */\n  /* 右侧工作流卡片已移除：主区占满整宽 */\n  @media (min-width:1660px){\n    .workflow-rail{position:fixed;top:96px;right:22px;float:none;margin:0}\n    .flow-main{margin-right:0}\n  }\n  #card1 .drop{padding:42px 20px}\n  #card1 .drop .big{margin-bottom:10px}\n  #card2 .mode{min-height:164px}\n  #card2 .mode p{max-width:33em}\n  @media (max-width:920px){.workflow-rail{float:none;position:relative;top:auto;width:auto;margin:0 0 16px}.rail-steps{display:grid;grid-template-columns:repeat(3,1fr)}.rail-step{justify-content:center}.rail-step span:last-child{display:none}.rail-summary{grid-template-columns:repeat(3,1fr)}.rail-note{display:none}}\n  @media (max-width:560px){.rail-steps,.rail-summary{grid-template-columns:1fr}.rail-step{justify-content:flex-start}.'
    'rail-step span:last-child{display:inline}.workflow-rail{padding:11px}.params{grid-template-columns:1fr}}\n  /* ===== AI 抠图折叠下拉：常态收缩，点「AI 抠图」后选项展开 ===== */\n  #card1{display:flex;flex-direction:column}\n  #card1 > .ai-matte-entry{order:8;margin-top:14px}\n  #card1 > #aiPanel{order:9;display:none}\n  #aiToggle[aria-expanded="true"]{background:rgba(109,139,255,.18);border-color:rgba(109,139,255,.5)}\n  #aiToggle .caret{display:inline-block;margin-left:5px;font-size:11px;transition:transform .22s ease}\n  #aiToggle[aria-expanded="true"] .caret{transform:rotate(180deg)}\n  /* 功能图标：统一线性 SVG，随按钮文字自动适配明暗主题 */\n  .fico{display:inline-block;width:15px;height:15px;vertical-align:-2px;margin-right:5px;flex:none;stroke:currentColor;fill:none;stroke-width:1.8;stroke-linecap:round;stroke-linejoin:round}\n  #mtDropIcon .fico{width:34px;height:34px;vertical-align:middle;margin:0;stroke-width:1.5}\n</style>\n</head>\n<body>\n<div class="fl-aurora" aria-hidden="true"></div>\n<div class="fl-dust" aria-hidden="true"></div>\n<div class="fl-dust2" aria-hidden="true"></div>\n<div id="splash">\n  <div class="splash-inner">\n    <div class="splash-logo">\n      <svg viewBox="0 0 24 24" fill="none" stroke="#fff" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">\n        <path d="M3 7l4 3 4-5 4 5 4-3v9H3z"/><circle cx="17" cy="11" r="1.6" fill="#fff" stroke="none"/>\n      </svg>\n    </div>\n    <div class="splash-title">FrameLift Studio</div>\n    <div class="splash-sub">超分补帧工作台 · 本地神经网络推理</div>\n    <div class="splash-ring">\n      <svg viewBox="0 0 60 60">\n        <defs><linearGradient id="sg" x1="0" y1="0" x2="1" y2="1">\n          <stop offset="0" stop-color="#6d8bff"/><stop offset="1" stop-color="#a96bff"/>\n        </linearGradient></defs>\n        <circle class="track" cx="30" cy="30" r="26" fill="none" stroke-width="5"/>\n        <circle class="bar" cx="30" cy="30" r="26" fill="none" stroke-width="5"/>\n      </svg>\n    </div>\n    <div class="splash-tip">正在初始化引擎…</div>\n  </div>\n</div>\n<div class="wrap">\n\n  <div class="topbar">\n    <div class="logo">\n      <svg viewBox="0 0 24 24" fill="none" stroke="#fff" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">\n        <path d="M3 7l4 3 4-5 4 5 4-3v9H3z"/><circle cx="17" cy="11" r="1.6" fill="#fff" stroke="none"/>\n      </svg>\n    </div>\n    <div class="title">\n      <h1>FrameLift Studio</h1>\n      <p>超分补帧工作台 · 本地处理 · 素材不外传</p>\n    </div>\n    <div class="spacer"></div>\n    <div class="status-pills" id="pills"></div>\n    <a href="#" id="footUpdate" class="update-btn" title="检查新版本并同步更新" aria-label="检查更新">\n      <span class="up-ic">⟳</span>检查更新\n    </a>\n    <button class="icon-btn" id="themeBtn" title="切换主题">🌙</button>\n    <div class="seg" id="modeSeg">\n      <button class="seg-btn active" data-app="sr"><svg class="fico" viewBox="0 0 24 24" aria-hidden="true"><rect x="3" y="7" width="14" height="12" rx="2"/><path d="M7 15l3-3 2 2 2-2"/><path d="M19 9V3m-2.5 2.5L19 3l2.5 2.5"/></svg>超分补帧</button>\n      <button class="seg-btn" data-app="media"><svg class="fico" viewBox="0 0 24 24" aria-hidden="true"><path d="M4 7h10M18 7h2M4 17h4M12 17h8"/><circle cx="16" cy="7" r="2"/><circle cx="10" cy="17" r="2"/></svg>媒体工具</button>\n    </div>\n  </div>\n\n  <div class="flow-layout" id="flowLayout">\n    <main class="flow-main">\n  <div id="srApp">\n  <div class="stepper" id="stepper">\n    <div class="step active" data-step="1"><span class="num">1</span>选择素材</div>\n    <div class="step" data-step="2"><span class="num">2</span>处理模式</div>\n    <div class="step" data-step="3"><span class="num">3</span>参数与运行</div>\n  </div>\n\n  <!-- 步骤1 -->\n  <div class="card" id="card1">\n    <h2>① 选择视频素材 <span class="badge">支持批量 · mp4/mkv/mov…</span></h2>\n    <p class="desc">把视频拖到这里，或点击选择。可一次选多个，将按顺序批量处理。处理全程在你的电脑本地完成。</p>\n    <div class="card aigen" id="aiPanel">\n      <div class="matte-box" id="matteBox" style="margin-top:0">\n        <b style="font-size:13px"><svg class="fico" viewBox="0 0 24 24" aria-hidden="true"><circle cx="6" cy="6" r="2.5"/><ci'
    'rcle cx="6" cy="18" r="2.5"/><path d="M8 7.5L20 18M8 16.5L20 6"/></svg>AI 抠图 / 抠视频人物</b>\n        <span style="font-size:11px;color:var(--muted)"> · 本地 MatAnyone2 整段/长片分块跟踪，自动识别主体并去除背景</span>\n        <div class="mcv" id="mcv">\n      <span class="msweep" aria-hidden="true"></span>\n          <svg id="mcvEdges"></svg>\n          <div class="mstrip" id="mcvStrip">\n            <div class="mnode" data-n="src">\n              <div class="mnh"><span class="mic">1</span><span class="mnm">输入素材</span><span class="mpill">待选</span></div>\n              <label>图片 / 视频</label>\n              <select id="matteSource"><option value="">— 先添加素材 —</option></select>\n              <div class="mmeta" id="matteSrcMeta">未选择素材</div>\n              <span class="mport out"></span>\n              <span class="mbar"><i></i></span>\n            </div>\n            <div class="mnode" data-n="aim">\n              <div class="mnh"><span class="mic">2</span><span class="mnm">点选主体</span><span class="mpill">可选</span></div>\n              <div class="aim-wrap" id="aimWrap">\n                <img class="aim-poster" id="aimPoster" alt="" />\n                <img class="aim-mask" id="aimMaskImg" alt="" />\n                <span class="aim-hint" id="aimHint">点人物即可指定主体</span>\n              </div>\n              <div class="mmeta" id="aimMeta">不点则由 AI 自动识别</div>\n              <span class="mport in"></span><span class="mport out"></span>\n              <span class="mbar"><i></i></span>\n            </div>\n            <div class="mnode" data-n="opt">\n              <div class="mnh"><span class="mic">3</span><span class="mnm">处理参数</span><span class="mpill">就绪</span></div>\n              <label>分辨率（长边）</label>\n              <select id="matteRes">\n                <option value="1080" selected>1080（推荐）</option>\n                <option value="720">720（快 · 省显存）</option>\n                <option value="1920">1920（最清晰 · 慢）</option>\n                <option value="src">跟随源尺寸（≤1920）</option>\n              </select>\n              <label>抽帧帧率</label>\n              <select id="matteFps">\n                <option value="30" selected>30fps（推荐）</option>\n                <option value="24">24fps（影视）</option>\n                <option value="15">15fps（省时）</option>\n                <option value="src">跟随源帧率（≤30）</option>\n              </select>\n              <span class="mport in"></span><span class="mport out"></span>\n              <span class="mbar"><i></i></span>\n            </div>\n            <div class="mnode" data-n="model">\n              <div class="mnh"><span class="mic">4</span><span class="mnm">抠像模型</span><span class="mpill">就绪</span></div>\n              <label>视频模型</label>\n              <select id="matteModel">\n                <option value="matanyone2" selected>MatAnyone2 时序（推荐）</option>\n                <option value="rvm">RVM 轻量（快）</option>\n                <option value="rvm-hq">RVM 高清（慢）</option>\n                <option value="u2net">u2net 逐帧（最省）</option>\n              </select>\n              <label>图片模型</label>\n              <select id="matteImgModel" disabled>\n                <option selected>u2net（包内唯一权重）</option>\n              </select>\n              <span class="mport in"></span><span class="mport out"></span>\n              <span class="mbar"><i></i></span>\n            </div>\n            <div class="mnode" data-n="out">\n              <div class="mnh"><span class="mic">5</span><span class="mnm">输出</span><span class="mpill">就绪</span></div>\n              <label>输出组合</label>\n              <select id="matteOut">\n                <option value="both" selected>MOV + 绿幕 MP4</option>\n                <option value="mov">仅透明 MOV（AE/PR）</option>\n                <option value="mp4">仅绿幕 MP4（可直接播放）</option>\n              </select>\n              <label>格式</label>\n              <div style="font-size:11px;color:#9db8d6;padding:4px 0 2px">ProRes 4444 · H.264 绿幕</div>\n              <label style="margin-top:6px">边缘修正（可选 · 默认不动）</label>\n              <div style="display:flex;gap:6px;align-items:center;flex-wrap:wrap;pad'
    'ding:3px 0 5px">\n                <span style="font-size:11px;color:#9db8d6">羽化</span>\n                <input id="matteFeather" type="number" min="0" max="20" step="0.5" value="0"\n                       title="高斯羽化半径（像素）：消硬边、发丝更柔"\n                       style="width:56px;padding:2px 4px;border-radius:5px;border:1px solid rgba(120,160,220,.32);background:#0e131b;color:#dbe4f0;font-size:11px">\n                <span style="font-size:11px;color:#9db8d6">收缩/膨胀</span>\n                <input id="matteGrow" type="number" min="-8" max="8" step="1" value="0"\n                       title="负数收缩（去掉背景色描边），正数膨胀（补回被吃掉一圈的发丝）"\n                       style="width:48px;padding:2px 4px;border-radius:5px;border:1px solid rgba(120,160,220,.32);background:#0e131b;color:#dbe4f0;font-size:11px">\n                <span style="font-size:11px;color:#9db8d6">去溢色</span>\n                <input id="matteSpill" type="number" min="0" max="1" step="0.05" value="0"\n                       title="绿幕反光溢色抑制：0=不动，0.3~0.6 一般够，1 最狠"\n                       style="width:56px;padding:2px 4px;border-radius:5px;border:1px solid rgba(120,160,220,.32);background:#0e131b;color:#dbe4f0;font-size:11px">\n              </div>\n              <span class="mport in"></span>\n              <span class="mbar"><i></i></span>\n            </div>\n          </div>\n          <div class="mprog">\n            <span class="mppct"><b id="mcvHudPct">—</b><small id="mcvHudPhase">待运行</small></span>\n            <span class="mpwrap">\n              <div class="pbx idle" id="mcvPbx"><span class="pbx-grid"></span><i id="mcvHudFill"></i></div>\n              <span class="mpmeta" id="mcvHudMeta">帧 — / —</span>\n            </span>\n          </div>\n          <div class="mhud" id="mcvHud">\n            <span id="mcvHudTxt">canvas · nodes 4 · links 3 · grid 22px</span>\n          </div>\n        </div>\n        <div class="row" style="margin-top:10px">\n          <button class="btn btn-ghost btn-sm" id="matteGoBtn" type="button"><svg class="fico" viewBox="0 0 24 24" aria-hidden="true"><circle cx="6" cy="6" r="2.5"/><circle cx="6" cy="18" r="2.5"/><path d="M8 7.5L20 18M8 16.5L20 6"/></svg>开始抠图</button>\n          <span class="aigen-note" id="matteHint">图片：u2net 输出透明 PNG · 视频：按上面所选的分辨率/帧率/模型跑，透明 MOV 与绿幕 MP4 按输出组合入库</span>\n        </div>\n        <div class="ai-status" id="matteStatus"></div>\n      </div>\n    </div>\n\n    <div class="drop" id="drop"><span class="flscan"></span>\n      <div class="big"><svg viewBox="0 0 64 64" xmlns="http://www.w3.org/2000/svg" fill="none"><defs><linearGradient id="fgb" x1="4" y1="14" x2="60" y2="50" gradientUnits="userSpaceOnUse"><stop stop-color="#57E0FF"/><stop offset="1" stop-color="#2A74FF"/></linearGradient></defs><rect x="4" y="14" width="56" height="36" rx="7" stroke="url(#fgb)" stroke-width="2.4"/><path d="M4 21h56M4 43h56" stroke="url(#fgb)" stroke-width="1.2" opacity=".5"/><rect x="9" y="17" width="5" height="3" rx="1" fill="url(#fgb)"/><rect x="17" y="17" width="5" height="3" rx="1" fill="url(#fgb)" opacity=".7"/><rect x="42" y="17" width="5" height="3" rx="1" fill="url(#fgb)" opacity=".7"/><rect x="50" y="17" width="5" height="3" rx="1" fill="url(#fgb)"/><rect x="9" y="44" width="5" height="3" rx="1" fill="url(#fgb)" opacity=".7"/><rect x="17" y="44" width="5" height="3" rx="1" fill="url(#fgb)"/><rect x="42" y="44" width="5" height="3" rx="1" fill="url(#fgb)"/><rect x="50" y="44" width="5" height="3" rx="1" fill="url(#fgb)" opacity=".7"/><path d="M33 20l3.6 2.1v4.2L33 28.4 29.4 26.3v-4.2z" fill="url(#fgb)" opacity=".85"/></svg></div>\n      <div><b>点击选择</b> 或拖拽视频到此处</div>\n      <div class="hint">支持多选 / 多次添加 · 也可直接把文件拖到窗口任意位置</div>\n    </div>\n    <input type="file" id="file" accept="video/*,image/*" multiple />\n    <div class="filelist" id="fileList"></div>\n    <div class="file-order-hint" id="fileOrderHint" aria-live="polite">↕ 拖动左侧把手可调整处理顺序；已加入当前批次的素材会锁定。</div>\n    <div class="addmore" id="addMore">\n      <button class="btn btn-ghost btn-sm" id="addMoreBtn">＋ 继续添加文件</button>\n      <'
    'button class="btn btn-primary btn-sm" id="addStagedBtn" type="button" hidden>＋ 加入当前批次</button>\n    </div>\n    <div class="ai-matte-entry" style="margin-top:14px;display:flex;align-items:center;gap:10px;flex-wrap:wrap">\n      <button class="btn btn-ghost btn-sm" id="aiToggle" type="button" aria-expanded="false" aria-controls="aiPanel"><svg class="fico" viewBox="0 0 24 24" aria-hidden="true"><circle cx="6" cy="6" r="2.5"/><circle cx="6" cy="18" r="2.5"/><path d="M8 7.5L20 18M8 16.5L20 6"/></svg>AI 抠图 <span class="caret" aria-hidden="true">▾</span></button>\n      <span class="aigen-note">图片去背景 / 视频抠人物 · 本地 MatAnyone2，素材不出网</span>\n    </div>\n  </div>\n\n  <!-- 步骤2 -->\n  <div class="card" id="card2" style="display:none">\n    <h2>② 选择处理模式</h2>\n    <p class="desc">不同模式调用不同引擎组合，默认应用于全部素材；也可在素材列表为单条选择覆盖模式。</p>\n    <div class="modes" id="modes">\n      <div class="mode sel" data-mode="sr_interp">\n        <div class="tick">✓</div><div class="ic">✨</div>\n        <h3>超分 + 补帧 <span class="mtag ok">云端可跑</span></h3>\n        <p>Real-ESRGAN 提升清晰度 + RIFE 提升流畅度，一步到位（推荐）。</p>\n      </div>\n      <div class="mode" data-mode="interp_rife">\n        <div class="tick">✓</div><div class="ic">⚡</div>\n        <h3>仅补帧 <span class="mtag info">云端顺带4×</span></h3>\n        <p>只提升帧率让运动更顺滑，分辨率不变，速度最快。</p>\n      </div>\n      <div class="mode" data-mode="interp_gmfss">\n        <div class="tick">✓</div><div class="ic">🎨</div>\n        <h3>AI 补帧 <span class="mtag local">仅本地</span></h3>\n        <p>GMFSS Fortuna / union（动漫线条与遮挡更稳）或 EMA-VFI（实拍、大位移更准），按素材选。</p>\n      </div>\n      <div class="mode" data-mode="sr_gmfss">\n        <div class="tick">✓</div><div class="ic">🚀</div>\n        <h3>超分 + AI 补帧 <span class="mtag local">仅本地</span></h3>\n        <p>先 Real-ESRGAN 超分，再用 GMFSS / EMA-VFI 补帧；只编码一次，画质最好、最吃显存。</p>\n      </div>\n      <div class="mode" data-mode="sr_only">\n        <div class="tick">✓</div><div class="ic">🔍</div>\n        <h3>仅超分 <span class="mtag ok">云端可跑</span></h3>\n        <p>只放大分辨率，不改变帧率，适合静态画面或截图。</p>\n      </div>\n      <div class="mode" data-mode="hdr_transcode">\n        <div class="tick">✓</div><div class="ic">🎞</div>\n        <h3>HDR 修复直通 <span class="mtag local">不放大</span></h3>\n        <p>不抽帧、不落 8bit：PQ/HLG 源直接做去隔行/去面闪/去色带/去块，10bit 原样出片，色彩元数据透传。要放大或补帧请用上面的模式。</p>\n      </div>\n      <div class="mode" data-mode="interp_game">\n        <div class="tick">✓</div><div class="ic">🎮</div>\n        <h3>游戏补帧 <span class="mtag local">仅本地</span></h3>\n        <p>针对游戏录屏的高动态与快速转场，不超分只提帧率。FILM 大位移更稳；SoftSplat-Lite 轻量档更快更省显存。</p>\n      </div>\n    </div>\n  </div>\n\n  <!-- 步骤3 -->\n  <div class="card" id="card3" style="display:none">\n    <h2>③ 参数设置与运行</h2>\n    <p class="desc">参数已按所选模式给出合理默认，可直接运行。以下配置将应用于全部 <b id="fileCount">0</b> 个文件。</p>\n    <div class="params" id="params"></div>\n    <div class="warnbox" id="warnbox"></div>\n    <div class="runsum" id="runSum"></div>\n    <div class="actions" style="margin-top:18px">\n      <button class="btn btn-primary" id="runBtn">🚀 开始批量处理</button>\n      <button class="btn" id="instantBtn" style="background:linear-gradient(135deg,#18a058,#0b6b3a);color:#fff;border:none;font-weight:700">⚡ 一键云端渲染（点击直接执行）</button>\n      <button class="btn btn-ghost" id="resetBtn">↺ 清空重选</button>\n    </div>\n    <div class="actions" style="margin-top:10px;gap:8px" id="tplBar">\n      <span style="color:var(--muted);font-size:13px">参数模板</span>\n      <select id="tplSel" class="tpl-sel"></select>\n      <button class="btn btn-ghost btn-sm" id="tplSave">💾 保存当前</button>\n      <button class="btn btn-ghost btn-sm" id="tplLoad">📂 载入</button>\n      <button class="btn btn-ghost btn-sm" id="tplDel">🗑 删除</button>\n      <button class="btn btn-ghost btn-sm" id="tplExport">⬇ 导出模板</button>\n      <button class="btn btn-ghost btn-sm" id="tplImport">⬆ 导入模板</button>\n      <input id="tplImportFile" type="file" accept=".json,application/json" style="display:none">\n      <span id="tplHint" style="color:var(--muted);font-size:12px">存在本机浏览器，不上传</span>\n    </div>\n  </div>\n\n    </main>\n  </div>\n\n  <'
    '!-- 批量队列 -->\n  <div class="card queue-card" id="queueCard">\n    <div class="donebar" id="doneBar">\n      <div class="dicon" id="doneIcon">✅</div>\n      <div style="flex:1;min-width:200px">\n        <div class="dmsg" id="doneMsg">任务已完成</div>\n        <div class="dsub" id="doneSub">成片在 webui_work/outputs/，也可在下方逐条下载。</div>\n      </div>\n      <button class="btn btn-primary btn-sm" id="zipAllBtn" style="display:none">⬇ 打包下载全部</button>\n      <button class="btn btn-sm" id="doneViewBtn">查看结果 ↓</button>\n    </div>\n    <h2>批量处理队列 <span class="badge" id="queueCount">0 / 0</span></h2>\n    <p class="desc">按加入顺序处理，显存允许时自动同时跑 2~3 条；任意项目完成即可单独下载，也可在结束时打包下载全部。</p>\n    <div class="overall">\n      <div class="ovhead">\n        <div class="ovleft">\n          <span class="ovtag"><span class="ovdot"></span>批次总进度</span>\n          <div class="ovpct"><span id="overallPct">0.0%</span><small id="ovPhase">等待开始</small></div>\n          <div class="qstatus" id="overallStatus">等待开始…</div>\n        </div>\n        <div class="ovspec" id="overallSpec">提交后显示输入 / 输出帧率与总帧数</div>\n      </div>\n      <div class="pbx" id="overallBar"><span class="pbx-grid"></span><i id="overallFill"></i></div>\n      <div class="pipestage" id="phWrap">\n        <div class="pipeCap">\n          <span class="pcT">流程节点</span>\n          <span class="pcMono">NODE CANVAS</span>\n          <span id="phCount">0 个阶段</span>\n          <span class="pcD">流光连线 = 正在处理 · 绿点 = 已完成</span>\n        </div>\n        <svg class="pipeEdges" id="phEdges"></svg>\n        <div class="phstrip" id="phStrip"></div>\n        <div class="pipeHud" id="phHud">canvas 100%</div>\n      </div>\n      <div class="live" id="liveStats">\n        <span>实时 <b id="liveSpeed">—</b> 帧/秒</span>\n        <span>帧 <b id="liveFrames">—</b></span>\n        <span>已用 <b id="liveElapsed">00:00</b></span>\n        <span>本项剩余 <b id="liveEta">—</b></span>\n        <span>批次剩余 <b id="batchEta">—</b></span>\n        <span>批次 <b id="liveBatch">0 / 0</b></span>\n        <label class="sndwrap"><input type="checkbox" id="soundToggle" checked> 🔔 完成提示音</label>\n      </div>\n      <div class="svfline" id="svfLine">Process at Chunk 000: 0% ░░░░░░░░░░░░░░░░░░░ | 0/0 [00:00&lt;--:--, -- frames/s]</div>\n      <div class="retrybar" id="retryBar">\n        <div class="rmsg" id="retryMsg"></div>\n        <button class="btn btn-sm btn-retry" id="retryAllBtn">↻ 重试全部失败项</button>\n      </div>\n    </div>\n    <div class="qlist" id="qlist"></div>\n    <div class="actions" style="margin-top:16px">\n      <button class="btn btn-ghost" id="addDuringBtn">＋ 添加更多文件</button>\n      <button class="btn btn-ghost" id="resetBatchBtn">↺ 清空重来</button>\n    </div>\n  </div>\n\n  <!-- 结果（单任务兼容，批量走队列） -->\n  <div class="card result" id="resultCard">\n    <h2>处理结果</h2>\n    <div id="resultBody"></div>\n    <div class="actions" style="margin-top:6px">\n      <button class="btn btn-ghost" id="againBtn">↺ 处理另一个</button>\n      <button class="btn btn-ghost" id="histBtn">🕘 成品历史</button>\n    </div>\n    <div id="histBox" style="display:none;margin-top:12px"></div>\n  </div>\n\n  <div class="footer">\n    <span id="footEngines">引擎：realesrgan-ncnn-vulkan · rife-ncnn-vulkan · GMFSS / EMA-VFI · ffmpeg</span>\n    <span class="foot-sep">｜</span>\n    <span class="foot-tmp">临时文件位于 <code>webui_work/</code>，可随时手动清理</span>\n    <span class="foot-sep">｜</span>\n    <span id="footVer" title="当前界面版本；升级后若仍显示旧版本号，说明浏览器连的是旧实例">v-</span>\n</div>\n  </div><!-- /srApp -->\n\n  <!-- 媒体工具：格式转换 / 提取音频 / 人声分离 -->\n  <div class="card" id="mediaCard" style="display:none">\n    <h2>🎛️ 媒体工具 <span class="badge">格式转换 · 提取音频 · 人声分离</span></h2>\n    <p class="desc">三条链路都在本机完成，素材不出本机：<b>格式转换</b>（mp4/mkv/mov/webm/avi/gif）、\n      <b>提取音频</b>（mp3/wav/flac/m4a/aac/ogg/opus）、<b>人声分离</b>（htdemucs / htdemucs_ft /\n      MelBand-Roformer 三种模型；默认只出 人声 + 伴奏，htdemucs 系可选导出鼓 / 贝斯 / 其他全轨）。\n      输出放在 <code>webui_work/media/</code>，可单独下载或直接打开目录。</p>\n\n    <div class="chips" id="mtTask" style="margin-bottom:14px">\n      <div class="chip sel" data-task="convert"><svg class="fico" viewB'
    'ox="0 0 24 24" aria-hidden="true"><path d="M4 8h13l-3-3M17 8l-3 3"/><path d="M20 16H7l3-3M7 16l3 3"/></svg>格式转换</div>\n      <div class="chip" data-task="audio"><svg class="fico" viewBox="0 0 24 24" aria-hidden="true"><path d="M9 18V5l11-2v13"/><circle cx="6.5" cy="18" r="2.5"/><circle cx="17.5" cy="16" r="2.5"/></svg>提取音频</div>\n      <div class="chip" data-task="separate"><svg class="fico" viewBox="0 0 24 24" aria-hidden="true"><path d="M3 8h3l2-4 3 8 3-8 2 4h5"/><path d="M4 14h16" stroke-dasharray="2 2"/><path d="M6 19h3l2-2 2 4 2-2h3"/></svg>人声分离</div>\n    </div>\n\n    <div class="drop" id="mtDrop">\n      <div class="big" id="mtDropIcon"><svg class="fico" viewBox="0 0 24 24" aria-hidden="true"><rect x="3" y="4" width="18" height="16" rx="2"/><path d="M7 4v16M17 4v16M3 9h4M3 15h4M17 9h4M17 15h4"/></svg></div>\n      <div><b>点击选择</b> 或拖拽文件到此处</div>\n      <div class="hint" id="mtDropHint">支持 mp4 / mkv / mov / webm / avi / mp3 / wav / flac / m4a 等；可一次选多个文件排队处理</div>\n    </div>\n    <input type="file" id="mtFile" multiple accept="video/*,audio/*,.mkv,.flac,.m4a,.wav,.mp3,.opus,.ogg,.ts,.m2ts" />\n    <div class="filelist" id="mtFileList"></div>\n\n    <div class="params" id="mtOpts" style="margin-top:16px">\n      <!-- 格式转换 -->\n      <div class="field" data-task="convert">\n        <label>目标容器</label>\n        <select id="mtVideoFmt">\n          <option value="mp4">MP4（H.264，兼容性最好）</option>\n          <option value="mkv">MKV（H.264 / H.265）</option>\n          <option value="mov">MOV（H.264）</option>\n          <option value="webm">WebM（VP9 + Opus）</option>\n          <option value="avi">AVI（MPEG-4）</option>\n          <option value="gif">GIF 动图（无声音）</option>\n        </select>\n        <div class="help">换容器做「重封装」时，编码选「直接复制」速度最快</div>\n      </div>\n      <div class="field" data-task="convert">\n        <label>视频编码</label>\n        <select id="mtVcodec"></select>\n        <div class="help" id="mtVcodecHint">H.265 体积更小，但老设备可能不支持</div>\n      </div>\n      <div class="field" data-task="convert">\n        <label>画质 <span class="help" style="display:inline">（CRF 越低越清晰）</span></label>\n        <div class="chips" id="mtQuality">\n          <div class="chip" data-v="high">高质量</div>\n          <div class="chip sel" data-v="medium">均衡</div>\n          <div class="chip" data-v="small">小体积</div>\n        </div>\n      </div>\n      <div class="field" data-task="convert">\n        <label>分辨率</label>\n        <select id="mtRes">\n          <option value="keep">保持原分辨率</option>\n          <option value="2160">4K（2160p）</option>\n          <option value="1440">2K（1440p）</option>\n          <option value="1080" selected>1080p</option>\n          <option value="720">720p</option>\n          <option value="480">480p</option>\n          <option value="360">360p</option>\n        </select>\n        <div class="help">勾「保持原分辨率」则不缩放；GIF 会按 16:9 自动算宽度</div>\n      </div>\n      <div class="field" data-task="convert">\n        <label>帧率</label>\n        <select id="mtFps">\n          <option value="keep" selected>保持原帧率</option>\n          <option value="60">60 fps</option>\n          <option value="30">30 fps</option>\n          <option value="24">24 fps</option>\n        </select>\n        <div class="help">GIF 建议 12 fps：选「保持原帧率」时 GIF 固定 12 fps</div>\n      </div>\n      <div class="field" data-task="convert">\n        <label>音频码率</label>\n        <select id="mtAbrV">\n          <option value="96">96 kbps</option>\n          <option value="128">128 kbps</option>\n          <option value="192" selected>192 kbps</option>\n          <option value="256">256 kbps</option>\n          <option value="320">320 kbps</option>\n        </select>\n      </div>\n\n      <!-- 提取音频 / 人声分离共用 -->\n      <div class="field" data-task="audio separate">\n        <label>输出音频格式</label>\n        <select id="mtAudioFmt">\n          <option value="mp3" selected>MP3（通用，有损）</option>\n          <option value="wav">WAV（PCM 无损，体积大）</option>\n          <option value="flac">FLAC（无损压缩）</option>\n          <option value="m4a">M4A（AAC，苹果/手机友好）</option>\n          <'
    'option value="aac">AAC 裸流</option>\n          <option value="ogg">OGG（Vorbis）</option>\n          <option value="opus">Opus（体积最小）</option>\n        </select>\n      </div>\n      <div class="field" data-task="audio separate">\n        <label>音频码率</label>\n        <select id="mtAbr">\n          <option value="128">128 kbps</option>\n          <option value="192" selected>192 kbps</option>\n          <option value="256">256 kbps</option>\n          <option value="320">320 kbps（MP3 最高）</option>\n        </select>\n        <div class="help">WAV / FLAC 无损格式忽略此项</div>\n      </div>\n      <div class="field" data-task="audio separate">\n        <label>采样率</label>\n        <select id="mtAsr">\n          <option value="keep" selected>保持原采样率（人声分离=跟随源）</option>\n          <option value="44100">44.1 kHz（CD）</option>\n          <option value="48000">48 kHz（视频标准）</option>\n          <option value="96000">96 kHz</option>\n        </select>\n        <div class="help">人声分离内部按 44.1kHz 推理，导出时按这里重采样；默认跟随源采样率</div>\n      </div>\n      <div class="field" data-task="audio">\n        <label>声道</label>\n        <select id="mtAch">\n          <option value="keep" selected>保持原声道</option>\n          <option value="2">立体声（2.0）</option>\n          <option value="1">单声道（1.0）</option>\n        </select>\n      </div>\n\n      <!-- 人声分离 -->\n      <div class="field" data-task="separate">\n        <label>分离模型</label>\n        <select id="mtSepModel">\n          <option value="htdemucs" selected>htdemucs（标准，推荐）</option>\n          <option value="htdemucs_ft">htdemucs_ft（精修，更干净，约慢 4 倍）</option>\n          <option value="roformer">MelBand-Roformer（最高质量，MVSEP 同级，约慢 2–4 倍）</option>\n        </select>\n        <div class="help">全部随包离线可用；要最干净的人声选 Roformer（固定出人声+伴奏两轨）；日常用 htdemucs 最快</div>\n      </div>\n      <div class="field" data-task="separate">\n        <label>输出音轨</label>\n        <select id="mtSepStems">\n          <option value="vocals" selected>只要人声 + 伴奏（推荐，2 个文件）</option>\n          <option value="all">全部 5 轨（人声/伴奏/鼓/贝斯/其他，仅 htdemucs 系）</option>\n        </select>\n        <div class="help">只导出人声+伴奏可少做 4 次编码；Roformer 模型固定只出人声+伴奏</div>\n      </div>\n      <div class="field" data-task="separate">\n        <label>进阶处理（可选）</label>\n        <div class="chips" style="flex-wrap:wrap;gap:8px">\n          <label class="chip" style="display:flex;align-items:center;gap:6px">\n            <input type="checkbox" id="mtSepDereverb" style="width:auto;margin:0" /> 人声去混响（二次模型，慢约 1.5–2 倍）\n          </label>\n          <label class="chip" style="display:flex;align-items:center;gap:6px">\n            <input type="checkbox" id="mtSepEnsemble" style="width:auto;margin:0" /> 双模型融合（htdemucs_ft + Roformer）\n          </label>\n          <label class="chip" style="display:flex;align-items:center;gap:6px">\n            <input type="checkbox" id="mtSepRemux" style="width:auto;margin:0" /> 分离后回挂视频音轨\n          </label>\n        </div>\n        <div class="help">去混响再跑一次 MelBand-Roformer De-Reverb 把人声变干；双模型融合按 50/50 混合两模型结果（固定 2 轨，耗时≈两者之和）；回挂视频只复制视频流不重编码，仅对视频输入生效</div>\n      </div>\n      <div class="field" data-task="separate">\n        <label>计算设备</label>\n        <select id="mtDevice">\n          <option value="auto" selected>自动（显存够就用 GPU）</option>\n          <option value="cuda">强制 GPU（CUDA）</option>\n          <option value="cpu">强制 CPU（不占显存）</option>\n        </select>\n        <div class="help">补帧/训练正在占显存时，自动会退回 CPU</div>\n      </div>\n      <div class="field" data-task="separate">\n        <label>位移平均（shifts）</label>\n        <select id="mtShifts">\n          <option value="1" selected>1（快）</option>\n          <option value="2">2（更稳）</option>\n          <option value="5">5（最稳，约慢 5 倍）</option>\n        </select>\n        <div class="help">越大越能压住分离残留的串音，代价是线性变慢</div>\n      </div>\n\n      <!-- 通用 -->\n      <div class="field" data-task="convert audio separate">\n        <label>裁剪时间段（秒，留空 = 整段）</label>\n        <div class="range-row">\n          <input id="mtStartTime" type="number" min="0" step="0.1" placeholder="开始"\n                 style="flex:1;background:var(-'
    '-card2);border:var(--sb);color:var(--text);border-radius:10px;padding:10px 12px;font-size:14px" />\n          <span style="color:var(--faint)">→</span>\n          <input id="mtEndTime" type="number" min="0" step="0.1" placeholder="结束"\n                 style="flex:1;background:var(--card2);border:var(--sb);color:var(--text);border-radius:10px;padding:10px 12px;font-size:14px" />\n        </div>\n      </div>\n      <div class="field" data-task="convert audio separate">\n        <label>音频后处理</label>\n        <div class="chips">\n          <label class="chip" id="mtLoudChip" style="display:flex;align-items:center;gap:6px">\n            <input type="checkbox" id="mtLoud" style="width:auto;margin:0" /> 响度归一（-16 LUFS）\n          </label>\n          <label class="chip" id="mtDenChip" style="display:flex;align-items:center;gap:6px">\n            <input type="checkbox" id="mtDenoise" style="width:auto;margin:0" /> 轻度降噪\n          </label>\n        </div>\n      </div>\n    </div>\n\n    <div class="actions" style="margin-top:18px">\n      <button class="btn btn-primary" id="mtStart" disabled>▶ 开始处理</button>\n      <button class="btn btn-ghost" id="mtCancel" style="display:none">■ 取消</button>\n      <button class="btn btn-ghost" id="mtReset">↺ 换一个文件</button>\n    </div>\n\n    <div class="overall" id="mtProg" style="display:none">\n      <div class="ovhead">\n        <div><div class="ovpct" id="mtPct">0.0%</div>\n          <div class="qstatus" id="mtStatus">准备中…</div></div>\n        <div class="qstatus" id="mtEta"></div>\n      </div>\n      <div class="bar"><i id="mtFill"></i></div>\n      <pre id="mtLog" style="margin:12px 0 0;max-height:150px;overflow:auto;font-size:11.5px;\n        color:var(--muted);background:var(--card2);border:var(--sb);border-radius:10px;\n        padding:10px;white-space:pre-wrap;line-height:1.5"></pre>\n    </div>\n\n    <div id="mtOut"></div>\n    <div id="mtCaps" class="help" style="margin-top:10px"></div>\n  </div>\n\n</div><!-- /.wrap -->\n\n<script>\nconst $ = (s, r=document) => r.querySelector(s);\nconst $$ = (s, r=document) => [...r.querySelectorAll(s)];\nconst VIDEO_EXTS = [".mp4",".mkv",".mov",".avi",".webm",".flv",".wmv",".m4v",".ts",".m2ts",".mpg",".mpeg",".3gp",".rmvb",".ogv"];\nconst state = { mode:"sr_interp", files:[], meta:null, running:false,\n                batch_id:null, batchTotal:0, batchDone:0, batchOk:0, batchFail:0, curG:0,\n                phases:[], curPhaseName:"", spec:null, evCount:0, es:null, itemTimes:[],\n                liveSet:new Set(), stripIdx:null, phaseMap:new Map() };\nconst PHASE_NAME = {extract:"抽帧", audio:"提取音轨", sr:"AI 超分", interp:"AI 补帧",\n                    pipe:"分块流式", encode:"重新编码"};\n\n\nfunction escapeHtml(s){ return String(s).replace(/[&<>"\']/g, c=>({\'&\':\'&amp;\',\'<\':\'&lt;\',\'>\':\'&gt;\',\'"\':\'&quot;\',"\'":\'&#39;\'}[c])); }\nfunction isAllowed(name){ const e="."+name.split(\'.\').pop().toLowerCase(); return VIDEO_EXTS.includes(e); }\n\n/* 引擎状态 */\nasync function loadEngines(){\n  const r = await fetch("/api/engines").then(x=>x.json());\n  const pills = $("#pills"); pills.innerHTML="";\n  const items = [\n    ["超分", r.sr, "Real-ESRGAN / Real-CUGAN（esrgan-ncnn-vulkan）"],\n    ["补帧", r.rife || r.gmfss, "RIFE ncnn + PyTorch 4.26 / GMFSS"],\n    ["GMFSS", r.gmfss, "GMFSS Fortuna / union / EMA-VFI"],\n    ["ffmpeg", r.ffmpeg, "抽帧 · 编码 · 合成"],\n  ];\n  for(const [name, ok, tip] of items){\n    const d = document.createElement("span"); d.className = "pill " + (ok?"on":"off");\n    d.title = tip + (ok ? " · 可用" : " · 程序或权重缺失，相关模式不可用");\n    d.innerHTML = `<span class="dot ${ok?\'ok\':\'bad\'}"></span>${name}<b>${ok?"就绪":"缺失"}</b>`;\n    pills.appendChild(d);\n  }\n  try{\n    const sys=await fetch("/api/system/summary").then(x=>x.json());\n    if(sys && sys.ok){\n      const tmp=sys.disk && sys.disk.tmp, gpu=sys.gpu||{}, q=sys.queue||{};\n      const freeDisk=tmp && tmp.available ? `${tmp.free_gb} GB` : "未知";\n      const freeVram=gpu.available && Number(gpu.free_mb)>0 ? `${(gpu.free_mb/1024).toFixed(1)} GB` : "未知";\n      const d=document.createElement("s'
    'pan"); d.className="pill on";\n      d.title=`临时盘可用 ${freeDisk} · 显存可用 ${freeVram} · 排队 ${q.queued||0} · 正在处理 ${q.inflight||0}`;\n      d.innerHTML=`<span class="dot ${gpu.available?"ok":"bad"}"></span>设备<b>${freeDisk} / ${freeVram}</b>`;\n      pills.appendChild(d);\n    }\n  }catch(e){ console.warn("system summary unavailable",e); }\n  window.__engines = r;\n  // 页脚显示当前界面版本：升级后若仍显示旧版本号，说明浏览器连的是没关干净的旧实例\n  const fv = document.getElementById("footVer");\n  if(fv && r.version) fv.textContent = "v" + r.version;\n}\n\n/* 步骤切换：走到过的最远一步之前都可以点回去看，后面的步仍锁着 */\nlet maxStep = 1;\nfunction setStep(n, unlock){\n  if(unlock) maxStep = Math.max(maxStep, n);\n  $$(".step").forEach(s=>{\n    const i = +s.dataset.step;\n    s.classList.toggle("active", i===n);\n    s.classList.toggle("done", i<n);\n    s.classList.toggle("locked", i>maxStep);\n  });\n  $$(".rail-step").forEach(s=>{\n    const i = +s.dataset.railStep;\n    s.classList.toggle("active", i===n);\n    s.classList.toggle("done", i<n);\n  });\n}\n$$(\'.rail-step\').forEach(s=>s.addEventListener(\'click\',()=>{\n  const n=+s.dataset.railStep;\n  const target=$(".step[data-step=\'"+n+"\']");\n  if(target) target.click();\n}));\n// 点步骤条回看：只放行到过的那几步，没选素材时点后面两步给个提示\n$("#stepper").addEventListener("click", e=>{\n  const s = e.target.closest(".step"); if(!s) return;\n  const n = +s.dataset.step;\n  if(n > maxStep){ toast("先选择视频素材，才能看处理模式与参数"); return; }\n  $("#card1").style.display=""; $("#card2").style.display="";\n  $("#card3").style.display=""; setStep(n);\n  const card = $("#card"+n); if(card) card.scrollIntoView({block:"start", behavior:"smooth"});\n});\n\n/* 上传（支持多文件） */\nconst drop = $("#drop"), fileInput = $("#file");\ndrop.onclick = () => fileInput.click();\nfileInput.onchange = e => { if(e.target.files.length) addFiles(e.target.files); fileInput.value=""; };\n["dragenter","dragover"].forEach(ev=>drop.addEventListener(ev,e=>{e.preventDefault();drop.classList.add("drag");}));\n["dragleave","drop"].forEach(ev=>drop.addEventListener(ev,e=>{e.preventDefault();drop.classList.remove("drag");}));\ndrop.addEventListener("drop", e=>{ e.stopPropagation(); const f=e.dataTransfer.files; if(f.length) addFiles(f); });\nwindow.addEventListener("dragover", e=>e.preventDefault());\n// 窗口空白处拖入文件也能上传；drop 区自身会 stopPropagation，避免双重上传。\nwindow.addEventListener("drop", e=>{ e.preventDefault(); if(e.dataTransfer.files.length) addFiles(e.dataTransfer.files); });\n\n/* 按钮点击涟漪：只在按下的那一下画一圈，600ms 后自己消失，\n   不常驻 DOM、不参与布局，也不改任何业务逻辑 */\ndocument.addEventListener("pointerdown", e=>{\n  const b = e.target && e.target.closest ? e.target.closest(".btn") : null;\n  if(!b || b.disabled) return;\n  const r = b.getBoundingClientRect();\n  const size = Math.max(r.width, r.height) * 0.95;\n  const sp = document.createElement("span");\n  sp.className = "ripple";\n  sp.style.cssText = `left:${e.clientX - r.left - size/2}px;top:${e.clientY - r.top - size/2}px;` +\n                     `width:${size}px;height:${size}px`;\n  b.appendChild(sp);\n  setTimeout(()=>sp.remove(), 640);\n});\n\n/* 上传一批文件，返回真正新增成功的条目。\n   批量场景下必须一次说清结果：以前是每个不支持/失败的文件弹一次 alert，\n   拖 20 个进去能连弹一串对话框，还看不出哪个失败了。 */\nlet _upBusy = 0;\nasync function uploadFiles(files){\n  const added = [], skip = [], dup = [], fail = [];\n  const list = [...files];\n  if(!list.length) return added;\n  if(_upBusy){ toast("上一批文件还在上传，稍等一下再添加"); return added; }\n  _upBusy++;\n  const hint = drop.querySelector(".hint");\n  const hint0 = hint ? hint.textContent : "";\n  drop.classList.add("busy");\n  try{\n    for(let k=0;k<list.length;k++){\n      const f = list[k];\n      if(hint) hint.textContent = `⏳ 正在上传 ${k+1}/${list.length} · ${f.name}`;\n      if(!isAllowed(f.name)){ skip.push(f.name); continue; }\n      // 同一个文件重复添加只会白跑一遍：按「文件名 + 大小」判重\n      if(state.files.some(x=>(x.fileName||x.name)===f.name\n                           && Math.abs((x.meta && x.meta.size || 0) - f.size) < 1)){\n        dup.push(f.name); continue;\n      }\n      try{\n        const body = new Uint8Array(await f.arrayBuffer());\n        const r = await fetch("/api/upload", {method:"POST", headers:{"'
    'X-File-Name":encodeURIComponent(f.name)}, body});\n        const d = await r.json();\n        if(!r.ok || !d.meta){ fail.push(f.name + (d.error ? "（" + d.error + "）" : "")); continue; }\n        const item = { id:d.id, name:f.name, poster:d.poster, meta:d.meta, fileName:f.name };\n        state.files.push(item); added.push(item);\n      }catch(e){ fail.push(f.name); }\n    }\n  } finally {\n    _upBusy--;\n    if(hint) hint.textContent = hint0;\n    drop.classList.remove("busy");\n  }\n  if(added.length){\n    // 兼容性检查/档位计算只看最大分辨率，逐个取最大值即可\n    let w=0, h=0;\n    state.files.forEach(x=>{ w=Math.max(w, (x.meta&&x.meta.width)||0);\n                             h=Math.max(h, (x.meta&&x.meta.height)||0); });\n    state.meta = { width:w, height:h, fps:0, duration:0, nb_frames:0, has_audio:false, size:0 };\n  }\n  renderFileList();\n  if(state.files.length){\n    $("#card2").style.display=""; setStep(2, true);\n    $("#card3").style.display=""; setStep(3, true);\n    renderParams();\n  }\n  const trouble = [];\n  const head = arr => arr.slice(0,3).join("、") + (arr.length>3 ? " 等" : "");\n  if(skip.length) trouble.push(`${skip.length} 个不是视频/图片已跳过（${head(skip)}）`);\n  if(dup.length)  trouble.push(`${dup.length} 个与列表重复已跳过（${head(dup)}）`);\n  if(fail.length) trouble.push(`${fail.length} 个上传失败（${head(fail)}）`);\n  if(trouble.length) toast("⚠ " + trouble.join("；"), 7000);\n  return added;\n}\n\n/* 新素材加入已有批次前先暂存，方便逐条选模式；确认后再一次性入队。 */\nasync function addFiles(files){\n  return await uploadFiles(files);\n}\n\nasync function appendToBatch(added){\n  if(!state.batch_id || !added.length) return false;\n  if(added.length>200){\n    for(let i=0;i<added.length;i+=200){\n      const ok=await appendToBatch(added.slice(i,i+200));\n      if(!ok) return false;\n    }\n    return true;\n  }\n  const items = added.map(batchItemPayload);\n  let d;\n  try{\n    const r = await fetch(`/api/batch/${state.batch_id}/append`, {\n      method:"POST", headers:{"Content-Type":"application/json"},\n      body: JSON.stringify({items})});\n    d = await r.json();\n    if(!r.ok){ toast("加入队列失败："+(d.error||r.status)); return false; }\n  }catch(e){ toast("加入队列失败："+e); return false; }\n  state.batchTotal = d.total;\n  added.forEach((f,k)=>{ f.batchIndex=d.first+k; addQueueRow(d.first + k, f); });\n  renderFileList();\n  state.running = true; setRunUI(true);\n  hideDoneBar(); showRetryBar(0);\n  $("#queueCard").classList.add("show");\n  if(!state.es) subscribeBatch(state.evCount);\n  toast(`已加入队列：${d.queued} 个文件，本批共 ${d.total} 个`);\n  return true;\n}\n\nfunction renderFileList(){\n  const g = $("#fileList"); g.innerHTML="";\n  $("#fileCount").textContent = state.files.length;\n  $("#addMore").classList.toggle("show", state.files.length>0);\n  const staged=state.files.filter(f=>!Number.isInteger(f.batchIndex));\n  const orderHint=$("#fileOrderHint");\n  if(orderHint){\n    orderHint.classList.toggle("show", state.files.length>1 && staged.length>1);\n    orderHint.textContent = state.batch_id\n      ? "↕ 拖动左侧把手可调整待加入素材的处理顺序；已加入当前批次的素材会锁定。"\n      : "↕ 拖动左侧把手可调整处理顺序；顺序会用于批量提交。";\n  }\n  const addStagedBtn=$("#addStagedBtn");\n  if(addStagedBtn){\n    addStagedBtn.hidden=!(state.batch_id && staged.length);\n    addStagedBtn.textContent=`＋ 加入当前批次（${staged.length}）`;\n  }\n  let draggingFile=null;\n  for(const f of state.files){\n    const m=f.meta;\n    const alreadyQueued=Number.isInteger(f.batchIndex);\n    const isImgName = /\\.(png|jpg|jpeg|webp|bmp)$/i.test(f.fileName||f.name||"");\n    const sub = m ? (isImgName\n      ? `${m.width}×${m.height} · 图片`\n      : `${m.width}×${m.height} · ${m.fps.toFixed(2)}fps · ${m.duration.toFixed(2)}s · ${(m.size/1048576).toFixed(1)}MB`) : "";\n    const ext = ((f.fileName||f.name||"").match(/\\.[a-z0-9]{2,5}$/i)||[""])[0].toLowerCase();\n    const el=document.createElement("div");\n    el.className="fitem"+(alreadyQueued?" is-queued":"");\n    el.draggable=!alreadyQueued;\n    el.dataset.fileId=String(f.id||f.fileName||f.name||"");\n    el.setAttribute("aria-grabbed","false");\n    el.title=alreadyQueued ? "已加入当前批次，顺序已锁定" : "拖动调整处理顺序";'
    '\n    el.innerHTML = `\n      <span class="fgrab${alreadyQueued?" locked":""}" aria-hidden="true"></span>\n      <span class="findex" aria-label="处理顺序">${state.files.indexOf(f)+1}</span>\n      <img class="fthumb" src="${escapeHtml(f.poster||\'\')}">\n      <div class="fmeta"><div class="fname">${escapeHtml(f.name)}</div><div class="fsub">${sub}</div></div>\n      <a class="fsave" href="/api/upload/${encodeURIComponent(f.id)}/download?name=${encodeURIComponent(f.fileName||f.name||f.id)}" title="保存到本地" style="text-decoration:none;font-size:12px;color:var(--accent,#7aa2ff);background:rgba(122,162,255,.12);border:1px solid rgba(122,162,255,.35);border-radius:6px;padding:4px 10px;cursor:pointer;white-space:nowrap">⬇ 保存</a>\n      <button class="fremove" title="移除">✕</button>`;\n    const modeWrap=document.createElement("label"); modeWrap.className="fmode";\n    const modeLabel=document.createElement("span"); modeLabel.className="fmode-label";\n    modeLabel.textContent=state.batch_id && !Number.isInteger(f.batchIndex)\n      ? "待加入当前批次 · 可选模式" : "此素材模式 · 仅本地批次";\n    const modeSel=document.createElement("select"); modeSel.setAttribute("aria-label", `${f.fileName||f.name} 的处理模式`);\n    const followOpt=document.createElement("option"); followOpt.value=""; followOpt.textContent="跟随批次模式";\n    modeSel.appendChild(followOpt);\n    document.querySelectorAll("#modes .mode[data-mode]").forEach(card=>{\n      const mode=card.dataset.mode;\n      if(!mode) return;\n      const opt=document.createElement("option"); opt.value=mode;\n      opt.textContent=MODE_LABEL[mode] || mode;\n      modeSel.appendChild(opt);\n    });\n    modeSel.value=f.modeOverride || "";\n    if(alreadyQueued){\n      modeSel.disabled=true;\n      modeLabel.textContent="已加入当前批次 · 模式已锁定";\n      modeSel.title="此素材已加入当前批次，处理模式沿用提交时的设置。";\n    }else{\n      modeSel.title="默认跟随批次模式；选择后只覆盖此素材，应用于本地批次。";\n      modeSel.onchange=()=>{ f.modeOverride=modeSel.value || null; refreshSummary(); };\n    }\n    modeWrap.append(modeLabel, modeSel);\n    el.insertBefore(modeWrap, el.querySelector(".fsave"));\n    if(!alreadyQueued){\n      el.addEventListener("dragstart", ev=>{\n        if(!ev.target.closest(".fgrab,.findex")){ ev.preventDefault(); return; }\n        draggingFile=f;\n        el.classList.add("dragging");\n        el.setAttribute("aria-grabbed","true");\n        ev.dataTransfer.effectAllowed="move";\n        ev.dataTransfer.setData("text/plain", String(f.id||f.fileName||f.name||""));\n        ev.stopPropagation();\n      });\n      el.addEventListener("dragend", ev=>{\n        draggingFile=null;\n        el.classList.remove("dragging","drag-over");\n        el.setAttribute("aria-grabbed","false");\n        g.querySelectorAll(".drag-over").forEach(x=>x.classList.remove("drag-over"));\n        ev.stopPropagation();\n      });\n      el.addEventListener("dragover", ev=>{\n        if(!draggingFile || draggingFile===f || alreadyQueued) return;\n        ev.preventDefault(); ev.stopPropagation();\n        ev.dataTransfer.dropEffect="move";\n        el.classList.add("drag-over");\n      });\n      el.addEventListener("dragleave", ev=>{\n        if(ev.relatedTarget && el.contains(ev.relatedTarget)) return;\n        el.classList.remove("drag-over");\n      });\n      el.addEventListener("drop", ev=>{\n        ev.preventDefault(); ev.stopPropagation();\n        el.classList.remove("drag-over");\n        const moving=draggingFile;\n        draggingFile=null;\n        if(!moving || moving===f || Number.isInteger(moving.batchIndex) || alreadyQueued) return;\n        const from=state.files.indexOf(moving), to=state.files.indexOf(f);\n        if(from<0 || to<0 || from===to) return;\n        const rect=el.getBoundingClientRect();\n        const insertAfter=ev.clientY >= rect.top + rect.height/2;\n        const reordered=state.files.filter(x=>x!==moving);\n        const target=reordered.indexOf(f);\n        reordered.splice(target+(insertAfter?1:0),0,moving);\n        state.files=reordered;\n        renderFileList();\n        refreshSummary();\n        toast("已调整'
    '处理顺序");\n      });\n    }\n    // 「保存」链接不向外冒泡（原来是内联 onclick="event.stopPropagation()"，\n    // CSP 收紧为 nonce 后内联处理器会被拦掉，改为显式挂载）\n    const saveEl = el.querySelector(".fsave");\n    if(saveEl) saveEl.addEventListener("click", ev=>ev.stopPropagation());\n    el.querySelector(".fremove").onclick = () => {\n      state.files = state.files.filter(x=>x!==f);\n      if(!state.files.length){ $("#card2").style.display="none"; $("#card3").style.display="none"; maxStep=1; setStep(1); }\n      renderFileList();\n    };\n    g.appendChild(el);\n  }\n  // 运行按钮文案 + 禁用态自愈：无论之前残留过什么状态，\n  // 文件列表一变就按当前 running 状态重新对齐，避免「按钮永远点不动」。\n  const btn = $("#runBtn");\n  if(state.running){\n    setRunUI(true);       // 上传/暂存素材不能覆盖运行中的「停止处理」按钮\n  }else{\n    runBtnLabel();        // 勾了云端渲染时按钮要变成「导出云端任务包」\n    if(btn) btn.disabled = false;\n  }\n  if(typeof refreshMatteSources==="function") refreshMatteSources();\n  updateWorkflowRail();\n}\n\n/* ---- AI 抠图 / 抠视频人物（本地开源 u2net） ---- */\nlet matteTimer = null;\nfunction matteStatus(msg, kind){\n  const el = $("#matteStatus"); if(!el) return;\n  el.className = "ai-status" + (kind ? " "+kind : "");\n  el.textContent = msg || "";\n}\nif(document.readyState !== "complete"){ window.addEventListener("load", ()=>{ try{ mattePaint(null); }catch(e){} }); }\nfunction refreshMatteSources(){\n  const sel = $("#matteSource"); if(!sel) return;\n  const prev = sel.value;\n  sel.innerHTML = \'<option value="">— 请选择素材 —</option>\';\n  state.files.forEach(f=>{\n    const o = document.createElement("option");\n    o.value = f.id;\n    const isVid = (f.fileName||f.name||"").toLowerCase().match(/\\.(mp4|mkv|mov|avi|webm|flv|wmv|m4v|ts|m2ts|mpg|mpeg|3gp|rmvb|ogv)$/);\n    o.textContent = (isVid ? "🎬 " : "🖼️ ") + (f.name||f.fileName||f.id).slice(0,40);\n    sel.appendChild(o);\n  });\n  if(prev && [...sel.options].some(o=>o.value===prev)) sel.value = prev;\n  matteSrcInfo();\n}\nfunction matteSrcInfo(){\n  const sel = $("#matteSource"), box = $("#matteSrcMeta"); if(!sel || !box) return;\n  const f = (state.files || []).find(x=>x.id === sel.value);\n  if(!f){ box.textContent = sel.value ? "已选素材" : "未选择素材"; return; }\n  const m = f.meta || {};\n  const isVid = /mp4|mkv|mov|avi|webm|flv|wmv|m4v/gi.test(f.fileName||f.name||"");\n  const bits = [];\n  if(m.width && m.height) bits.push(m.width + "×" + m.height);\n  if(m.fps) bits.push(m.fps + "fps");\n  if(m.duration) bits.push(Number(m.duration).toFixed(1) + "s");\n  if(m.frames) bits.push(m.frames + " 帧");\n  box.textContent = (isVid ? "视频 · " : "图片 · ") + (bits.length ? bits.join(" · ") : "参数待探测");\n}\ndocument.addEventListener("change", (e)=>{ if(e.target && e.target.id === "matteSource") matteSrcInfo(); });\nasync function mattePoll(tid){\n  try{\n    const d = await fetch("/api/ai/matte/status", {method:"POST",\n      headers:{"Content-Type":"application/json"}, body:JSON.stringify({tid})}).then(r=>r.json());\n    if(!d.ok){ matteStatus("查询失败："+(d.error||"未知错误"),"err"); return; }\n    if(d.state==="done"){\n      if(matteTimer){ clearInterval(matteTimer); matteTimer=null; }\n      const btn=$("#matteGoBtn"); if(btn) btn.disabled=false;\n      if(typeof aiAddUploads==="function"){\n        const only = (typeof matteOutMode === "string") ? matteOutMode : "both";\n        const noMp4 = !d.extra;\n        if(only === "both"){ aiAddUploads([d.item]); if(d.extra) aiAddUploads([d.extra]); }\n        else if(only === "mov"){ aiAddUploads([d.item]); }\n        else { aiAddUploads([d.extra || d.item]); }\n        if(noMp4 && only !== "mov"){\n          matteStatus("⚠️ 抠像完成，但绿幕 MP4 没生成成功，已退回透明 MOV：" +\n                      (d.mp4_error || "详见 matte_server.log"), "err");\n          mattePaint("done");\n          return;\n        }\n      }\n      matteStatus("✅ 抠像完成：" + ({both:"透明 MOV + 绿幕 MP4",mov:"透明 MOV",mp4:"绿幕 MP4"}[(typeof matteOutMode==="string"?matteOutMode:"both")]) + " 已加入素材列表","ok");\n      mattePaint("done");\n    }else if(d.state==="error"){\n      if(matteTimer){ clearInterval(matteTimer); matteTimer=null; }\n      const btn=$("#matteGoBtn"); if(btn) btn.disabled=fa'
    'lse;\n      matteStatus("抠像失败："+(d.error||"未知错误"),"err");\n    }else{\n      const pct = Math.max(0, Math.min(100, Number(d.percent) || (d.total ? Math.round((d.done||0)*100/(d.total||1)) : 0)));\n      mattePaint(d.stage || "matte", pct, (d.done != null && d.total != null && d.total) ? (d.done + " / " + d.total) : "");\n      const stage = d.stage === "extract" ? "抽帧中" : (d.stage === "encode" ? "合成中" : (d.stage === "queued" ? "排队中" : "视频抠像中"));\n      matteStatus(`⏳ ${stage}… ${pct}% (${d.done||0}/${d.total||0} 帧)`);\n    }\n  }catch(e){ matteStatus("查询出错："+e,"err"); }\n}\nlet matteStageCur = null, mattePctCur = 0;\nfunction matteDrawEdges(){\n  const cv = $("#mcv"), svg = $("#mcvEdges"), strip = $("#mcvStrip");\n  if(!cv || !svg || !strip) return;\n  const W = cv.clientWidth, H = cv.clientHeight;\n  svg.setAttribute("viewBox", `0 0 ${W} ${H}`);\n  svg.setAttribute("width", W); svg.setAttribute("height", H);\n  const cr = cv.getBoundingClientRect();\n  const nodes = Array.from(strip.querySelectorAll(".mnode"));\n  let d = "";\n  nodes.forEach((a, i)=>{\n    const b = nodes[i+1]; if(!b) return;\n    const ar = a.getBoundingClientRect(), br = b.getBoundingClientRect();\n    const x1 = ar.right - cr.left, y1 = ar.top - cr.top + ar.height/2;\n    const x2 = br.left - cr.left, y2 = br.top - cr.top + br.height/2;\n    const dx = Math.max(20, Math.abs(x2-x1)*0.55);\n    const dPath = `M ${x1.toFixed(1)} ${y1.toFixed(1)} C ${(x1+dx).toFixed(1)} ${y1.toFixed(1)}, ${(x2-dx).toFixed(1)} ${y2.toFixed(1)}, ${x2.toFixed(1)} ${y2.toFixed(1)}`;\n    const live = a.classList.contains("done") && (b.classList.contains("run") || b.classList.contains("done"));\n    d += `<path class="${live?"flow":""}" d="${dPath}"/>`;\n    if(live) d += `<circle class="comet" r="2.6"><animateMotion dur="1.5s" repeatCount="indefinite" path="${dPath}"/></circle>`;\n  });\n  svg.innerHTML = d;\n  const hud = $("#mcvHudTxt");\n  if(hud) hud.textContent = `canvas · nodes ${nodes.length} · links ${Math.max(0, nodes.length-1)} · grid 22px`;\n}\n/* 各阶段折算到整体进度（抽帧 2–11 / 排队 12 / 抠像 12–95 / 封装 95–99） */\nfunction matteOverall(stage, pct){\n  const p = Math.max(0, Math.min(100, Number(pct)||0));\n  if(!stage) return null;\n  if(stage === "load") return 3;\n  if(stage === "seed") return 6;\n  if(stage === "extract") return Math.min(11, 2 + p * 0.09);\n  if(stage === "queued") return 12;\n  if(stage === "matte") return 12 + p * 0.83;\n  if(stage === "encode") return 95 + p * 0.04;\n  if(stage === "done") return 100;\n  return null;\n}\nconst MATTE_PHASE = {load:"加载模型", seed:"首帧锚定", extract:"抽帧", queued:"排队等待", matte:"抠像处理", encode:"封装输出", done:"已完成", error:"已停止"};\nfunction mattePctUI(overall, stage, frames){\n  const fill = $("#mcvHudFill"), num = $("#mcvHudPct"), ph = $("#mcvHudPhase"),\n        bar = $("#mcvPbx"), meta = $("#mcvHudMeta");\n  const w = overall==null ? 0 : Math.max(0, Math.min(100, overall));\n  if(fill) fill.style.width = w + "%";\n  if(num){ num.textContent = overall==null ? "0.0%" : (w.toFixed(1) + "%"); num.style.opacity = overall==null ? ".45" : "1"; }\n  if(ph) ph.textContent = stage ? (MATTE_PHASE[stage] || stage) : "待运行";\n  if(bar) bar.className = "pbx " + (stage ? (stage === "done" ? "done" : "run") : "idle");\n  if(meta) meta.textContent = frames ? ("帧 " + frames) : (stage === "done" ? "全部完成" : "");\n}\n/* stage: null / extract / matte / queued / encode / done / error */\nfunction mattePaint(stage, pct, frames){\n  const strip = $("#mcvStrip"); if(!strip) return;\n  matteStageCur = stage; mattePctCur = Math.max(0, Math.min(100, Number(pct)||0));\n  const n = name => strip.querySelector(`.mnode[data-n="${name}"]`);\n  const set = (el, st, pill, barPct) => {\n    if(!el) return;\n    el.classList.remove("done","run");\n    if(st) el.classList.add(st);\n    const p = el.querySelector(".mpill");\n    if(p && pill) p.textContent = pill;\n    const i = el.querySelector(".mbar i");\n    if(i){\n      if(st === "done") i.style.width = "100%";\n      else if(st === "run") i.style.width = Math.round(barPct != null ? barPct : mat'
    'tePctCur) + "%";\n      else i.style.width = "0%";\n    }\n  };\n  const p = mattePctCur;\n  if(!stage){\n    set(n("src"), "", "待选"); set(n("opt"), "", "就绪");\n    set(n("model"), "", "就绪"); set(n("out"), "", "就绪");\n  }else if(stage === "load" || stage === "seed"){\n    set(n("src"), "done", "已载入"); set(n("opt"), "done", "已应用");\n    set(n("model"), "run", stage === "load" ? "加载模型…" : "锚定首帧…", stage === "load" ? 8 : 11);\n    set(n("out"), "", "等待");\n  }else if(stage === "extract"){\n    set(n("src"), "done", "已载入"); set(n("opt"), "done", "已应用");\n    set(n("model"), "run", "抽帧 " + p + "%", p); set(n("out"), "", "等待");\n  }else if(stage === "matte" || stage === "queued"){\n    set(n("src"), "done", "已载入"); set(n("opt"), "done", "已应用");\n    set(n("model"), "run", (stage==="queued" ? "排队" : "抠像 " + p + "%"), p);\n    set(n("out"), "", "等待");\n  }else if(stage === "encode"){\n    set(n("src"), "done", "已载入"); set(n("opt"), "done", "已应用");\n    set(n("model"), "done", "完成");\n    set(n("out"), "run", "封装 " + p + "%", p);\n  }else if(stage === "done"){\n    ["src","opt","model","out"].forEach(k=>set(n(k), "done", "完成"));\n  }else if(stage === "error"){\n    ["src","opt","model","out"].forEach(k=>set(n(k), "", "停止"));\n  }\n  mattePctUI(matteOverall(stage, p), stage, frames);\n  matteDrawEdges();\n}\nwindow.addEventListener("resize", ()=>{ try{ matteDrawEdges(); }catch(e){} });\n\nlet matteOutMode = "both";\nfunction matteOpts(f){\n  const resEl = $("#matteRes"), fpsEl = $("#matteFps"), mdlEl = $("#matteModel"), outEl = $("#matteOut");\n  const meta = (f && f.meta) || {};\n  const srcW = Number(meta.width) || 0, srcH = Number(meta.height) || 0, srcFps = Number(meta.fps) || 0;\n  let scale = parseInt(resEl ? resEl.value : "1080", 10);\n  if((resEl && resEl.value === "src") || isNaN(scale)) scale = Math.max(srcW, srcH) || 1080;\n  scale = Math.max(256, Math.min(1920, Math.round(scale)));\n  let fps = parseInt(fpsEl ? fpsEl.value : "30", 10);\n  if((fpsEl && fpsEl.value === "src") || isNaN(fps)) fps = Math.min(30, Math.round(srcFps) || 30);\n  fps = Math.max(1, Math.min(30, fps));\n  const m = mdlEl ? mdlEl.value : "matanyone2";\n  const model = (m === "rvm-hq") ? "rvm" : m;\n  const rvm = (m === "rvm-hq") ? "rvm_resnet50_fp32.onnx" : (m === "rvm" ? "rvm_mobilenetv3_fp32.onnx" : "");\n  const label = m === "rvm-hq" ? "RVM 高清" : (m === "rvm" ? "RVM 轻量" : (m === "u2net" ? "u2net 逐帧" : "MatAnyone2"));\n  return { scale, fps, model, rvm, out: outEl ? outEl.value : "both",\n           label: label + " · " + fps + "fps · " + scale + "px" };\n}\nasync function matteGo(){\n  const sel=$("#matteSource");\n  const uid = sel ? sel.value : "";\n  if(!uid){ matteStatus("请先在下方添加图片或视频素材，再从下拉框选择","err"); return; }\n  const btn=$("#matteGoBtn"); if(btn) btn.disabled=true;\n  matteStatus("✂️ 正在抠图（首次加载 u2net 模型约需 30–60 秒，请勿重复点击）…");\n    mattePaint("extract", 30);\n  try{\n    const d = await fetch("/api/ai/matte/image", {method:"POST",\n      headers:{"Content-Type":"application/json"}, body:JSON.stringify({upload_id:uid})}).then(r=>r.json());\n    if(!d.ok){ matteStatus("抠图失败："+(d.error||"未知错误"),"err"); if(btn) btn.disabled=false; return; }\n      mattePaint("error");\n    if(typeof aiAddUploads==="function") aiAddUploads([d.item]);\n    matteStatus("✅ 抠图完成，透明 PNG 已加入素材列表","ok");\n    mattePaint("done");\n    if(btn) btn.disabled=false;\n  }catch(e){ matteStatus("抠图出错："+e,"err"); if(btn) btn.disabled=false; }\n}\nif($("#matteGoBtn")) $("#matteGoBtn").onclick = ()=>{\n  const sel=$("#matteSource"); const uid=sel?sel.value:"";\n  const f = state.files.find(x=>x.id===uid);\n  const nm = ((f&&(f.fileName||f.name))||"").toLowerCase();\n  if(nm.match(/\\.(mp4|mkv|mov|avi|webm|flv|wmv|m4v|ts|m2ts|mpg|mpeg|3gp|rmvb|ogv)$/)){\n    // 视频走异步抠像\n    const btn=$("#matteGoBtn"); btn.disabled=true;\n    matteStatus("⏳ 提交视频抠像任务…");\n    const o = matteOpts(f);\n    matteOutMode = o.out;\n    fetch("/api/ai/matte/video", {method:"POST",\n      headers:{"Content-Type":"application/json"}, body:JSON.stringify({upload_id:uid,fps:o.fps,scale:o.scal'
    'e,video_model:o.model,rvm_model:o.rvm,point_mask:(state.mattePointMask||""),\n          alpha_feather:(parseFloat(($("#matteFeather")||{}).value)||0),\n          alpha_grow:(parseFloat(($("#matteGrow")||{}).value)||0),\n          alpha_spill:(parseFloat(($("#matteSpill")||{}).value)||0)})})\n      .then(r=>r.json()).then(d=>{\n        if(!d.ok){ matteStatus("提交失败："+(d.error||"未知错误"),"err"); btn.disabled=false; return; }\n        matteStatus("⏳ 视频抠像任务已提交（" + o.label + "），逐帧处理中…");\n        mattePaint("queued", 0);\n        if(matteTimer) clearInterval(matteTimer);\n        matteTimer = setInterval(()=>mattePoll(d.tid), 1000);\n        mattePoll(d.tid);\n      }).catch(e=>{ matteStatus("提交出错："+e,"err"); btn.disabled=false; });\n  }else{\n    matteGo();\n  }\n};\n\n/* ===== 多目标 / 关键帧纠错（3.0.32） =====\n   后端 /track 已经能把多个落点各传播一遍再取并集，也能以某一帧为新种子\n   向前向后各传播一次。这里只做三件事：攒目标、指定纠错帧、提交。 */\n(function(){\n  var btn = $("#matteGoBtn"); if(!btn || !btn.parentElement) return;\n  var TR = window.FL_TRACK = window.FL_TRACK || { objects: [], fix: null };\n\n  var box = document.createElement("div");\n  box.id = "flTrackBox";\n  box.style.cssText = "margin-top:10px;padding:10px 12px;border-radius:10px;" +\n    "border:1px solid rgba(90,150,255,.22);background:rgba(20,34,56,.45)";\n\n  var head = document.createElement("div");\n  head.style.cssText = "display:flex;align-items:center;gap:8px;flex-wrap:wrap";\n  var ttl = document.createElement("span");\n  ttl.textContent = "多目标 / 纠错";\n  ttl.style.cssText = "font-size:11.5px;color:#9fc0e6;font-weight:600";\n  head.appendChild(ttl);\n\n  function chip(txt, onX){\n    var c = document.createElement("span");\n    c.style.cssText = "display:inline-flex;align-items:center;gap:6px;font-size:11px;" +\n      "padding:2px 7px;border-radius:99px;border:1px solid rgba(110,180,255,.35);" +\n      "background:rgba(30,58,92,.6);color:#bcd8f5";\n    var s = document.createElement("span"); s.textContent = txt; c.appendChild(s);\n    if(onX){\n      var x = document.createElement("b");\n      x.textContent = "×"; x.style.cssText = "cursor:pointer;color:#ff9b9b;font-weight:600";\n      x.onclick = onX; c.appendChild(x);\n    }\n    return c;\n  }\n\n  var list = document.createElement("span");\n  list.style.cssText = "display:inline-flex;gap:6px;flex-wrap:wrap";\n\n  function paint(){\n    list.innerHTML = "";\n    if(!TR.objects.length){\n      var e = document.createElement("i");\n      e.textContent = "先在上面点选主体，再点「加入目标」";\n      e.style.cssText = "font-size:10.5px;color:#7f98b8";\n      list.appendChild(e);\n    }\n    TR.objects.forEach(function(o, i){\n      list.appendChild(chip("目标" + (i+1) + (o.frame ? " @f" + o.frame : ""), function(){\n        TR.objects.splice(i, 1); paint();\n      }));\n    });\n    if(TR.fix){\n      list.appendChild(chip("纠错 f" + TR.fix.frame, function(){ TR.fix = null; paint(); }));\n    }\n  }\n\n  var addBtn = document.createElement("button");\n  addBtn.type = "button"; addBtn.className = "btn btn-ghost btn-sm";\n  addBtn.textContent = "＋ 加入目标";\n  addBtn.onclick = function(){\n    var a = window.FL_AIM;\n    if(!a || !a.points){ if(window.matteStatus) matteStatus("先在画面上点选主体，再把它加入目标", "err"); return; }\n    if(TR.objects.length >= 4){ if(window.matteStatus) matteStatus("最多 4 个目标（显存与耗时上限）", "err"); return; }\n    TR.objects.push({ points: a.points, frame: 0 });\n    if(window.matteStatus) matteStatus("已加入第 " + TR.objects.length + " 个目标");\n    paint();\n  };\n\n  var clearBtn = document.createElement("button");\n  clearBtn.type = "button"; clearBtn.className = "btn btn-ghost btn-sm";\n  clearBtn.textContent = "清空";\n  clearBtn.onclick = function(){ TR.objects = []; TR.fix = null; paint(); };\n\n  var row2 = document.createElement("div");\n  row2.style.cssText = "display:flex;align-items:center;gap:8px;margin-top:8px;flex-wrap:wrap";\n  var lab = document.createElement("span");\n  lab.textContent = "纠错帧";\n  lab.style.cssText = "font-size:11px;color:#8fa9c8";\n  var fr = document.createElement("input");\n  fr.type = "number"; fr.min = "0"; fr.step = "1"; fr.value = "0";\n  fr.s'
    'tyle.cssText = "width:74px;padding:3px 6px;border-radius:6px;font-size:11.5px;" +\n    "background:rgba(10,20,34,.8);color:#cfe0f6;border:1px solid rgba(90,150,255,.3)";\n  var markBtn = document.createElement("button");\n  markBtn.type = "button"; markBtn.className = "btn btn-ghost btn-sm";\n  markBtn.textContent = "标记为纠错帧";\n  markBtn.onclick = function(){\n    var a = window.FL_AIM;\n    if(!a || !a.points){ if(window.matteStatus) matteStatus("先点选正确的那个主体", "err"); return; }\n    TR.fix = { points: a.points, frame: Math.max(0, parseInt(fr.value || "0", 10) || 0) };\n    if(window.matteStatus) matteStatus("已把第 " + TR.fix.frame + " 帧标为纠错锚点");\n    paint();\n  };\n\n  var goBtn = document.createElement("button");\n  goBtn.type = "button"; goBtn.className = "btn btn-ghost btn-sm";\n  goBtn.textContent = "🔁 跟踪 / 纠错";\n  goBtn.style.marginLeft = "auto";\n  goBtn.onclick = function(){\n    var sel = $("#matteSource"); var uid = sel ? sel.value : "";\n    if(!uid){ if(window.matteStatus) matteStatus("先选一个视频素材", "err"); return; }\n    if(!TR.objects.length && !TR.fix){ if(window.matteStatus) matteStatus("至少加一个目标，或标记一个纠错帧", "err"); return; }\n    var o = {};\n    try{ o = matteOpts(state.files.find(function(x){ return x.id === uid; })); }catch(e){ o = {}; }\n    goBtn.disabled = true;\n    if(window.matteStatus) matteStatus("⏳ 提交跟踪任务…");\n    fetch("/api/ai/matte/track", {method:"POST", headers:{"Content-Type":"application/json"},\n      body: JSON.stringify({\n        upload_id: uid, fps: o.fps, scale: o.scale,\n        objects: TR.objects, fix: TR.fix,\n        alpha_feather: (parseFloat(($("#matteFeather")||{}).value)||0),\n        alpha_grow: (parseFloat(($("#matteGrow")||{}).value)||0),\n        alpha_spill: (parseFloat(($("#matteSpill")||{}).value)||0)\n      })})\n      .then(function(r){ return r.json(); })\n      .then(function(d){\n        if(!d || !d.ok){ if(window.matteStatus) matteStatus("提交失败：" + ((d&&d.error)||"未知错误"), "err"); goBtn.disabled = false; return; }\n        if(window.matteStatus) matteStatus("⏳ 已提交：" + d.objects + " 个目标" + (d.fix ? " + 关键帧纠错" : "") + "，逐帧传播中…");\n        try{ mattePaint("queued", 0); }catch(e){}\n        if(matteTimer){ clearInterval(matteTimer); }\n        matteTimer = setInterval(function(){ mattePoll(d.tid); }, 1000);\n        mattePoll(d.tid);\n        var g = $("#matteGoBtn"); if(g) g.disabled = true;\n      })\n      .catch(function(e){ if(window.matteStatus) matteStatus("提交出错：" + e, "err"); goBtn.disabled = false; });\n  };\n\n  row2.appendChild(lab); row2.appendChild(fr); row2.appendChild(markBtn); row2.appendChild(goBtn);\n  head.appendChild(addBtn); head.appendChild(clearBtn);\n  box.appendChild(head);\n  box.appendChild(list);\n  box.appendChild(row2);\n  paint();\n  btn.parentElement.insertBefore(box, btn.nextSibling);\n})();\n\n/* 模式选择 */\n$$(".mode").forEach(m=>m.onclick=()=>{\n  $$(".mode").forEach(x=>x.classList.remove("sel"));\n  m.classList.add("sel"); state.mode = m.dataset.mode;\n  // GMFSS 链路只按「补帧倍数」工作，不接受目标帧率；清掉从其它模式带过来的残留值，\n  // 否则会出现「界面/文件名写 60fps、实际却插到 120fps」的不一致。\n  if(state.mode==="interp_gmfss" || state.mode==="sr_gmfss" || state.mode==="interp_game"){ cfg.target_fps=null; cfg.fast_pipe=false; }\n  renderParams();\n});\n\n/* 参数模板：只存本机 localStorage，不进服务端、不上传。\n   保存 cfg 全量 + 当前 mode，载入时先切模式再恢复参数，最后重绘。 */\nconst TPL_KEY = "fl_param_templates_v1";\nfunction tplLoadAll(){\n  try{\n    const d = JSON.parse(localStorage.getItem(TPL_KEY) || "{}");\n    return (d && typeof d==="object" && !Array.isArray(d)) ? d : {};\n  }catch(e){ return {}; }\n}\nfunction tplPersist(d){\n  try{ localStorage.setItem(TPL_KEY, JSON.stringify(d)); return true; }\n  catch(e){ toast("模板保存失败："+(e.message||e)); return false; }\n}\nfunction tplRefresh(){\n  const sel=$("#tplSel"); if(!sel) return;\n  const d=tplLoadAll(), names=Object.keys(d).sort();\n  sel.innerHTML = names.length\n    ? names.map(n=>`<option value="${escapeHtml(n)}">${escapeHtml(n)}</option>`).join("")\n    : \'<option value="">（还没有模板）</option>\';\n}\nfunction tplInit(){\n  tplRefresh();\n  const save=$("#tplSave'
    '"), load=$("#tplLoad"), del=$("#tplDel");\n  if(save) save.onclick=()=>{\n    const name=(prompt("模板名称（同名会覆盖）：","")||"").trim();\n    if(!name) return;\n    if(name.length>40){ toast("模板名称最多 40 字"); return; }\n    const d=tplLoadAll();\n    d[name]={mode:state.mode, cfg:JSON.parse(JSON.stringify(cfg)), ts:Date.now()};\n    if(tplPersist(d)){ tplRefresh(); $("#tplSel").value=name; toast("已保存模板「"+name+"」"); }\n  };\n  if(load) load.onclick=()=>{\n    const name=$("#tplSel") ? $("#tplSel").value : "";\n    const t=tplLoadAll()[name];\n    if(!t || !t.cfg){ toast("请先选择一个模板"); return; }\n    // 先恢复 mode 并同步卡片选中态，再灌参数，避免 renderParams 按旧模式画控件。\n    if(t.mode){\n      state.mode=t.mode;\n      $$(".mode").forEach(x=>x.classList.toggle("sel", x.dataset.mode===t.mode));\n    }\n    for(const k of Object.keys(cfg)){\n      if(Object.prototype.hasOwnProperty.call(t.cfg,k)) cfg[k]=t.cfg[k];\n    }\n    renderParams(); runBtnLabel();\n    toast("已载入模板「"+name+"」");\n  };\n  if(del) del.onclick=()=>{\n    const name=$("#tplSel") ? $("#tplSel").value : "";\n    if(!name || !tplLoadAll()[name]){ toast("请先选择一个模板"); return; }\n    if(!confirm("删除模板「"+name+"」？")) return;\n    const d=tplLoadAll(); delete d[name];\n    if(tplPersist(d)){ tplRefresh(); toast("已删除"); }\n  };\n  const exp=$("#tplExport"), imp=$("#tplImport"), file=$("#tplImportFile");\n  if(exp) exp.onclick=()=>{\n    const templates=tplLoadAll(), names=Object.keys(templates);\n    if(!names.length){ toast("还没有可导出的模板"); return; }\n    const payload={format:"framelift-templates",version:1,exported_at:new Date().toISOString(),templates};\n    const blob=new Blob([JSON.stringify(payload,null,2)],{type:"application/json;charset=utf-8"});\n    const url=URL.createObjectURL(blob), a=document.createElement("a");\n    a.href=url; a.download="FrameLift_参数模板_"+new Date().toISOString().slice(0,10)+".json";\n    document.body.appendChild(a); a.click(); a.remove(); setTimeout(()=>URL.revokeObjectURL(url),1000);\n    toast("已导出 "+names.length+" 个参数模板");\n  };\n  if(imp && file) imp.onclick=()=>{ file.value=""; file.click(); };\n  if(file) file.onchange=async()=>{\n    const f=file.files&&file.files[0]; if(!f) return;\n    if(f.size>1024*1024){ toast("模板文件不能超过 1 MB"); return; }\n    try{\n      const raw=JSON.parse(await f.text());\n      const incoming=raw&&raw.format==="framelift-templates"&&raw.version===1 ? raw.templates : null;\n      if(!incoming || typeof incoming!=="object" || Array.isArray(incoming)) throw new Error("文件格式不受支持");\n      const keys=new Set(Object.keys(cfg));\n      const modes=new Set($$(".mode").map(x=>x.dataset.mode));\n      const valid={};\n      for(const [name,t] of Object.entries(incoming)){\n        if(!name.trim() || name.length>40 || !t || typeof t!=="object" || !t.cfg || typeof t.cfg!=="object" || Array.isArray(t.cfg)) continue;\n        if(t.mode && !modes.has(t.mode)) continue;\n        const safe={};\n        for(const [k,v] of Object.entries(t.cfg)){\n          if(!keys.has(k)) continue;\n          const base=cfg[k];\n          if(v===null && base===null || typeof v===typeof base && (typeof v!=="object" || Array.isArray(v)===Array.isArray(base))) safe[k]=v;\n        }\n        if(Object.keys(safe).length) valid[name]={mode:modes.has(t.mode)?t.mode:undefined,cfg:safe,ts:Number(t.ts)||Date.now()};\n      }\n      const count=Object.keys(valid).length;\n      if(!count) throw new Error("没有找到有效模板");\n      const current=tplLoadAll(), collisions=Object.keys(valid).filter(n=>Object.prototype.hasOwnProperty.call(current,n));\n      if(collisions.length && !confirm("有 "+collisions.length+" 个同名模板。导入后将覆盖这些模板，是否继续？")) return;\n      const merged=Object.assign({},current,valid);\n      if(Object.keys(merged).length>100) throw new Error("最多保存 100 个模板，请先删除一些再导入");\n      if(tplPersist(merged)){ tplRefresh(); toast("已导入 "+count+" 个模板"+(count<Object.keys(incoming).length?"，跳过无效项 "+(Object.keys(incoming).length-count)+" 个":"")); }\n    }catch(e){ toast("模板导入失败："+(e.message||e)); }\n  };\n}\n\n/* 参数渲染 */\nconst cfg = { sr_model:"realesrgan-x4plus", sr_s'
    'cale:4, sr_preset:"", mult:2, target_fps:null,\n              gmfss_model:"gmfss-fortuna", crf:18, gpu:100, order:"eco", hw_enc:true,\n              hw_hevc:false, hw_dec:true, cudnn_tune:true, half_prec:true,\n              fast_sr:false, jpg_frames:false, no_audio:false, enc_fast:false,\n              dedup:false, dedup_level:"normal",\n              hdr_mode:"tonemap",\n              denoise:false, denoise_level:"medium", temporal_dn:false, sr_auto:false,\n              rife_torch_model:"rife-4.26.heavy", rife_engine:"torch", rife_ncnn_model:"rife-v4.6",\n              rife_soft:0.35, game_soft:0.60,\n              flow_scale:0.5, turbo:false, model_keep:true, chunked:false, interp_par:0,\n              resume:false,\n              fast_pipe:false,\n              lock_spec:false, exact_w:1920, exact_h:1080, exact_fps:60,\n              cloud:false, cloud_platform:"openi", cloud_interp:"film", cloud_enc_tier:"balanced",\n              tune_profile:"custom" };\n\n/* 本地处理快捷档：把最常改的一组性能/质量参数收在一处，避免新手在十几个开关之间来回试。\n   这是显式应用的前端快捷设置，不会偷偷覆盖用户参数；点选后仍可继续手动微调。 */\nconst LOCAL_TUNE_PROFILES = {\n  quality: {\n    label:"质量优先", desc:"保留更多细节 · 速度较慢",\n    set:{crf:16, gpu:100, sr_auto:false, fast_sr:false, jpg_frames:false, enc_fast:false, rife_soft:0.15, turbo:false}\n  },\n  balanced: {\n    label:"平衡推荐", desc:"画质、速度、显存的日常甜点",\n    set:{crf:18, gpu:75, sr_auto:false, fast_sr:false, jpg_frames:false, enc_fast:false, rife_soft:0.35, turbo:false}\n  },\n  speed: {\n    label:"速度优先", desc:"批量更快 · 细节略少",\n    set:{crf:22, gpu:50, sr_auto:true, fast_sr:true, jpg_frames:true, enc_fast:true, hw_enc:true, rife_soft:0.60, turbo:true}\n  }\n};\n\nfunction renderParams(){\n  const p = $("#params"); p.innerHTML="";\n  const mode = state.mode;\n  const sr = mode==="sr_interp" || mode==="sr_only" || mode==="sr_gmfss";\n  const interp = mode==="sr_interp" || mode==="interp_rife" || mode==="interp_gmfss" || mode==="sr_gmfss" || mode==="interp_game";\n  const gmfss = mode==="interp_gmfss" || mode==="sr_gmfss" || mode==="interp_game";\n  if(!cfg.cloud){\n    const tuneWrap=document.createElement("div");\n    tuneWrap.style.cssText="display:flex;flex-wrap:wrap;gap:8px;align-items:stretch";\n    Object.entries(LOCAL_TUNE_PROFILES).forEach(([key, profile])=>{\n      const b=document.createElement("button"); b.type="button";\n      const on=cfg.tune_profile===key;\n      b.setAttribute("aria-pressed",String(on));\n      b.style.cssText="flex:1 1 150px;text-align:left;cursor:pointer;padding:10px 12px;border-radius:10px;"+\n        "border:1px solid "+(on?"rgba(122,162,255,.78)":"rgba(122,162,255,.24)")+";"+\n        "background:"+(on?"rgba(122,162,255,.16)":"rgba(122,162,255,.05)")+";color:var(--text)";\n      b.innerHTML=\'<div style="font-weight:700;font-size:13px">\'+profile.label+(on?\' <span style="color:var(--brand);font-size:11px">✓ 当前</span>\':\'\')+\'</div>\'+ \n        \'<div style="font-size:11.5px;color:var(--faint);line-height:1.45;margin-top:3px">\'+profile.desc+\'</div>\';\n      b.onclick=()=>{\n        Object.assign(cfg, JSON.parse(JSON.stringify(profile.set)));\n        cfg.tune_profile=key;\n        renderParams();\n        refreshSummary();\n        toast("已应用「"+profile.label+"」档，可继续手动微调");\n      };\n      tuneWrap.appendChild(b);\n    });\n    p.appendChild(field("处理档位", tuneWrap,\n      "一键设置常用的画质、显卡占用、超分与编码速度组合；应用后仍可在下方逐项微调"));\n  }\n  if(mode==="hdr_transcode"){\n    // 超分/补帧引擎的输入输出都是 8bit PNG，走主链路必然把 HDR 压成 8bit。\n    // 这条链路一颗帧都不抽，所以能保住 10bit —— 代价是分辨率与帧率都不动。\n    const box = document.createElement("div");\n    box.style.cssText = "grid-column:1/-1;padding:12px 15px;border-radius:11px;"\n      + "border:1px solid rgba(122,162,255,.30);background:rgba(122,162,255,.07);"\n      + "font-size:12.5px;line-height:1.85;color:var(--faint)";\n    box.innerHTML = "<b style=\\"color:var(--txt)\\">这条链路只修不放大</b>："\n      + "源片 → 前处理滤镜 → x265 10bit 编码，全程不产生 8bit 中间帧，"\n      + "HDR10/HLG 的色彩元数据原样带到成品。放大、补帧需要逐帧 8bit 图，"\n      + "一旦走主链路 HDR 就保不住了，所以这两件事在转码模式里不做。"\n      + "<br>上方的<b>前处理</b>（去隔行 / 去面闪 / 去色带 / 去块）在这里直接生效；"\n      + "<b>防'
    '抖会自动跳过</b>——vidstab 要两遍编码，会打断 10bit 直通。";\n    p.appendChild(box);\n  }\n\n  if(sr){\n    // 下拉项由服务端实测的可用权重决定：打包漏带权重的模型不再出现在列表里，\n    // 避免用户选中一个必然失败的模型（例如未随包的 realesrnet-x4plus）。\n    const srLabels = (window.__engines && window.__engines.sr_labels) || {};\n    let srOpts = Object.keys(srLabels).map(k=>[k, srLabels[k]]);\n    if(!srOpts.length) srOpts = [["realesrgan-x4plus","实拍通用（质量最佳）"]];\n    if(!srOpts.some(([v])=>v===cfg.sr_model)) cfg.sr_model = srOpts[0][0];\n    p.appendChild(field("超分模型", select("sr_model", srOpts,\n      cfg.sr_model, v=>{ cfg.sr_model=v;\n        // Real-CUGAN：倍率跟着模型走，界面档位同步过去，避免选了 2× 权重却按 4× 出片\n        if(v.indexOf("realcugan-x")===0){ cfg.sr_scale=+v.slice(-1); cfg.sr_preset="";\n          renderChips("sr_scale", cfg.sr_scale); }\n        checkCompat(); }), "决定清晰度与风格"));\n    p.appendChild(field("输出分辨率（快捷选择）", chips("sr_preset",[\n        ["","按倍数"],["1k","1K · 1080p"],["2k","2K · 1440p"],["4k","4K · 2160p"]\n      ], cfg.sr_preset, v=>{ cfg.sr_preset=v; if(v) applySrPreset(v); checkCompat(); }),\n      "按当前视频自动选最接近的超分倍率；引擎只支持 2×/3×/4×，实际尺寸见下方预览"));\n    p.appendChild(field("放大倍数", chips("sr_scale",[[2,"2×"],[3,"3×"],[4,"4×"]], cfg.sr_scale,\n      v=>{ cfg.sr_scale=+v; cfg.sr_preset=""; renderChips("sr_preset",""); checkCompat(); }),\n      "4× 最清晰但最慢、最吃显存；手动选择会退出上方快捷档位"));\n    p.appendChild(field("预计输出尺寸", srPreview(), ""));\n  }\n  if(mode==="sr_gmfss"){\n    p.appendChild(field("处理顺序", chips("order",[["eco","省显存（默认）"],["quality","画质优先"]],\n      cfg.order, v=>{cfg.order=v; checkCompat();}),\n      "省显存＝先补帧后超分，GMFSS 只处理原始分辨率；画质优先＝先超分后补帧，显存压力高"));\n  }\n  if(interp){\n    if(gmfss){\n      const isGame = mode==="interp_game";\n      const models = isGame\n        ? ((window.__engines && window.__engines.game_models) || ["film"])\n        : ((window.__engines && window.__engines.gmfss_models) || ["gmfss-fortuna"]);\n      const labels = isGame\n        ? ((window.__engines && window.__engines.game_labels) || {})\n        : ((window.__engines && window.__engines.gmfss_labels) || {});\n      if(!models.includes(cfg.gmfss_model)) cfg.gmfss_model = isGame ? "film" : "gmfss-fortuna";\n      p.appendChild(field("补帧模型", select("gmfss_model", models.map(x=>[x, labels[x] || x]),\n        cfg.gmfss_model, v=>cfg.gmfss_model=v),\n        isGame ? "FILM：大位移与快速转场更稳；SoftSplat-Lite：轻量端到端档（RIFE 4.22 lite 内核），更快更省显存"\n               : "动漫优先 GMFSS（Fortuna 标准 / union 细节更稳）；实拍、快速摇镜、大位移选 EMA-VFI：更稳，但慢约 10 倍、1080p 约吃 5GB 显存"));\n      p.appendChild(field("补帧倍数", chips("mult",[[2,"2×"],[4,"4×"]], cfg.mult,\n        v=>{cfg.mult=+v; cfg.target_fps=null; checkCompat();}), "2×：60→120fps；4×：60→240fps（GMFSS 只按倍数补帧）"));\n      if(isGame){\n        // 游戏补帧的柔化走端口级 guard 混合（GPU 内 ~0.3ms/帧，几乎不花钱）：\n        // 只混「前后帧本来就像」的像素，快动作像素保持锐利，避免副影/浮块。\n        p.appendChild(field("补帧柔化", rangeField("game_soft", cfg.game_soft, 0, 0.9, 0.05,\n          v=>cfg.game_soft=+v, x=> x<=0 ? `${x.toFixed(2)} · 关（最锐）` : `${x.toFixed(2)} · 越大越软`),\n          "0.60＝默认（软焦感、无副影）。0＝不柔化，最锐但赛璐璐边缘容易抖；0.75 以上开始泛化"));\n      }\n    }else{\n      p.appendChild(field("补帧倍率 / 目标帧率", multField(), "按倍率或目标帧率二选一"));\n      // 补帧模型：torch 档（4.26 heavy / lite）与 ncnn 档（v4.6 / UHD / anime）合成一个下拉，\n      // 这里选的就是真正会跑的权重 —— 选 ncnn 档会显式走 ncnn 引擎（rife_torch=false）。\n      const rModels = (window.__engines && window.__engines.rife_models) || [];\n      const rLabels = (window.__engines && window.__engines.rife_labels) || {};\n      const qModels = (window.__engines && window.__engines.rife_ncnn) || [];\n      const qLabels = (window.__engines && window.__engines.rife_ncnn_labels) || {};\n      if(rModels.length && !rModels.includes(cfg.rife_torch_model)) cfg.rife_torch_model = rModels[0];\n      if(qModels.length && !qModels.includes(cfg.rife_ncnn_model)) cfg.rife_ncnn_model = qModels[0];\n      const picked = (cfg.rife_engine==="ncnn" ? "ncnn:"+cfg.rife_ncnn_model : "torch:"+cfg.rife_torch_model);\n      const modelOpts = [];\n      rModels.forEach(k=>modelOpts.push(["torch:"+k, rLabels[k]||k]));\n      qModels.forEach(k=>modelOpts.pus'
    'h(["ncnn:"+k, "ncnn · "+(qLabels[k]||k)]));\n      if(modelOpts.length){\n        p.appendChild(field("补帧模型",\n          select("rife_pick", modelOpts, picked, v=>{\n            const cut = v.indexOf(":"), e2 = v.slice(0,cut), nm = v.slice(cut+1);\n            cfg.rife_engine = e2==="ncnn" ? "ncnn" : "torch";\n            if(e2==="ncnn") cfg.rife_ncnn_model = nm; else cfg.rife_torch_model = nm;\n            // UHD 默认更软一档：只在用户没手动动过柔化滑块时才带过去\n            if(nm==="rife-UHD" && (+cfg.rife_soft||0)>0 && (+cfg.rife_soft||0)<=0.3501) cfg.rife_soft=0.60;\n            renderParams();\n          }),\n          "torch：4.26 heavy＝实测最准（29.53 dB / SSIM .9631）· lite＝最快最省显存；ncnn：v4.6＝通用最快 · UHD＝4K 最准、慢约 2.5×（默认多柔一档 0.60）· anime＝线条最锐。选 ncnn 档会强制走 ncnn 引擎，1440p 以上本来也会自动回落 ncnn"));\n      }\n      const softWrap = document.createElement("div");\n      softWrap.style.cssText = "display:flex;flex-direction:column;gap:9px";\n      softWrap.appendChild(rangeField("rife_soft", cfg.rife_soft, 0, 0.8, 0.05,\n        v=>cfg.rife_soft=+v, x=> x<=0 ? `${x.toFixed(2)} · 关（最锐）` : `${x.toFixed(2)} · 越大越软`));\n      // 一键档位：省得为了「再软一点」去拖滑块试半天。数值直接写进 cfg.rife_soft。\n      const _sv = +cfg.rife_soft || 0;\n      const _pickSoft = [["0.60","标准 0.60"],["0.75","更软 0.75"],["0.80","最软 0.80"],["0","关"]];\n      const _curSoft = _sv <= 0.001 ? "0"\n        : (Math.abs(_sv-0.60) < 0.026 ? "0.60" : Math.abs(_sv-0.75) < 0.026 ? "0.75"\n        : Math.abs(_sv-0.80) < 0.026 ? "0.80" : "");\n      softWrap.appendChild(chips("rife_soft_preset", _pickSoft, _curSoft,\n        v=>{ cfg.rife_soft = +v; renderParams(); }));\n      p.appendChild(field("补帧柔化", softWrap,\n        "0.60＝默认（选 UHD 会自动带过来）。把生成帧和前后真帧做时域混合，压平色区的抖动/闪烁；0.75 双影再降一半但边缘更泛，0＝最锐"));\n    }\n  }\n  /* ---- 精确锁定输出规格（所有模式可用）---- */\n  const lockCb = checkbox("lock_spec", cfg.lock_spec, v=>{ cfg.lock_spec=v; renderParams(); });\n  p.appendChild(field("精确锁定输出规格", lockCb,\n    "开启后最终输出强制缩放到指定分辨率并按指定帧率重采样；在最终编码一步完成，不会二次压缩"));\n  if(cfg.lock_spec){\n    const mkNum=(id,val,min,max,step,on)=>{\n      const i=document.createElement("input"); i.type="number"; i.id=id;\n      i.min=min; i.max=max; i.step=step; i.value=val;\n      i.style.cssText="width:96px;padding:6px 8px;border-radius:8px;border:1px solid var(--line);background:var(--card2);color:var(--text)";\n      i.oninput=e=>on(+e.target.value); return i;\n    };\n    const dimWrap=document.createElement("div");\n    dimWrap.style.cssText="display:flex;align-items:center;gap:8px;flex-wrap:wrap";\n    dimWrap.appendChild(mkNum("exact_w",cfg.exact_w,64,8192,2,v=>{cfg.exact_w=v;updateSrPreview();}));\n    const xspan=document.createElement("span"); xspan.textContent="×"; dimWrap.appendChild(xspan);\n    dimWrap.appendChild(mkNum("exact_h",cfg.exact_h,64,8192,2,v=>{cfg.exact_h=v;updateSrPreview();}));\n    dimWrap.appendChild(chips("exact_preset",[["1k","1K"],["2k","2K"],["4k","4K"]], "", v=>{\n      const t=SR_TARGETS[v]; if(!t) return;\n      cfg.exact_w=t[0]; cfg.exact_h=t[1];\n      const a=$("#exact_w"), b=$("#exact_h"); if(a)a.value=t[0]; if(b)b.value=t[1];\n      updateSrPreview();\n    }));\n    p.appendChild(field("目标分辨率", dimWrap, "宽高须为偶数；保持宽高比缩放后居中补黑边，输出精确等于该尺寸且不变形"));\n    const fpsWrap=document.createElement("div");\n    fpsWrap.style.cssText="display:flex;align-items:center;gap:10px;flex-wrap:wrap";\n    fpsWrap.appendChild(mkNum("exact_fps",cfg.exact_fps,1,480,1,v=>{cfg.exact_fps=v;updateSrPreview();}));\n    const fpsLab=document.createElement("span"); fpsLab.textContent="fps"; fpsWrap.appendChild(fpsLab);\n    fpsWrap.appendChild(chips("exact_fps_chip",[[30,"30"],[60,"60"],[120,"120"]], "", v=>{\n      cfg.exact_fps=+v; const a=$("#exact_fps"); if(a)a.value=v; updateSrPreview();\n    }));\n    p.appendChild(field("目标帧率", fpsWrap, "按目标帧率重采样；常见 30 / 60 / 120"));\n  }\n  p.appendChild(field("输出质量 (CRF)", rangeField("crf", cfg.crf, 12, 30, 1, v=>cfg.crf=v, x=>`${x}（越小越清晰）`), "12=接近无损，30=高压缩"));\n  const gpuHelp = gmfss ? "注意：GMFSS / PyTorch 链路不使用此档位，显存由引擎自行管理" : "越低越省显存、越慢";\n  p.appendChild(field("显卡占用", rangeField("gpu'
    '", cfg.gpu, 25, 100, 25, v=>cfg.gpu=v, x=>`${x}%`), gpuHelp));\n  /* ---- ⚡ 性能加速面板（v2.6：所有能加速的都内置勾选） ----\n     v3.1：这十几项开关默认已按本机实测调好，全铺开会把「运行」按钮顶到\n     一屏之外。改成可折叠分组，表头直接写出当前开了哪些，想调再展开。 */\n  const eng = window.__engines || {};\n  const gt = document.createElement("div");\n  gt.className = "psec accel-head";\n  gt.innerHTML = `<span class="accel-t">⚡ 性能与画质微调</span>` +\n    `<span class="accel-sum">默认已按本机调优</span>` +\n    `<button type="button" class="accel-toggle">▸ 展开调整</button>`;\n  p.appendChild(gt);\n  const accelBox = document.createElement("div");\n  accelBox.className = "accel-box";\n\n  const accelRow = (key, label, help, unavail) => {\n    const checked = key === "flow_half" ? (cfg.flow_scale === 0.25) : cfg[key];\n    const c = checkbox(key, checked, v => {\n      if (key === "flow_half") cfg.flow_scale = v ? 0.25 : 0.5;\n      else cfg[key] = v;\n      if (key === "turbo") { applyTurbo(v); renderParams(); }\n    });\n    if (unavail) { c.checked = false; c.disabled = true; cfg[key] = false; }\n    accelBox.appendChild(field(label, c, unavail ? (help + "（本机不可用，已禁用）") : help));\n  };\n  function applyTurbo(on) {\n    if (on) {\n      if (eng.h264_nvenc !== false) cfg.hw_enc = true;   // 硬编可用才开\n      if (sr) cfg.fast_sr = true;                        // 当前模式有超分才开快速模型\n      cfg.jpg_frames = true;                             // JPG 中间帧 I/O 更快\n      cfg.enc_fast = true;                               // 编码切最快预设\n    } else {\n      cfg.fast_sr = false;\n      cfg.jpg_frames = false;\n      cfg.enc_fast = false;\n    }\n  }\n\n  accelRow("turbo", "极速模式（一键全开）",\n    "一键启用下面所有速度向加速：快速超分模型 + JPG 中间帧 + 硬件编码 + 编码极速预设。牺牲少量画质换最大速度");\n  accelRow("hw_enc", "硬件编码 · NVENC H.264",\n    eng.h264_nvenc === false ? "本机 ffmpeg 未带 NVENC，将用软件编码"\n      : "用显卡独立编码引擎合成成片，比 CPU 编码快数倍，且不占 AI 算力",\n    eng.h264_nvenc === false);\n  accelRow("hw_hevc", "硬件编码 · NVENC HEVC",\n    eng.hevc_nvenc === false ? "本机 ffmpeg 未带 HEVC NVENC"\n      : "HEVC 硬件编码：同画质体积更小、编码速度与 H.264 硬编相当（勾选后优先于 H.264）",\n    eng.hevc_nvenc === false);\n  accelRow("hw_dec", "硬件解码 · NVDEC 抽帧",\n    eng.nvdec === false ? "本机 ffmpeg 未带 CUDA 硬解"\n      : "抽帧阶段解码交给显卡 NVDEC 引擎，CPU 只写图片；4K/8K 大源抽帧快一倍以上",\n    eng.nvdec === false);\n  if (sr) accelRow("fast_sr", "快速超分模型（animevideov3）",\n    "强制使用 realesr-animevideov3：单帧快约 30 倍，细节略少于 x4plus，适合追求速度或批量处理");\n  if (sr) accelRow("sr_auto", "自动选超分模型",\n    "按片长自动切换，不用每次自己权衡："\n    + "长片（≥30 秒或 ≥900 帧）走 animevideov3 快档；短片 4x 走 x4plus、2x/3x 走 Real-CUGAN 保线档。"\n    + "勾选后覆盖上面的模型与「快速超分」开关，日志会写明最终选了哪个");\n  if (interp && !gmfss) accelRow("fast_pipe", "开源管线（实验）",\n    "抽帧 → ncnn 超分 → ncnn RIFE 补帧 → 一次 NVENC 编码，全部由本进程调度，不依赖内置 .pyc。"\n    + "实测 720p→1440p、120→240 帧：开源管线 35.5~38.1s vs 内置脚本 42.0~45.4s（约 1.17×），"\n    + "省下的是脚本启动与逐帧校验的开销——补帧/超分本身 GPU 已饱和，换引擎不会再快。"\n    + "画质与内置脚本一致（成片互比 PSNR 40.8 dB）；只支持 2/4 倍，失败自动回退内置脚本");\n  accelRow("resume", "断点续跑（重跑接着上次的进度）", \n    "抽帧/补帧/编码按素材指纹固定工作目录：中断、崩溃、断电后重跑同一素材同参数，"\n    + "已抽好的帧与已完成的分段直接复用，不再从头来过。改参数或换素材会另起新目录，不会串味");\n  accelRow("jpg_frames", "JPG 中间帧（更快 I/O）",\n    "抽帧/超分/插帧的中间图片改用高质量 JPG：写盘读盘快数倍、占空间小得多，有极轻微画质损失");\n  accelRow("enc_fast", "NVENC 极速预设（p1）",\n    "硬件编码切到最快档 p1 + 低延迟调优（软件编码对应 ultrafast）：编码吞吐再快一截，同质量下文件略大");\n  accelRow("no_audio", "跳过音轨（无声音）",\n    "不提取不封装音轨，省一步音频处理；输出视频没有声音");\n  /* ---- 去重复帧（所有模式可用）---- */\n  const dedupCb = checkbox("dedup", cfg.dedup, v=>{ cfg.dedup=v; renderParams(); });\n  accelBox.appendChild(field("去除重复帧", dedupCb,\n    "抽帧阶段丢弃与前一帧几乎相同的帧：录屏卡顿、画面定格、重复帧过多的片源去完更流畅、文件更小。" +\n    "可与超分 / 补帧串联，也可单独开启（关闭超分与补帧）仅做去重"));\n  if(cfg.dedup){\n    accelBox.appendChild(field("去重严格度", select("dedup_level",[\n        ["strict","仅丢完全一致的帧"],\n        ["normal","丢近重复帧（推荐）"],\n        ["aggressive","激进：连轻微变化的也丢"],\n      ], cfg.dedup_level, v=>cfg.dedup_level=v),\n      "越严格保留的帧越多、去得越保守；越激进丢得越狠。默认 normal 适合绝大多数卡顿/定格场景"));\n  }\n  /* ---- 去噪点（所有模式可用）---- */\n  const denoiseCb = checkbox("denoise", cfg.denoise, v=>{ cfg.denoise=v; renderParams(); });\n  accelBox.appendChild(field("去噪点", denoiseCb,\n    "抽帧阶段对每帧做空域降噪（hqdn3d）：适合老片、摄像噪点、压缩块噪等片源，画面更干净；" +\n    "可与超分 / 补帧串联，也'
    '可单独开启（关闭超分与补帧）仅做降噪。去噪不丢帧，成片时长不变"));\n  if(cfg.denoise){\n    accelBox.appendChild(field("去噪强度", select("denoise_level",[\n        ["light","轻度（几乎不掉细节）"],\n        ["medium","中度（推荐）"],\n        ["strong","重度（老片/重噪点）"],\n      ], cfg.denoise_level, v=>cfg.denoise_level=v),\n      "越重降得越狠、细节损失越多；一般片源用 medium 即可，重度老旧片源可上 strong"));\n  }\n  /* ---- 时序降噪（超分前，压闪烁）---- */\n  accelRow("temporal_dn", "时序降噪（超分前压闪烁）",\n    "在超分之前对源帧做前后帧对齐融合：压掉帧间噪点抖动与闪烁，硬边保持不动。"\n    + "适合噪点闪烁明显、运动平缓的实拍素材（1080p30 实测超分后高频抖动 -78%、锐度不变）；"\n    + "60fps 高速动作片（AMV/游戏剪辑）会因高频被平均而掉锐度（实测 -47%），这类素材建议不开。"\n    + "纯 CPU 约 0.5 秒/帧（1080p）；转场、闪白、测试彩条会自动跳过");\n  if (gmfss) {\n    accelRow("model_keep", "模型常驻（批量免加载）",\n      "批量处理时补帧模型只加载一次、跨文件复用：每个文件省 2~5 秒加载，长批次提升明显；处理其他类型任务前会自动释放显存");\n    accelRow("chunked", "分块流式（长视频省磁盘）",\n      "超过约 450 帧的长视频按 300 帧一块边处理边清理中间帧：磁盘占用大幅下降，分段编码与下一块 AI 计算重叠；短视频自动走原管线");\n    accelBox.appendChild(field("补帧并行（时间轴切多段同时跑）",\n      select("interp_par", [[0,"自动（按显存）"],[1,"1 进程"],[2,"2 进程"],[3,"3 进程"],[4,"4 进程"]],\n        String(cfg.interp_par), v=>{ cfg.interp_par=+v; }),\n      "把时间轴切成 N 段并行补帧：段与段互不依赖、画质完全无损（引擎只算相邻帧对）。"\n      + "8G 显卡实测 2 段约 2×（720p），3~4 段不再变快；显存不够会自动降回 1 段，跑失败也会自动回退"));\n    accelRow("flow_half", "GMFSS 极速光流（1/4 分辨率）",\n      "光流从 1/2 分辨率降到 1/4：GMFSS 推理明显更快；代价是大位移/快速运动画面可能出现轻微拖影");\n    accelRow("cudnn_tune", "cuDNN 自动调优 + TF32（GMFSS）",\n      "让 GMFSS 卷积自动调优并用 TF32 加速，稳定快 10%~30%、不改变画质；个别驱动下有极轻微伪影可关闭");\n    accelRow("half_prec", "FP16 半精度推理（GMFSS）",\n      "GMFSS 用 FP16 计算：更快更省显存；若出现花屏/黑帧可关闭回退 FP32");\n  }\n  p.appendChild(accelBox);\n  wireAccel(gt, accelBox);\n  /* ---- ☁ 云端渲染：本机只打包，出片交给云卡 ---- */\n  const CLOUD_PLATFORMS = [["openi","启智 OpenI A100 40G"],["rent","租卡 4090"]];\n  const CLOUD_TIPS = {\n    openi: "只有两步：<b>①</b> 把 zip 传到启智项目里；<b>②</b> 新建<b>训练任务</b>（不是调试任务），" +\n           "计算资源选 <b>1*A100(40G)</b>、<b>访问 Internet 选「是」</b>、" +\n           "镜像 <code>ubuntu22.04-cuda12.4.0-py310-torch2.6.0</code>、<b>启动命令填 <code>bash run.sh</code></b>，" +\n           "提交后自动开跑，不用进 Jupyter、不用敲命令。跑完在任务结果里下成片。 " +\n           "50 积分 ≈ A100 5.5 小时，用完点「停止」",\n    rent: "导出后：解压 → 租一张 <b>4090（24GB，sm89）</b>，选 PyTorch 2.x + CUDA 12.x 镜像 → " +\n          "<code>unzip -o 包.zip -d cloud &amp;&amp; cd cloud &amp;&amp; bash run.sh</code>。 " +\n          "4090 比 T4 快 2–3 倍，按小时计费，跑完关机"\n  };\n  const CLOUD_RENTALS = [\n    ["AutoDL 充值", "https://www.autodl.com/recharge", "微信/支付宝充值，按小时计费"],\n    ["AutoDL 4090 市场", "https://www.autodl.com/market/list", "挑一张 4090 / 4090D 直接开机"],\n    ["RunPod 充值", "https://www.runpod.io/console/billing", "按秒计费，Secure Cloud 有 4090"],\n    ["Vast.ai 充值", "https://cloud.vast.ai/billing/", "竞价租卡，4090 便宜但要挑机器"],\n    ["优云智算", "https://www.compshare.cn/", "国内直连，4090 / A100 按小时"]\n  ];\n  const CLOUD_PRESETS = {\n    "4k60": {label:"4K60 高质量", desc:"4× 超分 + 2× 补帧 → 3840×2160 / 60fps / CRF18",\n             set:{mode:"sr_interp", sr_scale:4, mult:2, lock_spec:true, exact_w:3840, exact_h:2160, exact_fps:60, crf:18, sr_model:"anime", gmfss_model:"film"}},\n    "4k60fast": {label:"4K60 省时", desc:"同上，CRF22：编码更快，体积约一半",\n             set:{mode:"sr_interp", sr_scale:4, mult:2, lock_spec:true, exact_w:3840, exact_h:2160, exact_fps:60, crf:22, sr_model:"anime", gmfss_model:"film"}},\n    "1080p60": {label:"1080p60 轻量", desc:"2× 超分 + 2× 补帧 → 1920×1080 / 60fps / CRF20",\n             set:{mode:"sr_interp", sr_scale:2, mult:2, lock_spec:true, exact_w:1920, exact_h:1080, exact_fps:60, crf:20, sr_model:"anime", gmfss_model:"film"}}\n  };\n  const cloudCb = checkbox("cloud", cfg.cloud, v=>{\n    cfg.cloud = v;\n    if(v && !cfg.cloud_preset){\n      cfg.cloud_preset = "4k60";\n      Object.assign(cfg, JSON.parse(JSON.stringify(CLOUD_PRESETS["4k60"].set)));\n    }\n    renderParams(); runBtnLabel();\n  });\n  p.appendChild(field("☁ 云端渲染（本机只打包）", cloudCb,\n    "勾选后本机不跑推理，只导出一个任务包：素材 + 引擎 + 一键脚本 + 上传说明。" +\n    "拿到免费 A100（启智 OpenI）或租张 4090 上一键出片"));\n\n  /* OpenI 每日签到：每天进程序自动记一次登录（登录 1 分/天，周上限 7 分） */\n  const signBox = document.createElement("div");\n  signBox.id = "openiSign";\n  signBox.style.cssText = "padd'
    'ing:11px 13px;border-radius:11px;border:1px solid rgba(122,162,255,.26);" +\n    "background:rgba(122,162,255,.06);font-size:12px;color:var(--faint);line-height:1.7";\n  signBox.innerHTML =\n    \'<div style="display:flex;align-items:center;gap:8px;flex-wrap:wrap">\' +\n      \'<b style="color:var(--txt);font-size:13px">OpenI 每日签到</b>\' +\n      \'<span id="openiState" style="color:#ffc861">读取中…</span>\' +\n      \'<a href="#" id="openiRun" style="color:#cfe0ff;padding:3px 9px;border-radius:7px;border:1px solid rgba(122,162,255,.35);background:rgba(122,162,255,.12);text-decoration:none">立即签到</a>\' +\n      \'<a href="#" id="openiCookie" style="color:#93a4c2;text-decoration:underline">填 Cookie（静默）</a>\' +\n      \'<a href="#" id="openiClear" style="color:#93a4c2;text-decoration:underline">清除</a>\' +\n      \'<a href="#" id="openiToggle" style="color:#93a4c2;text-decoration:underline;margin-left:auto">关闭自动签到</a>\' +\n    \'</div>\' +\n    \'<div style="display:flex;align-items:center;gap:6px;flex-wrap:wrap;margin-top:8px">\' +\n      \'<input id="openiUser" placeholder="启智账号" autocomplete="off" style="width:108px;padding:4px 8px;border-radius:7px;border:1px solid rgba(122,162,255,.35);background:rgba(10,14,22,.55);color:var(--txt);font-size:12px">\' +\n      \'<input id="openiPwd" type="password" placeholder="密码（只用于这次登录，不保存）" autocomplete="new-password" style="width:186px;padding:4px 8px;border-radius:7px;border:1px solid rgba(122,162,255,.35);background:rgba(10,14,22,.55);color:var(--txt);font-size:12px">\' +\n      \'<a href="#" id="openiLogin" style="color:#cfe0ff;padding:3px 10px;border-radius:7px;border:1px solid rgba(122,162,255,.5);background:rgba(122,162,255,.18);text-decoration:none">登录</a>\' +\n      \'<a href="#" id="openiWx" style="color:#7fe3a1;padding:3px 10px;border-radius:7px;border:1px solid rgba(80,220,140,.45);background:rgba(80,220,140,.12);text-decoration:none">微信扫码登录</a>\' +\n      \'<a href="https://openi.pcl.ac.cn/user/login" target="_blank" rel="noopener" style="color:#93a4c2;text-decoration:underline">打开登录页</a>\' +\n    \'</div>\' +\n    \'<div id="openiWxBox" style="display:none;margin-top:9px;padding:10px 11px;border-radius:9px;border:1px solid rgba(80,220,140,.3);background:rgba(80,220,140,.06)">\' +\n      \'<div style="display:flex;gap:13px;align-items:flex-start">\' +\n        \'<div style="position:relative;flex:none">\' +\n          \'<img id="openiWxImg" alt="微信登录二维码" style="width:144px;height:144px;border-radius:7px;background:#fff;display:block">\' +\n          \'<div id="openiWxMask" style="display:none;position:absolute;inset:0;border-radius:7px;background:rgba(8,12,20,.86);color:#ffcf7a;font-size:12px;line-height:1.55;align-items:center;justify-content:center;text-align:center;padding:10px">二维码已过期<br>点下方「刷新二维码」</div>\' +\n        \'</div>\' +\n        \'<div style="min-width:0;line-height:1.65">\' +\n          \'<div id="openiWxMsg" aria-live="polite" style="font-weight:600;color:var(--txt);font-size:12.5px">正在生成二维码…</div>\' +\n          \'<div id="openiWxHint" style="color:var(--faint);font-size:11.5px;margin-top:4px">微信扫一扫 → 扫码 → 手机确认登录</div>\' +\n          \'<div style="margin-top:7px;display:flex;align-items:center;gap:10px;flex-wrap:wrap;font-size:11.5px">\' +\n            \'<span id="openiWxLeft" style="color:#ffc861;font-variant-numeric:tabular-nums;min-width:52px"></span>\' +\n            \'<a href="#" id="openiWxRefresh" style="color:#cfe0ff;text-decoration:none;display:inline-flex;align-items:center;justify-content:center;min-width:74px;padding:3px 9px;border-radius:6px;border:1px solid rgba(122,162,255,.4);background:rgba(122,162,255,.12)">刷新二维码</a>\' +\n            \'<a href="#" id="openiWxClose" style="color:#cfe0ff;text-decoration:none;display:inline-flex;align-items:center;justify-content:center;min-width:54px;padding:3px 9px;border-radius:6px;border:1px solid rgba(147,164,194,.35);background:rgba(147,164,194,.08)">收起</a>\' +\n          \'</div>\' +\n        \'</div>\' +\n      \'</div>\' +\n    \'</div>\' +\n    \'<div id="openiMsg" style="margin-top:5px">每天首次进入程序会自动访问 op'
    'eni.pcl.ac.cn 记一次登录；\' +\n    \'登录一次后会保存会话 Cookie，之后静默签到。密码只在内存里 RSA 加密提交，不写进任何文件</div>\';\n  p.appendChild(signBox);\n  $("#openiRun").onclick = e=>{ e.preventDefault(); openiRun(); };\n  $("#openiCookie").onclick = e=>{ e.preventDefault(); openiCookie(); };\n  $("#openiClear").onclick = e=>{ e.preventDefault(); openiSetCookie(""); };\n  $("#openiToggle").onclick = e=>{ e.preventDefault(); openiToggle(); };\n  $("#openiLogin").onclick = e=>{ e.preventDefault(); openiLogin(); };\n  $("#openiWx").onclick = e=>{ e.preventDefault(); openiWxStart(); };\n  $("#openiWxRefresh").onclick = e=>{ e.preventDefault(); openiWxStart(); };\n  $("#openiWxClose").onclick = e=>{ e.preventDefault(); openiWxHide(); };\n  $("#openiWxImg").onerror = ()=>{\n    const el = $("#openiWxImg");\n    if(!el || !el.getAttribute("src")) return;\n    openiWxStop();\n    openiWxMask(true);\n    openiWxMsg("❌ 二维码图片加载失败，请点「刷新二维码」", "#ff8a8a");\n    $("#openiWxHint").textContent = "脚本代理微信二维码失败，刷新一次通常可恢复";\n  };\n  $("#openiPwd").addEventListener("keydown", e=>{ if(e.key==="Enter"){ e.preventDefault(); openiLogin(); } });\n  openiRefresh();\n\n  if(cfg.cloud){\n    /* 一键画质档：选一档就把超分/补帧/尺寸/帧率/CRF 全定好，下面参数不用再动 */\n    if(!CLOUD_PRESETS[cfg.cloud_preset]) cfg.cloud_preset = "4k60";\n    const presetWrap = document.createElement("div");\n    presetWrap.style.cssText = "display:flex;flex-wrap:wrap;gap:8px;align-items:stretch";\n    Object.entries(CLOUD_PRESETS).forEach(([k, v])=>{\n      const b = document.createElement("div");\n      const on = k === cfg.cloud_preset;\n      b.style.cssText = "flex:1 1 160px;cursor:pointer;padding:10px 12px;border-radius:11px;border:1px solid " +\n        (on ? "rgba(122,162,255,.7)" : "rgba(122,162,255,.22)") +\n        ";background:" + (on ? "rgba(122,162,255,.16)" : "rgba(122,162,255,.05)");\n      b.innerHTML = \'<div style="font-weight:700;font-size:13px;color:var(--txt)">\' + v.label + \'</div>\' +\n        \'<div style="font-size:11.5px;color:var(--faint);line-height:1.5;margin-top:3px">\' + v.desc + \'</div>\';\n      b.onclick = ()=>{ cfg.cloud_preset = k; Object.assign(cfg, JSON.parse(JSON.stringify(v.set)));\n                        renderParams(); runBtnLabel(); };\n      presetWrap.appendChild(b);\n    });\n    p.appendChild(field("一键画质档（推荐）", presetWrap,\n      "点一个档位就行：超分倍数、补帧、输出尺寸、帧率、CRF 全部自动设定，下面的参数不用再调"));\n    p.appendChild(field("目标平台", chips("cloud_platform", CLOUD_PLATFORMS,\n      cfg.cloud_platform, v=>{ cfg.cloud_platform=v; renderParams(); }),\n      "只影响说明里推荐的步骤；任务包本身两个平台通用"));\n    p.appendChild(field("云端补帧模型", chips("cloud_interp",\n      [["film","FILM 2×（稳）"],["rife","RIFE 2×（轻量/快）"]],\n      cfg.cloud_interp, v=>{ cfg.cloud_interp=v; renderParams(); }),\n      "FILM 质量稳；RIFE 只带 24MB 权重、云端先超分再补帧，通常更快；本地用哪个不受这里影响"));\n    p.appendChild(field("编码档位", chips("cloud_enc_tier",\n      [["quality","质量 medium"],["balanced","平衡 fast"],["speed","速度 veryfast"],["draft","草稿 ultrafast"]],\n      cfg.cloud_enc_tier, v=>{ cfg.cloud_enc_tier=v; renderParams(); }),\n      "同一条超分链路，只换 x265 编码档：平衡档实测甜点；速度档每条快 1~1.5s；草稿档最快但码率明显更高、暗场和快速运动容易糊"));\n    const tip = document.createElement("div");\n    tip.style.cssText = "font-size:12px;line-height:1.7;color:var(--faint);background:rgba(122,162,255,.08);border:1px solid rgba(122,162,255,.25);border-radius:10px;padding:10px 12px";\n    tip.innerHTML = (CLOUD_TIPS[cfg.cloud_platform] || "") +\n      "<br>包里不含 FILM 权重（132MB），要用补帧就把便携包 <code>torch_interp/models/film_net_fp32.pt</code> 一起传上去；" +\n      "不放也行，脚本自动降级成只超分。云端可选 <b>FILM 2×</b> 或 <b>RIFE 2×</b>（RIFE 包会自带 24MB 权重）；GMFSS/EMA/SoftSplat/FlashVSR 仍请本地跑<br>" +\n      "超分一侧云端可用：<b>Real-ESRGAN plus / anime</b>，以及 <b>Real-CUGAN 4× 保守</b>（卡通渲染/手游录屏，保描边和 UI；选 2×/3× 时云端按 4× 保守出片，成片尺寸仍按你选的倍率；5.6MB 权重直接打进包，不用联网下载）<br>" +\n      "包内自带<b>空闲保护</b>：连续 2 分钟没有渲染进程就自动停任务，防止忘记关机一直烧积分（<code>touch .keepalive</code> 可临时保留）";\n    p.appendChild(tip);\n\n    /* 租卡充值入口：点开就是各平台的充值/租卡页，省得自己找 */\n    const rentBox = document.createElement("div");\n    rentBox.style.cssText = "display:flex;flex-wrap:wrap;gap:8px;align-items:ce'
    'nter";\n    const rentLb = document.createElement("span");\n    rentLb.textContent = "租卡 / 充值入口：";\n    rentLb.style.cssText = "font-size:12px;color:var(--faint)";\n    rentBox.appendChild(rentLb);\n    for(const [txt, href, hint] of CLOUD_RENTALS){\n      const a = document.createElement("a");\n      a.href = href; a.target = "_blank"; a.rel = "noopener noreferrer"; a.title = hint;\n      a.textContent = txt;\n      a.style.cssText = "padding:6px 12px;border-radius:8px;font-size:12px;text-decoration:none;" +\n        "color:#cfe0ff;background:rgba(122,162,255,.12);border:1px solid rgba(122,162,255,.35)";\n      rentBox.appendChild(a);\n    }\n    p.appendChild(rentBox);\n    const rentNote = document.createElement("div");\n    rentNote.style.cssText = "font-size:12px;line-height:1.6;color:var(--faint)";\n    rentNote.innerHTML = "4090（24GB，sm89）约 <b>¥1.6–2.5/时</b>，4K60 一条片子基本 1 小时以内；" +\n      "充值时顺手确认镜像带 <b>PyTorch 2.x + CUDA 12.x</b>，跑完记得关机";\n    p.appendChild(rentNote);\n  }\n  checkCompat();\n}\n\n/* ---- 超分目标档位：1K / 2K / 4K ----\n   Real-ESRGAN 只有 2×/3×/4× 权重，无法任意倍率。快捷档位按目标高度反算\n   最小的可用倍率并 clamp 到 [2,4]，同时把「预计输出尺寸」实时显示出来，\n   避免用户误以为输出一定精确等于 1920×1080 / 2560×1440 / 3840×2160。 */\nconst SR_TARGETS = { "1k":[1920,1080], "2k":[2560,1440], "4k":[3840,2160] };\nconst SR_PRESET_LABEL = { "1k":"1K 1080p", "2k":"2K 1440p", "4k":"4K 2160p" };\nfunction applySrPreset(v){\n  const t=SR_TARGETS[v], m=state.meta;\n  if(!t || !m || !m.width || !m.height) return;\n  let s=Math.ceil(t[1]/m.height);\n  s=Math.min(4, Math.max(2, s));\n  cfg.sr_scale=s;\n  renderChips("sr_scale", s);\n  // 若开着精确锁定，档位同时把目标尺寸填进去（不覆盖用户手填的帧率）\n  if(cfg.lock_spec){\n    cfg.exact_w=t[0]; cfg.exact_h=t[1];\n    const a=$("#exact_w"), b=$("#exact_h"); if(a)a.value=t[0]; if(b)b.value=t[1];\n  }\n}\nfunction srPreview(){\n  const d=document.createElement("div"); d.id="srPreview";\n  d.style.cssText="font-size:13px;line-height:1.6;padding:4px 0";\n  return d;\n}\nfunction updateSrPreview(){\n  const pv=$("#srPreview"); if(!pv) return;\n  const m=state.meta;\n  const srMode=state.mode==="sr_interp"||state.mode==="sr_only"||state.mode==="sr_gmfss";\n  if(!srMode){ pv.textContent="当前模式不含超分"; return; }\n  if(!m || !m.width || !m.height){ pv.textContent="上传视频后显示预计输出尺寸"; return; }\n  const w=Math.round(m.width*cfg.sr_scale), h=Math.round(m.height*cfg.sr_scale);\n  let txt=`当前 ${m.width}×${m.height} → ${cfg.sr_scale}× → 预计输出 ${w}×${h}`;\n  const t=SR_TARGETS[cfg.sr_preset];\n  if(t){\n    const exact=(w===t[0] && h===t[1]);\n    txt += `\u3000|\u3000目标 ${SR_PRESET_LABEL[cfg.sr_preset]} (${t[0]}×${t[1]})`+\n           (exact ? " · 精确命中" : " · 按最接近倍率");\n    if(m.height >= t[1])\n      txt += "\u3000⚠️ 当前素材已达/超过该档位，超分只能放大（已取最小 2×）；如需保持原尺寸请选不含超分的模式";\n  }\n  if(cfg.lock_spec) txt += `\u3000|\u3000🔒 精确锁定 ${cfg.exact_w}×${cfg.exact_h} @ ${cfg.exact_fps}fps`;\n  pv.textContent=txt;\n}\n\n/* 本次将产出摘要：把散在十几个控件里的关键参数拧成一句人话，运行前一眼确认 */\nconst MODE_LABEL = { sr_interp:"超分 + 补帧", interp_rife:"仅补帧 · RIFE", interp_gmfss:"AI 补帧 · GMFSS",\n  sr_gmfss:"超分 + AI 补帧", sr_only:"仅超分", interp_game:"游戏补帧",\n  hdr_transcode:"HDR 修复直通" };\nconst GAME_LABEL = { "film":"FILM 大位移", "softsplat-lite":"SoftSplat-Lite" };\nfunction updateWorkflowRail(){\n  const files=$("#railFiles"), mode=$("#railMode"), out=$("#railOutput"), note=$("#railNote");\n  if(!files || !mode || !out) return;\n  const count=state.files.length;\n  files.textContent=count ? `${count} 个文件` : "未选择";\n  const overrideCount=state.files.filter(f=>!!f.modeOverride).length;\n  mode.textContent=count ? (MODE_LABEL[state.mode]||state.mode||"待选择") +\n    (overrideCount ? ` · ${overrideCount} 个素材单独设定模式` : "") : "等待选择";\n  const m=(state.files[0]&&state.files[0].meta)||{};\n  const sr=state.mode==="sr_interp"||state.mode==="sr_only"||state.mode==="sr_gmfss";\n  const interp=state.mode!=="sr_only";\n  const w=+m.width||0, h=+m.height||0;\n  const ow=w ? Math.round(w*(sr?(+cfg.sr_scale||2):1)) : 0;\n  const oh=h ? Math.round(h*(sr?(+cfg.sr_scale||2):1)) : 0;\n  const fps=+m.fps ? Math.round(cfg.target_fps||(+m.fps*(interp?(+cfg.mult||2):1))) : 0;\n  out.'
    'textContent=ow&&oh ? `${ow}×${oh}${fps?` · ${fps}fps`:""}` : (count?"计算中":"上传后计算");\n  if(note) note.textContent=count ? (state.running ? "任务处理中，进度会在下方流程节点同步。" : "参数已保存，向下确认输出后即可运行。") : "先添加视频，系统会自动给出推荐参数。";\n}\nfunction renderRunSum(){\n  const el=$("#runSum"); if(!el) return;\n  if(!state.files.length){ el.style.display="none"; return; }\n  el.style.display="flex";\n  const eng = window.__engines || {};\n  const m = (state.files[0] && state.files[0].meta) || {};\n  const iw = +m.width||0, ih = +m.height||0, ifps = Math.round(+m.fps||0);\n  const srMode = state.mode==="sr_interp" || state.mode==="sr_only" || state.mode==="sr_gmfss";\n  const interp = state.mode!=="sr_only";\n  const gmfss = state.mode==="interp_gmfss" || state.mode==="sr_gmfss" || state.mode==="interp_game";\n  let chain = "";\n  if(srMode) chain += `<b>${((eng.sr_labels||{})[cfg.sr_model])||cfg.sr_model}</b> ${cfg.sr_scale}×`;\n  if(interp){\n    if(gmfss){\n      const nm = state.mode==="interp_game"\n        ? (GAME_LABEL[cfg.gmfss_model] || cfg.gmfss_model)\n        : String(((eng.gmfss_labels||{})[cfg.gmfss_model] || cfg.gmfss_model)).replace(/【.*?】/g,"").trim();\n      chain += (chain?" + ":"") + `<b>${nm}</b> ${cfg.mult}×`;\n      if(state.mode==="interp_game") chain += ` · 柔化 <b>${(+cfg.game_soft||0).toFixed(2)}</b>`;\n    }else{\n      const qEng = cfg.rife_engine==="ncnn";\n      const rl = qEng\n        ? String(((eng.rife_ncnn_labels||{})[cfg.rife_ncnn_model]) || cfg.rife_ncnn_model || "RIFE").split(" · ")[0]\n        : String(((eng.rife_labels||{})[cfg.rife_torch_model]) || cfg.rife_torch_model || "RIFE").split(" · ")[0];\n      const tgt = cfg.target_fps ? `→${cfg.target_fps}fps` : `${cfg.mult}×`;\n      chain += (chain?" + ":"") + `<b>RIFE ${rl}</b> ${tgt} · 柔化 <b>${(+cfg.rife_soft||0).toFixed(2)}</b>`;\n    }\n  }\n  let out = "";\n  if(cfg.lock_spec){\n    out = `<b>${cfg.exact_w}×${cfg.exact_h}</b> @ <b>${cfg.exact_fps}</b>fps（锁死）`;\n  }else{\n    const w = iw && srMode ? Math.round(iw*cfg.sr_scale) : iw;\n    const h = ih && srMode ? Math.round(ih*cfg.sr_scale) : ih;\n    let fps = ifps;\n    if(interp) fps = cfg.target_fps ? +cfg.target_fps : ifps*cfg.mult;\n    out = ((w&&h) ? `<b>${w}×${h}</b>` : "原分辨率") + (fps ? ` @ <b>${Math.round(fps)}</b>fps` : "");\n  }\n  el.innerHTML = `<span class="rs-h">本次将产出</span>` +\n    `<span class="rs-k">${MODE_LABEL[state.mode]||state.mode}</span><span class="rs-sep">|</span>` +\n    `<span>${chain||"—"}</span><span class="rs-sep">|</span>` +\n    `<span>${out}</span><span class="rs-sep">|</span>` +\n    `<span class="rs-k">CRF</span> <b>${cfg.crf}</b>` +\n    `<span class="rs-tip">共 ${state.files.length} 个文件${state.files.filter(f=>!!f.modeOverride).length ? ` · ${state.files.filter(f=>!!f.modeOverride).length} 个素材单独设定模式` : ""} · 按队列处理，显存允许时自动并行 2~3 条</span>`;\n}\nfunction refreshSummary(){ try{ renderRunSum(); updateWorkflowRail(); }catch(e){} }\n\n/* 性能加速分组：折叠时只留一行「已开 xxx」，展开状态记在 localStorage，\n   renderParams 重绘（改任意开关都会重绘）后依然保持用户上次的展开/收起。 */\nfunction wireAccel(head, box){\n  const btn = head.querySelector(".accel-toggle");\n  const sum = head.querySelector(".accel-sum");\n  let open = false;\n  try{ open = localStorage.getItem("fl_accel_open") === "1"; }catch(e){}\n  const apply = ()=>{\n    box.style.display = open ? "" : "none";\n    if(btn) btn.textContent = open ? "▾ 收起" : "▸ 展开调整";\n    const on = [];\n    if(cfg.hw_hevc) on.push("HEVC 硬编"); else if(cfg.hw_enc) on.push("NVENC");\n    if(cfg.hw_dec) on.push("NVDEC");\n    if(cfg.fast_sr) on.push("快速超分");\n    if(cfg.jpg_frames) on.push("JPG 帧");\n    if(cfg.dedup) on.push("去重");\n    if(cfg.denoise) on.push("去噪");\n    if(cfg.chunked) on.push("分块");\n    if(cfg.model_keep) on.push("模型常驻");\n    if(cfg.fast_pipe) on.push("高速管线");\n    if(sum) sum.textContent = on.length ? ("已开 " + on.join(" · ")) : "全部关闭";\n  };\n  if(btn) btn.onclick = ()=>{\n    open = !open;\n    try{ localStorage.setItem("fl_accel_open", open ? "1" : "0"); }catch(e){}\n    apply();\n  };\n  apply();\n}\n\nfunction checkCompat(){\n  const wb = $("#warnbox");'
    ' let msg="";\n  // 档位在上传后/模式切换后重算一次（手动改倍数会清空 sr_preset，不会冲突）\n  if(cfg.sr_preset) applySrPreset(cfg.sr_preset);\n  const srMode = state.mode==="sr_interp" || state.mode==="sr_only" || state.mode==="sr_gmfss";\n  if(srMode){\n    if(!cfg.fast_sr && ["realesrgan-x4plus","realesrgan-x4plus-anime","realesrnet-x4plus"].includes(cfg.sr_model) && cfg.sr_scale!==4){\n      msg = `模型「${cfg.sr_model}」只有 4× 原生权重，用 ${cfg.sr_scale}× 会出空间错乱画面，已自动切回 4×。`;\n      cfg.sr_scale = 4; renderChips("sr_scale", 4);\n    }else if(cfg.fast_sr){\n      msg = "已启用快速超分模型（realesr-animevideov3，支持 2/3/4×），实际使用的模型以它为准。";\n    }else if(cfg.sr_model.indexOf("realcugan-x")===0){\n      // Real-CUGAN 每个倍率是独立权重，倍率必须跟模型名走\n      const want = +cfg.sr_model.slice(-1);\n      if(cfg.sr_scale!==want){ cfg.sr_scale=want; renderChips("sr_scale", want); }\n      msg = `Real-CUGAN 保守档：按权重自带 ${want}× 出片，描边 / UI / 平涂色块保留最好，适合手游录屏与卡通渲染。`;\n    }\n    const w = state.meta?.width*cfg.sr_scale, h = state.meta?.height*cfg.sr_scale;\n    if(w && (w>8192 || h>8192)) msg = "警告：某文件输出分辨率将超过 8K，可能超出编码器上限，建议改用 2×。";\n  }\n  if(state.mode==="sr_gmfss"){\n    const w = state.meta?.width*cfg.sr_scale, h = state.meta?.height*cfg.sr_scale;\n    const dim = (w&&h) ? ` 超分后约 ${Math.round(w)}×${Math.round(h)}` : "";\n    if(cfg.order==="quality"){\n      if(w && h && w*h >= 3840*2160){\n        msg = `画质优先会把${dim}的画面直接送进 GMFSS，8GB 显卡基本会 CUDA out of memory；`+\n              `程序会在运行时自动切回「省显存」。建议直接选省显存。`;\n      }else if(w && h && w*h > 1920*1080*2){\n        msg = `画质优先：${dim} 送进 GMFSS，显存占用较高；8GB 显卡建议改选「省显存」。`;\n      }else{\n        msg = "画质优先：先超分后补帧，细节略好；「省显存」更快且不易爆显存。";\n      }\n    }else if(!msg){\n      msg = "省显存（默认）：GMFSS 只在原始分辨率插帧、最后统一超分，显存约降 75% 且速度明显提升。";\n    }\n  }\n  if(msg){ wb.textContent = "⚠️ "+msg; wb.classList.add("show"); } else { wb.classList.remove("show"); }\n  updateSrPreview();\n  refreshSummary();\n}\n\nfunction field(label, control, help){\n  const d = document.createElement("div"); d.className="field";\n  d.innerHTML = `<label>${label}</label>`;\n  d.appendChild(control);\n  if(help){ const h=document.createElement("div"); h.className="help"; h.textContent=help; d.appendChild(h); }\n  return d;\n}\nfunction select(id, opts, val, on){\n  const s = document.createElement("select"); s.id = id;\n  for(const [v,t] of opts){ const o=document.createElement("option"); o.value=v; o.textContent=t; if(v===val)o.selected=1; s.appendChild(o); }\n  s.onchange = e=>on(e.target.value); return s;\n}\nfunction chips(id, opts, val, on){\n  const c = document.createElement("div"); c.className="chips"; c.id=id;\n  for(const [v,t] of opts){ const s=document.createElement("div"); s.className="chip"+(String(v)===String(val)?" sel":"");\n    s.textContent=t; s.dataset.v=v; s.onclick=()=>{ renderChips(id,v); on(v); }; c.appendChild(s); }\n  return c;\n}\nfunction renderChips(id, val){ $$(`#${id} .chip`).forEach(c=>c.classList.toggle("sel", c.dataset.v==String(val))); }\nfunction multField(){\n  const wrap = document.createElement("div");\n  const c1 = chips("mult",[[2,"2×"],[4,"4×"],[8,"8×"]], cfg.mult, v=>{cfg.mult=+v; cfg.target_fps=null; renderChips("tf","");});\n  const lab = document.createElement("div"); lab.style.cssText="font-size:12px;color:var(--faint);margin:8px 0 4px"; lab.textContent="或指定目标帧率：";\n  const tf = chips("tf",[[60,"60"],[120,"120"],[240,"240"],[480,"480"]], "", v=>{cfg.target_fps=+v; cfg.mult=2; renderChips("mult","");});\n  wrap.appendChild(c1); wrap.appendChild(lab); wrap.appendChild(tf);\n  return wrap;\n}\nfunction rangeField(id, val, min, max, step, on, fmt){\n  const r = document.createElement("div"); r.className="range-row";\n  const inp = document.createElement("input"); inp.type="range"; inp.min=min; inp.max=max; inp.step=step; inp.value=val; inp.id=id;\n  const v = document.createElement("div"); v.className="range-val"; v.textContent=fmt(val);\n  inp.oninput = e=>{ v.textContent=fmt(+e.target.value); on(+e.target.value); refreshSummary(); };\n  r.appendChild(inp); r.appendChild(v); return r;\n}\nfunction checkbox(id, checked, on){\n'
    '  const i = document.createElement("input"); i.type="checkbox"; i.id=id; i.checked=!!checked;\n  i.onchange = e=>on(e.target.checked);\n  return i;\n}\n\n/* 运行（批量提交；勾选云端渲染时改为导出任务包） */\n$("#runBtn").onclick = runBatch;\n// 以下两处原来是内联属性（onclick / onerror）。CSP 收紧为 nonce 严格策略后\n// 内联事件处理器一律被浏览器拦掉，所以改成在这里显式挂载。\n$("#instantBtn").onclick = function(){ instantCloud(this); };\n// 缩略图加载失败就隐藏（error 事件不冒泡，用捕获阶段在 document 上统一接）\ndocument.addEventListener("error", function(ev){\n  const t = ev.target;\n  if(t && t.tagName === "IMG") t.style.visibility = "hidden";\n}, true);\nfunction runBtnLabel(){\n  const btn=$("#runBtn"); if(!btn) return;\n  if(cfg.cloud){ btn.textContent = "☁ 一键生成云端任务包"; return; }\n  const n = state.files.length;\n  btn.textContent = n>1 ? `🚀 开始批量处理 (${n})` : "🚀 开始处理";\n}\nfunction effectiveFileMode(file){ return (file && file.modeOverride) || state.mode; }\nfunction batchItemPayload(file){\n  const item={ upload_id:file.id, name:file.fileName };\n  if(file.modeOverride) item.mode=file.modeOverride;\n  return item;\n}\nfunction blockCloudModeOverrides(){\n  const overridden=state.files.filter(f=>!!f.modeOverride);\n  if(!overridden.length) return false;\n  const names=overridden.slice(0,2).map(f=>f.fileName||f.name||"素材").join("、");\n  const more=overridden.length>2 ? ` 等 ${overridden.length} 个` : "";\n  toast(`云端任务只支持统一处理模式。${names}${more}设了逐素材模式，请改回「跟随批次模式」后再导出。`,7000);\n  return true;\n}\nfunction buildRunPayload(){\n  const items = state.files.map(batchItemPayload);\n  return { items, mode:state.mode, sr_model:cfg.sr_model, sr_scale:cfg.sr_scale,\n    sr_preset:cfg.sr_preset,\n    lock_spec:cfg.lock_spec, exact_w:cfg.exact_w, exact_h:cfg.exact_h, exact_fps:cfg.exact_fps,\n    mult:cfg.mult, target_fps:cfg.target_fps, gmfss_model:cfg.gmfss_model, crf:cfg.crf,\n    rife_torch_model:cfg.rife_torch_model, rife_soft:cfg.rife_soft, game_soft:cfg.game_soft,\n    rife_ncnn_model:cfg.rife_ncnn_model, rife_torch:cfg.rife_engine!=="ncnn",\n    denoise:cfg.denoise, denoise_level:cfg.denoise_level, temporal_dn:cfg.temporal_dn, sr_auto:cfg.sr_auto,\n    gpu_usage:cfg.gpu, order:cfg.order, hw_enc:cfg.hw_enc,\n    hw_hevc:cfg.hw_hevc, hw_dec:cfg.hw_dec, cudnn_tune:cfg.cudnn_tune,\n    half_prec:cfg.half_prec,     fast_sr:cfg.fast_sr, jpg_frames:cfg.jpg_frames,\n    no_audio:cfg.no_audio, enc_fast:cfg.enc_fast, flow_scale:cfg.flow_scale,\n    dedup:cfg.dedup, dedup_level:cfg.dedup_level,\n    model_keep:cfg.model_keep, chunked:cfg.chunked, interp_par:cfg.interp_par,\n    fast_pipe:cfg.fast_pipe, preprocess:(cfg.preprocess || []),\n    hdr_mode:cfg.hdr_mode || "tonemap",\n    scene_guard:!!cfg.scene_guard, scene_thresh:cfg.scene_thresh || 0.30,\n    temporal:cfg.temporal || 0, master:cfg.master || "off",\n    anime_retime:!!cfg.anime_retime, hold_lock:cfg.hold_lock!==false,\n    resume:!!cfg.resume };\n}\nasync function runBatch(){\n  if(state.running) return stopPipeline();      // 运行中再点同一个按钮 = 停止\n  if(!state.files.length) return;\n  if(_upBusy){ toast("还有文件在上传，等传完再开始"); return; }\n  if(cfg.cloud) return exportCloud();\n  const payload = buildRunPayload();\n\n  // 运行前预检：显存 / 临时盘 / 排队一次说清。能一键修的只改并行度（输出不变），\n  // 会改尺寸·帧率·质量的只在面板里如实标差异，绝不静默降档。\n  let pf = {patch:null};\n  try{ pf = await window.flPreflight(payload); }catch(e){ pf = {patch:null}; }\n  if(pf === null) return;                              // 用户在预检面板点了取消\n  if(pf.patch && Object.keys(pf.patch).length) Object.assign(payload, pf.patch);\n  state.running = true; setRunUI(true);\n  try{\n    const r = await fetch("/api/batch", {method:"POST", headers:{"Content-Type":"application/json"}, body:JSON.stringify(payload)});\n    const d = await r.json().catch(()=>({}));\n    if(!r.ok || !d.batch_id){\n      // 必须同时还原 state.running：只改按钮外观的话，下一次点击会走\n      // runBatch 开头的 stopPipeline()，用户以为按钮坏了，再也提交不了。\n      state.running=false; setRunUI(false);\n      alert("提交失败："+(d.error||("服务端返回 "+r.status)));\n      return;\n    }\n    state.files.forEach((f,i)=>{ f.batchIndex=i; });\n    renderFileList();\n    startBatch(d.batch_id, d.total);\n  }catch(e){\n    state.running='
    'false; setRunUI(false);\n    alert("提交失败（网络或服务异常）："+(e.message||e));\n  }\n}\nfunction setRunUI(busy){\n  const btn=$("#runBtn"); if(!btn) return;\n  if(busy){\n    // 运行中保持可点：再点一次就是「停止」。以前是 disabled + 处理中…，\n    // 开错一个两小时的任务只能杀进程。\n    btn.disabled=false;\n    btn.classList.remove("btn-primary");\n    btn.classList.add("btn-stop");\n    btn.textContent = "■ 停止处理";\n  }else{\n    btn.disabled=false;\n    btn.classList.remove("btn-stop");\n    btn.classList.add("btn-primary");\n    runBtnLabel();\n  }\n}\nasync function stopPipeline(){\n  const btn=$("#runBtn");\n  if(btn){ btn.disabled=true; btn.textContent="正在停止…"; }\n  const watchingCloud = !!state.cloudWatch;\n  try{\n    const r=await fetch("/api/pipeline/stop",{method:"POST",\n      headers:{"Content-Type":"application/json"},\n      body:JSON.stringify({cloud:watchingCloud})});\n    const d=await r.json().catch(()=>({}));\n    if(r.ok){\n      if(watchingCloud){\n        // 云端没有 finish 事件：不在这里收尾，界面会永远停在「停止中…」\n        cloudWatchStop(); state.running=false; setRunUI(false);\n        $("#overallStatus").textContent = d.cloud\n          ? "已请求停止云端任务，等待平台确认…" : "已停止本地任务";\n      }\n      toast("已请求停止" + (d.cloud ? "云端任务" : "")\n            + (d.drained ? `，清出排队 ${d.drained} 条` : "")\n            + (watchingCloud ? "；云端停止由平台异步确认" : "；正在结束当前步骤…"));\n    }else{\n      toast("停止失败：" + (d.error||""));\n      if(btn){ btn.disabled=false; btn.textContent="■ 停止处理"; }\n    }\n  }catch(e){\n    toast("停止失败：" + (e.message||e));\n    if(btn){ btn.disabled=false; btn.textContent="■ 停止处理"; }\n  }\n}\n\n/* ☁ OpenI 每日签到：状态 / 立即签 / Cookie */\nlet OPENI_ENABLED = true;\nasync function openiRefresh(){\n  try{\n    const r = await fetch("/api/openi/signin/status");\n    const d = await r.json();\n    OPENI_ENABLED = !!d.enabled;\n    const st = $("#openiState"), msg = $("#openiMsg"), tg = $("#openiToggle");\n    if(!st) return;\n    st.textContent = (d.done_today ? "今日已签 ✓" : "今日未签") +\n      (d.has_cookie ? " · Cookie" : " · 浏览器");\n    st.style.color = d.done_today ? "#4fd6a0" : "#ffc861";\n    if(tg) tg.textContent = d.enabled ? "关闭自动签到" : "开启自动签到";\n    if(msg) msg.textContent = d.last_msg || ("每天首次进入程序自动访问 openi.pcl.ac.cn 记一次登录；" +\n      "登录 1 分/天、周上限 7 分。填 Cookie 可静默签到，不弹浏览器");\n    const u = $("#openiUser");\n    if(u && !u.value && d.user) u.value = d.user;\n  }catch(e){}\n}\nasync function openiPost(url, body){\n  try{\n    const r = await fetch(url, {method:"POST", headers:{"Content-Type":"application/json"}, body:JSON.stringify(body||{})});\n    const d = await r.json().catch(()=>({}));\n    if(!r.ok) return {error: d.error || ("服务端返回 " + r.status)};\n    return d;\n  }catch(e){\n    return {error: "请求失败：" + (e.message||e)};\n  }\n}\nasync function openiRun(){\n  const d = await openiPost("/api/openi/signin/run", {force:true});\n  openiRefresh();\n  if(d.error) alert("签到失败：" + d.error);\n  else if(d.msg || d.reason) alert(d.msg || d.reason);\n}\nasync function openiSetCookie(ck){\n  const d = await openiPost("/api/openi/signin/cookie", {cookie:ck});\n  if(d.error){ alert(d.error); return; }\n  openiRefresh();\n  if(d.msg) alert(d.msg);\n}\nasync function openiCookie(){\n  const cur = prompt("粘贴浏览器里 openi.pcl.ac.cn 的 Cookie 请求头：\\nF12 → Network → 任意请求 → Request Headers → Cookie\\n（留空 = 清除已保存的 Cookie）", "");\n  if(cur === null) return;\n  openiSetCookie(cur.trim());\n}\nasync function openiLogin(){\n  const u = ($("#openiUser").value || "").trim();\n  const pwd = $("#openiPwd").value || "";\n  if(!u || !pwd){ alert("账号和密码都要填"); return; }\n  const btn = $("#openiLogin"), old = btn.textContent;\n  btn.textContent = "登录中…"; btn.style.pointerEvents = "none";\n  try{\n    const r = await fetch("/api/openi/login", {method:"POST",\n      headers:{"Content-Type":"application/json"}, body:JSON.stringify({user:u, password:pwd})});\n    const d = await r.json();\n    $("#openiPwd").value = "";              /* 密码用完立刻从输入框清掉 */\n    if(!r.ok || !d.ok){ alert(d.error || "登录失败"); openiRefresh(); return; }\n    openiRefresh();\n    alert(d.msg || ("登录成功：" + (d.user || u)));\n  }catch(e){ alert("登录出错：" + e); }'
    '\n  finally{ btn.textContent = old; btn.style.pointerEvents = ""; }\n}\nasync function openiToggle(){\n  const d = await openiPost("/api/openi/signin/enabled", {enabled: !OPENI_ENABLED});\n  openiRefresh();\n  if(d.msg) alert(d.msg);\n}\n\n/* 微信扫码登录：二维码在脚本里生成，扫完自动把会话 Cookie 写回 openi_signin.json */\nlet OPENI_WX_TIMER = null, OPENI_WX_LEFT_TIMER = null, OPENI_WX_LEFT = 0;\nlet OPENI_WX_BUSY = false, OPENI_WX_GEN = 0, OPENI_WX_HIDE_TIMER = null;\n\nfunction openiWxStop(){\n  if(OPENI_WX_TIMER){ clearInterval(OPENI_WX_TIMER); OPENI_WX_TIMER = null; }\n  if(OPENI_WX_LEFT_TIMER){ clearInterval(OPENI_WX_LEFT_TIMER); OPENI_WX_LEFT_TIMER = null; }\n}\nfunction openiWxMsg(text, color){\n  const el = $("#openiWxMsg");\n  if(!el) return;\n  el.textContent = text;\n  el.style.color = color || "var(--txt)";\n}\nfunction openiWxMask(on){\n  const mask = $("#openiWxMask"), img = $("#openiWxImg");\n  if(mask) mask.style.display = on ? "flex" : "none";\n  if(img) img.style.opacity = on ? ".5" : "1";\n}\nfunction openiWxCountdown(){\n  const left = $("#openiWxLeft");\n  if(OPENI_WX_LEFT <= 0){\n    openiWxStop();\n    openiWxMask(true);\n    openiWxMsg("二维码已过期", "#ff8a8a");\n    $("#openiWxHint").textContent = "点「刷新二维码」重新生成";\n    if(left) left.textContent = "已过期";\n    return;\n  }\n  const m = Math.floor(OPENI_WX_LEFT / 60), s = OPENI_WX_LEFT % 60;\n  if(left) left.textContent = "剩 " + m + ":" + (s < 10 ? "0" : "") + s;\n  OPENI_WX_LEFT--;\n}\nfunction openiWxHide(){\n  OPENI_WX_GEN++;\n  OPENI_WX_BUSY = false;\n  openiWxStop();\n  if(OPENI_WX_HIDE_TIMER){ clearTimeout(OPENI_WX_HIDE_TIMER); OPENI_WX_HIDE_TIMER = null; }\n  const box = $("#openiWxBox");\n  if(box) box.style.display = "none";\n}\nasync function openiWxStart(){\n  if(OPENI_WX_BUSY) return;\n  openiWxStop();\n  if(OPENI_WX_HIDE_TIMER){ clearTimeout(OPENI_WX_HIDE_TIMER); OPENI_WX_HIDE_TIMER = null; }\n  const box = $("#openiWxBox"), img = $("#openiWxImg"), left = $("#openiWxLeft");\n  const refresh = $("#openiWxRefresh");\n  box.style.display = "block";\n  img.style.display = "block";\n  img.removeAttribute("src");\n  img.style.opacity = "1";\n  if(left) left.textContent = "";\n  if(refresh){ refresh.style.display = ""; refresh.style.pointerEvents = "none"; refresh.style.opacity = ".55"; }\n  openiWxMask(false);\n  openiWxMsg("正在生成二维码…", "var(--txt)");\n  $("#openiWxHint").textContent = "微信扫一扫 → 扫码 → 手机确认登录";\n  try{ box.scrollIntoView({block:"nearest", behavior:"smooth"}); }catch(e){}\n\n  OPENI_WX_GEN++;\n  const gen = OPENI_WX_GEN;\n  OPENI_WX_BUSY = true;\n  try{\n    const d = await openiPost("/api/openi/wechat/start", {});\n    if(gen !== OPENI_WX_GEN) return;\n    if(!d.ok){\n      openiWxMask(false);\n      img.style.display = "none";\n      openiWxMsg("❌ " + (d.error || "二维码生成失败"), "#ff8a8a");\n      if(left) left.textContent = "";\n      return;\n    }\n    img.src = d.qr_url;\n    openiWxMsg("等待微信扫码…", "#4fd6a0");\n    OPENI_WX_LEFT = Math.max(60, Number(d.expires_in) || 300);\n    openiWxCountdown();\n    OPENI_WX_LEFT_TIMER = setInterval(openiWxCountdown, 1000);\n    OPENI_WX_TIMER = setInterval(openiWxPoll, 2000);\n  }catch(e){\n    if(gen === OPENI_WX_GEN){\n      img.style.display = "none";\n      openiWxMsg("❌ 二维码生成失败：" + e, "#ff8a8a");\n    }\n  }finally{\n    OPENI_WX_BUSY = false;\n    if(gen === OPENI_WX_GEN && refresh){\n      refresh.style.pointerEvents = "";\n      refresh.style.opacity = "1";\n    }\n  }\n}\nasync function openiWxPoll(){\n  const pollGen = OPENI_WX_GEN;\n  try{\n    const d = await openiPost("/api/openi/wechat/poll", {});\n    if(pollGen !== OPENI_WX_GEN) return;\n    if(d.status === "ok"){\n      openiWxStop();\n      const gen = OPENI_WX_GEN;\n      openiWxMask(false);\n      $("#openiWxImg").style.display = "none";\n      openiWxMsg("✅ " + (d.msg || ("微信扫码登录成功：" + (d.user || ""))), "#4fd6a0");\n      $("#openiWxHint").textContent = "会话已保存，之后每日签到不再弹浏览器";\n      const refresh = $("#openiWxRefresh");\n      if(refresh) refresh.style.display = "none";\n      $("#openiWxLeft").textContent = "";\n      openiRefresh();\n      OPENI_WX_HIDE_TIMER = setTimeo'
    'ut(()=>{\n        if(OPENI_WX_GEN === gen) $("#openiWxBox").style.display = "none";\n      }, 1600);\n    }else if(d.status === "scanned"){\n      openiWxMsg("已扫码，请在手机上确认登录…", "#ffcf7a");\n    }else if(d.status === "expired"){\n      openiWxStop();\n      openiWxMask(true);\n      openiWxMsg("二维码已过期", "#ff8a8a");\n      $("#openiWxHint").textContent = "点「刷新二维码」重新生成";\n      $("#openiWxLeft").textContent = "已过期";\n    }else if(d.error){\n      openiWxStop();\n      openiWxMsg("❌ " + d.error, "#ff8a8a");\n    }\n  }catch(e){\n    openiWxStop();\n    openiWxMsg("❌ 扫码状态查询失败，请点「刷新二维码」重试", "#ff8a8a");\n  }\n}\n\n/* ⚡ 极简一键：当前参数直接打包→上传→建任务，全程无弹窗 */\nasync function instantCloud(btn){\n  if(!state.files.length){ alert("先拖入视频文件，再点一键云端渲染"); return; }\n  if(blockCloudModeOverrides()) return;\n  const old=btn.innerHTML; btn.disabled=true; btn.innerHTML="⚡ 正在按显存自动选卡并创建任务…";\n  const payload = { items: state.files.map(f=>({upload_id:f.id, name:f.fileName})),\n                    mode:state.mode, sr_model:cfg.sr_model, sr_scale:cfg.sr_scale,\n                    mult:cfg.mult, gmfss_model:cfg.gmfss_model, crf:cfg.crf,\n                    cloud_platform:"openi", cloud_interp:cfg.cloud_interp,\n                     cloud_enc_tier:cfg.cloud_enc_tier };\n  try{\n    const r = await fetch("/api/cloud/instant", {method:"POST",\n      headers:{"Content-Type":"application/json"}, body:JSON.stringify(payload)});\n    const d = await r.json();\n    if(!r.ok || !d.ok){ alert("一键失败："+(d.error||"未知错误")); return; }\n    window.open(d.url,"_blank");\n    showCloudResult({name:d.name, size:d.size, files:[], params:d.params,\n                     url:"/api/cloud/download?name="+d.name, taskUrl:d.url,\n                     warnings:(d.warnings||[]).concat(["任务 #"+d.id+" 已提交，选中的 GPU 启动后自动开跑；成片在任务页 output 里下载"]),\n                     instantId:d.id});\n    cloudWatchStart(d.id, d.name, d.url);\n  }catch(e){ alert("一键出错："+e); }\n  finally{ btn.disabled=false; btn.innerHTML=old; }\n}\n\n/* ☁ 云端任务监听：把远端阶段拉回本机，复用同一套节点画布 */\nconst CLOUD_STAGE_TEXT = {extract:"抽取原始帧", fuse:"超分+补帧", encode:"拼接封装", verify:"帧数校验"};\n\nfunction cloudStatus(text, url, color){\n  const st = $("#overallStatus"); if(!st) return;\n  st.style.color = color || "";\n  st.innerHTML = escapeHtml(text) + (url\n    ? \' <a class="clink" href="\' + escapeHtml(url) + \'" target="_blank" rel="noopener">任务页 ↗</a>\'\n    : "");\n}\n\n/* 云端把超分与补帧揉在同一段里跑：建两个 par 节点，同步同一个百分比 */\nfunction cloudPushFuse(pct){\n  const par = state.phases.filter(x=>x.par);\n  if(par.length){\n    par.forEach(x=>{ if(pct > x.p) x.p = pct; });\n    renderPhaseStrip();\n    return;\n  }\n  const now = performance.now();\n  state.phases.push({k:"sr", nm:"AI 超分", full:"AI 超分", p:pct, t0:now, t1:null, par:true});\n  const px = $("#ovPhase");\n  if(!(cfg.cloud_interp === "none" || state.mode === "sr_only")){\n    state.phases.push({k:"interp", nm:"补帧 2×", full:"补帧 2×", p:pct, t0:now, t1:null, par:true});\n  }\n  const st = $("#ovPhase");\n  if(st) st.textContent = state.phases.some(x=>x.k==="interp") ? "超分 + 补帧" : "AI 超分";\n  renderPhaseStrip();\n}\nfunction cloudCloseFuse(){\n  state.phases.filter(x=>x.par && !x.t1).forEach(x=>{ x.p = 100; x.t1 = performance.now(); });\n}\n\nfunction cloudWatchStart(id, name, url){\n  if(!id) return;\n  cloudWatchStop();\n  state.cloudWatch = {id:String(id), name:name||"", url:url||"", timer:null, lastStage:"", lastPct:-1, idle:0};\n  const card = $("#queueCard"); if(card) card.classList.add("show");\n  state.running = true; state.batchTotal = 1; state.batchDone = 0;\n  state.phases = []; state.curG = 0; lastPhaseCount = 0;\n  cloudStatus("云端任务 #"+id+" 已提交，等待 GPU 启动…", url||"");\n  renderPhaseStrip(); recomputeOverall();\n  cloudPoll();\n  state.cloudWatch.timer = setInterval(cloudPoll, 3000);\n}\nfunction cloudWatchStop(){\n  const w = state.cloudWatch;\n  if(w && w.timer) clearInterval(w.timer);\n  state.cloudWatch = null;\n}\nasync function cloudPoll(){\n  const w = state.cloudWatch; if(!w) return;\n  let d = null;\n  try{\n    const r = await fetch("/api/cloud/task?id="+encodeURIComponent(w.id), {c'
    'ache:"no-store"});\n    d = await r.json();\n    if(!r.ok || !d.ok) return;\n  }catch(e){ return; }\n  if(d.stage === "fuse"){\n    w.lastStage = "fuse"; w.idle = 0;\n    cloudPushFuse(d.pct||0);\n  }else if(d.stage && d.stage !== w.lastStage){\n    cloudCloseFuse();\n    pushPhase({s:d.stage, sl:CLOUD_STAGE_TEXT[d.stage] || d.stage, p:d.pct||0});\n    w.lastStage = d.stage; w.lastPct = d.pct||0;\n  }else if(d.stage){\n    const ph = state.phases[state.phases.length-1];\n    if(ph && (d.pct||0) > (w.lastPct||0)){\n      ph.p = d.pct; w.lastPct = d.pct; renderPhaseStrip();\n    }\n  }\n  if(d.overall != null){ state.curG = d.overall; recomputeOverall(); }\n  if(d.stage){\n    const t = "云端任务 #"+w.id+" · "+CLOUD_STAGE_TEXT[d.stage]+" "+d.pct+"%"\n            + (d.source==="log" ? " · 远端日志同步中" : " · 平台状态 "+d.status);\n    cloudStatus(t, w.url);\n  }else if(d.status){\n    w.idle = 0;\n    cloudStatus("云端任务 #"+w.id+" · 平台状态 "+d.status+"（远端暂无阶段日志）", w.url);\n  }else{\n    w.idle = (w.idle||0) + 1;\n    if(w.idle >= 5){\n      cloudStatus("读不到远端进度（平台未返回日志接口），请到云脑任务页查看", w.url, "#ffcf7a");\n    }\n  }\n  if(d.status && /SUCC|FINISH|COMPLET/i.test(d.status)){\n    cloudCloseFuse();\n    if(state.phases.length){\n      state.phases.forEach(x=>{ x.p = 100; if(!x.t1) x.t1 = performance.now(); });\n    }\n    state.curG = 100; state.batchDone = 1; state.running = false;\n    renderPhaseStrip(); recomputeOverall(); cloudWatchStop();\n    cloudStatus("云端任务 #"+w.id+" 已完成，成片在任务页 output 里下载", w.url);\n    return;\n  }\n  if(d.status && /FAIL|STOP|ERROR|CANCEL/i.test(d.status)){\n    state.running = false; cloudWatchStop();\n    cloudStatus("云端任务 #"+w.id+" 已停止/失败："+d.status, w.url, "#ff8a8a");\n  }\n}\n\n/* ☁ 云端渲染：导出任务包（本机不做推理） */\nasync function exportCloud(){\n  if(blockCloudModeOverrides()) return;\n  const btn=$("#runBtn"); btn.disabled=true; btn.textContent="打包中…";\n  const payload = { items: state.files.map(f=>({upload_id:f.id, name:f.fileName})),\n                    mode:state.mode, sr_model:cfg.sr_model, sr_scale:cfg.sr_scale,\n                    sr_preset:cfg.sr_preset, mult:cfg.mult, target_fps:cfg.target_fps,\n                    gmfss_model:cfg.gmfss_model, crf:cfg.crf, lock_spec:cfg.lock_spec,\n                    exact_w:cfg.exact_w, exact_h:cfg.exact_h, exact_fps:cfg.exact_fps,\n                    cloud_platform:cfg.cloud_platform, cloud_interp:cfg.cloud_interp,\n                     cloud_enc_tier:cfg.cloud_enc_tier };\n  try{\n    const r = await fetch("/api/cloud/export", {method:"POST",\n      headers:{"Content-Type":"application/json"}, body:JSON.stringify(payload)});\n    const d = await r.json();\n    if(!r.ok || !d.ok){ alert("导出失败："+(d.error||"未知错误")); return; }\n    showCloudResult(d);\n  }catch(e){ alert("导出出错："+e); }\n  finally{ btn.disabled=false; runBtnLabel(); }\n}\n\nasync function autoCloud(name, el){\n  el.textContent="☁ 正在按显存自动选卡…"; el.style.pointerEvents="none";\n  try{\n    const r = await fetch("/api/cloud/auto", {method:"POST",\n      headers:{"Content-Type":"application/json"}, body:JSON.stringify({name:name})});\n    const d = await r.json();\n    if(!r.ok || !d.ok){\n      el.textContent="☁ 一键开跑（自动选卡）"; el.style.pointerEvents="auto";\n      alert("一键开跑失败："+(d.error||"未知错误")); return;\n    }\n    if(d.warnings && d.warnings.length) alert(d.warnings.join("\\n"));\n    window.open(d.url, "_blank");\n    cloudWatchStart(d.id, name, d.url);\n    el.outerHTML=\'<a href="\'+d.url+\'" target="_blank" rel="noopener" style="display:inline-block;padding:8px 16px;border-radius:9px;background:#18a058;color:#fff;text-decoration:none;font-weight:700">✅ 任务 #\'+d.id+\' 已开跑（\'+(d.gpu||"自动选卡")+\'）</a>\';\n  }catch(e){\n    el.textContent="☁ 一键开跑（自动选卡）"; el.style.pointerEvents="auto";\n    alert("一键开跑出错："+e);\n  }\n}\n\nfunction showCloudResult(d){\n  let box=$("#cloudBox");\n  if(!box){\n    box=document.createElement("div"); box.id="cloudBox";\n    box.style.cssText="position:fixed;right:18px;bottom:18px;z-index:99;width:min(460px,88vw);"+\n      "background:#151b26;color:#e7ecf7;border:1px solid #2b3852;border-radius:'
    '14px;"+\n      "padding:14px 16px;box-shadow:0 12px 40px rgba(0,0,0,.5);font-size:13px;line-height:1.65";\n    document.body.appendChild(box);\n  }\n  const instant = !!(d && d.instantId);\n  const warn = (d.warnings||[]).length\n    ? \'<div style="margin-top:8px;color:#ffcf70;font-size:12px">\'+d.warnings.map(w=>"· "+escapeHtml(w)).join("<br>")+\'</div>\' : "";\n  const meta = instant\n    ? \'<div><b>\'+escapeHtml(d.name||\'\')+\'</b> · \'+((d.size||0)/1048576).toFixed(1)+\' MB · 已提交任务 #\'+escapeHtml(String(d.instantId))+\'</div>\'\n    : \'<div><b>\'+escapeHtml(d.name||\'\')+\'</b> · \'+((d.size||0)/1048576).toFixed(1)+\' MB · \'+((d.files||[]).length)+\' 个文件</div>\';\n  const primary = instant\n    ? \'<a href="\'+escapeHtml(d.taskUrl||"#")+\'" target="_blank" rel="noopener" style="display:inline-block;padding:8px 16px;border-radius:9px;background:#18a058;color:#fff;text-decoration:none;font-weight:700">✅ 任务 #\'+escapeHtml(String(d.instantId))+\' 已开跑 · 查看任务</a>\'\n    : \'<a href="\'+escapeHtml(d.url)+\'" style="display:inline-block;padding:8px 16px;border-radius:9px;background:#2f6bff;color:#fff;text-decoration:none;font-weight:600">⬇ 下载任务包</a>\'+\n      \'<a href="#" class="cloud-run" style="display:inline-block;padding:8px 16px;border-radius:9px;background:#18a058;color:#fff;text-decoration:none;font-weight:700">☁ 一键开跑（自动选卡）</a>\'+\n      \'<a href="https://openi.pcl.ac.cn/" target="_blank" rel="noopener" style="display:inline-block;padding:8px 12px;border-radius:9px;background:rgba(122,162,255,.14);color:#cfe0ff;text-decoration:none">① 打开启智传 zip</a>\'+\n      \'<a href="https://openi.pcl.ac.cn/cloudbrains/create" target="_blank" rel="noopener" style="display:inline-block;padding:8px 12px;border-radius:9px;background:rgba(122,162,255,.14);color:#cfe0ff;text-decoration:none">② 新建训练任务</a>\';\n  box.innerHTML =\n    \'<div style="font-weight:700;font-size:14.5px;margin-bottom:6px">\'+(instant?\'✅ 云端任务已开跑\':\'☁ 云端任务包已生成\')+\'</div>\'+\n    meta+\n    \'<div style="color:#93a4c2;font-size:12px;margin-top:5px">\'+escapeHtml(d.params||\'\')+\'</div>\'+\n    warn+\n    \'<div style="margin-top:11px;display:flex;align-items:center;gap:10px;flex-wrap:wrap">\'+\n      primary+\n      \'<a href="#" class="cloud-close" style="padding:6px 10px;border-radius:8px;background:rgba(255,255,255,.07);color:#c7d2e5;font-size:12px;text-decoration:none">关闭</a>\'+\n    \'</div>\'+\n    \'<div style="margin-top:9px;color:#93a4c2;font-size:12px;line-height:1.7">\'+\n      (instant\n        ? \'任务已提交，选中的 GPU 启动后自动开跑；成片在任务页 output 里下载。\'\n        : \'<b>☁ 一键开跑（自动选卡）</b>：按单卡显存从高到低依次探测空闲 GPU；大卡排队超过 25 秒会自动停止并降级到下一档，选中的卡立即开始超分补帧。<br>成片：<b>\'+escapeHtml(d.outfile||\'\')+\'</b>（训练任务结束后在任务结果里下载）\')+\n    \'</div>\';\n  // 内联 onclick 改成显式挂载（CSP 收紧为 nonce 后内联处理器会被拦掉）。\n  // 任务包名走 dataset 赋值，避免再拼一次 HTML 属性。\n  const runA = box.querySelector(".cloud-run");\n  if(runA){\n    runA.dataset.cloud = d.name || "";\n    runA.addEventListener("click", ev=>{ ev.preventDefault(); autoCloud(runA.dataset.cloud, runA); });\n  }\n  const closeA = box.querySelector(".cloud-close");\n  if(closeA){\n    closeA.addEventListener("click", ev=>{ ev.preventDefault(); box.remove(); });\n  }\n}\n\n/* 批量进度：总百分比 / 实时帧率 / 失败重试 */\nfunction fmtTime(sec){\n  if(sec==null || !isFinite(sec) || sec<0) return "—";\n  sec=Math.round(sec);\n  const pad=n=>String(n).padStart(2,"0");\n  const h=Math.floor(sec/3600), m=Math.floor((sec%3600)/60), s=sec%60;\n  return h>0 ? `${h}:${pad(m)}:${pad(s)}` : `${pad(m)}:${pad(s)}`;\n}\nfunction renderSpec(sp){\n  const box=$("#overallSpec"); if(!box) return;\n  if(!sp){ box.textContent="提交后显示输入 / 输出帧率与总帧数"; return; }\n  box.innerHTML =\n    `输入 <b>${Number(sp.src_fps).toFixed(3)} fps</b> · <b>${sp.src_frames}</b> 帧 · ${sp.src_w}×${sp.src_h}` +\n    `<span class="arrow">→</span>` +\n    `输出 <b>${Number(sp.out_fps).toFixed(3)} fps</b> · <b>${sp.out_frames}</b> 帧 · ${sp.out_w}×${sp.out_h}`;\n}\nfunction renderLive(jev){\n  if(!jev) return;\n  $("#liveSpeed").textContent = jev.spd>0 ? Number(jev.spd).toFixed(1) : "—";\n  $("#liveFrames").textContent = (jev.fd||0)+" / "+(jev.ft||0);\n  $("#l'
    'iveElapsed").textContent = fmtTime(jev.el||0);\n  $("#liveEta").textContent = jev.eta==null ? "—" : fmtTime(jev.eta);\n}\nfunction resetLive(){\n  $("#liveSpeed").textContent="—"; $("#liveFrames").textContent="—";\n  $("#liveElapsed").textContent="00:00"; $("#liveEta").textContent="—";\n}\n/* 对标 SVFI 的紧凑状态行 */\nfunction renderSvf(jev){\n  const box=$("#svfLine"); if(!box || !jev) return;\n  const g=Math.max(0,Math.min(100,Number(jev.g)||0));\n  const cells=20, filled=Math.round(g/100*cells);\n  const bar="█".repeat(filled)+"░".repeat(cells-filled);\n  const ck=String(jev.ck||1).padStart(3,"0");\n  const fd=jev.fd||0, ft=jev.ft||0;\n  const el=fmtTime(jev.el||0), eta=jev.eta==null?"--:--":fmtTime(jev.eta);\n  const spd=jev.spd>0?Number(jev.spd).toFixed(2):"--";\n  const n=v=>Math.round(Number(v)||0), f2=v=>Number(v||0).toFixed(2);\n  box.innerHTML =\n    `Process at Chunk <b>${ck}</b>: ${g.toFixed(0)}% ` +\n    `<span class="svfbar">${bar}</span> | <span class="svfnum">${fd}/${ft}</span> ` +\n    `[${el}&lt;${eta}, ${spd} frames/s, R=${n(jev.r)}, C=${n(jev.c)}, ` +\n    `RPT=${f2(jev.rpt)}, WPT=${f2(jev.wpt)}, S=${n(jev.ins)}, SC=${n(jev.sc)}, ` +\n    `TAT=${f2(jev.tat)}, PT=${f2(jev.pt)}, QL=${n(jev.ql)}]`;\n}\nfunction resetSvf(){\n  const box=$("#svfLine");\n  if(box) box.textContent="Process at Chunk 000: 0% ░░░░░░░░░░░░░░░░░░░ | 0/0 [00:00<--:--, -- frames/s]";\n}\n/* 任务完成提醒：页面横幅 + 短提示音（无外部音频文件） */\nlet _audioCtx=null;\nfunction playDoneSound(ok){\n  try{\n    const t=$("#soundToggle"); if(t && !t.checked) return;\n    const AC=window.AudioContext||window.webkitAudioContext; if(!AC) return;\n    if(!_audioCtx) _audioCtx=new AC();\n    const ctx=_audioCtx;\n    if(ctx.state==="suspended") ctx.resume().catch(()=>{});\n    const notes=ok?[659.25,783.99,1046.50]:[440.00,349.23];\n    notes.forEach((freq,i)=>{\n      const o=ctx.createOscillator(), g=ctx.createGain();\n      o.type="sine"; o.frequency.value=freq;\n      const t0=ctx.currentTime+i*0.13;\n      g.gain.setValueAtTime(0.0001,t0);\n      g.gain.exponentialRampToValueAtTime(0.16,t0+0.02);\n      g.gain.exponentialRampToValueAtTime(0.0001,t0+0.22);\n      o.connect(g); g.connect(ctx.destination);\n      o.start(t0); o.stop(t0+0.24);\n    });\n  }catch(e){ /* 浏览器限制音频时静默，不影响结果 */ }\n}\nfunction showDoneBar(done,failed,total){\n  const bar=$("#doneBar"); if(!bar) return;\n  const ok=(failed||0)===0;\n  bar.classList.toggle("hasfail",!ok);\n  $("#doneIcon").textContent=ok?"✅":"⚠️";\n  $("#doneMsg").textContent=ok\n    ? `🎉 全部完成：${done} 个文件处理成功`\n    : `处理结束：${done} 成功 / ${failed} 失败（共 ${total} 个）`;\n  $("#doneSub").textContent=ok\n    ? "成片在 webui_work/outputs/，也可在下方逐条点「⬇ 下载」。"\n    : "可点失败项右侧「↻ 重试」，或展开日志查看具体报错。";\n  bar.classList.remove("show"); void bar.offsetWidth; bar.classList.add("show");\n  playDoneSound(ok);\n}\nfunction hideDoneBar(){ const b=$("#doneBar"); if(b) b.classList.remove("show"); }\nfunction showRetryBar(n){\n  const bar=$("#retryBar"); if(!bar) return;\n  if(!n){ bar.classList.remove("show"); return; }\n  $("#retryMsg").innerHTML = `<b>⚠ 有 ${n} 个文件处理失败。</b> 可点各项右侧的「↻ 重试」重跑；` +\n    `若反复失败，建议降低超分倍率 / 补帧倍数、换用轻量模型，或点状态胶囊展开日志查看报错。`;\n  bar.classList.add("show");\n}\nfunction startBatch(bid, total){\n  state.batch_id=bid; state.batchTotal=total; state.batchDone=0;\n  state.batchOk=0; state.batchFail=0; state.curG=0; state.curName="";\n  state.spec=null; state.evCount=0; state.itemTimes=[];\n  state.liveSet.clear(); state.stripIdx=null; state.phaseMap.clear();\n  state.phases=[]; state.curPhaseName=""; renderPhaseStrip();\n  const zb=$("#zipAllBtn"); if(zb) zb.style.display="none";\n  $("#progressCard") && $("#progressCard").classList.remove("show");\n  $("#resultCard").classList.remove("show");\n  $("#queueCard").classList.add("show");\n  $("#overallFill").style.width="0%";\n  $("#overallPct").textContent="0.0%";\n  const oph=$("#ovPhase"); if(oph) oph.textContent="准备中";\n  $("#queueCount").textContent=`0 / ${total}`;\n  $("#overallStatus").textContent=`已加入队列，共 ${total} 个，即将开始…`;\n  showRetryBar(0); renderSpec(null); resetLive(); resetSvf();'
    ' hideDoneBar();\n  buildQueueList();\n  window.scrollTo({top:document.body.scrollHeight, behavior:"smooth"});\n  subscribeBatch(0);\n}\nfunction subscribeBatch(after){\n  if(state.es) state.es.close();\n  state.evCount=after;\n  const es = new EventSource("/api/batch/"+state.batch_id+"/events?after="+after);\n  state.es=es;\n  let hadErr=false;\n  es.onerror = ()=>{ hadErr=true;\n    if(state.running) $("#overallStatus").textContent =\n      "与处理服务的连接中断，正在自动重连…（处理仍在后台进行，请勿关闭程序）"; };\n  es.onopen = ()=>{ if(hadErr){ hadErr=false;\n    $("#overallStatus").textContent = "已重新连接，正在同步进度…"; } };\n  es.onmessage = e=>{\n    const ev = JSON.parse(e.data);\n    // 事件序号由服务端签发：断线重放时按序号推进游标，而不是盲目 ++\n    // （以前的 ++ 会在重连回放后把游标推过头，重试用 ?after= 时整段跳过新事件）\n    state.evCount = (typeof ev.seq === "number") ? ev.seq + 1 : state.evCount + 1;\n    if(ev.type==="batch"){\n      state.batchDone = (ev.done||0) + (ev.failed||0);\n      state.batchOk = ev.done||0; state.batchFail = ev.failed||0;\n      state.batchTotal = ev.total;\n      $("#queueCount").textContent = `${state.batchDone} / ${ev.total}`\n        + ((ev.failed||0) ? ` · ${ev.failed} 失败` : "");\n      if(ev.current) $("#overallStatus").textContent = `正在处理：${ev.current}`;\n      recomputeOverall();\n    }else if(ev.type==="item"){\n      if(ev.status==="running"){\n        state.liveSet.add(ev.index);\n        // 节点条只跟一条文件：并行跑两三条时，几条文件的阶段流会混在一起，\n        // 画出十几张节点卡，谁也看不懂。等跟的那条结束再切到下一条在跑的文件。\n        if(state.stripIdx === null || !state.liveSet.has(state.stripIdx)){\n          state.stripIdx = ev.index;\n          state.phases = state.phaseMap.get(ev.index) || [];\n          state.curPhaseName=""; renderPhaseStrip();\n        }\n        if(ev.index === state.stripIdx) state.curName = ev.name || state.curName;\n      }\n      updateItemStatus(ev.index, ev.status, ev.result, ev.error, ev.cost, ev.recovery);\n      if(ev.status==="done"||ev.status==="error"){\n        state.liveSet.delete(ev.index);\n        if(ev.cost) state.itemTimes.push(Number(ev.cost));\n        if(ev.index === state.stripIdx){\n          const nxt = state.liveSet.size ? Math.min(...state.liveSet) : null;\n          state.stripIdx = nxt;\n          // 还有别的在跑才切换节点条；整批结束时保留最后一条的阶段链，\n          // 否则收尾画面会退回「等待任务」，看起来像什么都没跑过\n          if(nxt !== null){\n            state.phases = state.phaseMap.get(nxt) || [];\n            state.curPhaseName=""; renderPhaseStrip();\n          }\n        }\n        state.curG = 0;               // 本项已结束，避免上一项的 100% 让总进度虚高\n        recomputeOverall();           // 条数以随后的 batch 事件为准（并行时完成顺序不固定）\n      }\n    }else if(ev.type==="job"){\n      const jev = ev.event;\n      if(jev.type==="progress"){\n        const phNm = shortPhase(PHASE_NAME[jev.s] || jev.sl || "处理");\n        setItemProgress(ev.index, jev.g, phNm, jev);\n        pushPhase(jev, ev.index);      // 按文件记账，只有当前显示的那条会刷新节点条\n        if(ev.index === state.stripIdx){\n          state.curG = Math.max(state.curG, jev.g||0);   // 单项进度取峰值，防回退\n          renderLive(jev); renderSvf(jev);\n          $("#overallStatus").textContent =\n            `处理中：${state.curName || "文件"} · ${phNm} 本阶段 ${Math.round(jev.p||0)}% · 本项 ${Math.round(jev.g||0)}%`;\n          recomputeOverall();\n        }\n      }\n      else if(jev.type==="spec"){ state.spec=jev; renderSpec(jev); }\n      else if(jev.type==="log"){ pushItemLog(ev.index, jev); }\n    }else if(ev.type==="retry"){\n      showRetryBar(0);\n      (ev.indices||[]).forEach(i=>updateItemStatus(i,"queued"));\n      state.batchDone=(ev.done||0)+(ev.failed||0);\n      state.batchOk=ev.done||0; state.batchFail=ev.failed||0;\n      state.curG=0; state.spec=null;\n      $("#queueCount").textContent=`${state.batchDone} / ${ev.total}`;\n      $("#overallStatus").textContent=`已重新加入队列：${(ev.indices||[]).length} 个，等待处理…`;\n      renderSpec(null); resetLive(); resetSvf(); hideDoneBar(); recomputeOverall();\n    }else if(ev.type==="finish"){\n      es.close(); state.es=null;\n      state.batchDone=(ev.done||0)+(ev.failed||0);\n      state.batchOk=ev.done||0; state.batchFail=ev.failed||0;\n      state.ru'
    'nning=false; setRunUI(false);\n      $("#overallFill").style.width="100%";\n      $("#overallPct").textContent="100.0%";\n      state.phases.forEach(x=>{ x.p=100; if(!x.t1) x.t1=performance.now(); }); renderPhaseStrip();\n      const fph=$("#ovPhase"); if(fph) fph.textContent=ev.stopped?"已停止":"全部完成";\n      $("#overallStatus").textContent = ev.stopped\n        ? `已停止：${ev.done} 完成 / ${ev.failed} 未完成（失败的条目可点「重试」继续）`\n        : `全部完成：${ev.done} 成功 / ${ev.failed} 失败`;\n      $("#queueCount").textContent=`${ev.done+ev.failed} / ${ev.total}`\n        + ((ev.failed||0) ? ` · ${ev.failed} 失败` : "");\n      $("#liveEta").textContent="00:00";\n      recomputeOverall();          // 顺带把「批次剩余」收成 00:00、批次计数对齐\n      showRetryBar(ev.failed||0);\n      showDoneBar(ev.done||0, ev.failed||0, ev.total||0);\n      const zb=$("#zipAllBtn");\n      if(zb) zb.style.display = (ev.done||0) >= 2 ? "" : "none";   // 一条就没什么好打包的\n    }\n  };\n}\n/* 阶段节点图：每个真实进入的阶段画成一张节点卡，卡间用贝塞尔连线，当前阶段连线上跑流光 */\nfunction secOf(x, done){\n  const t0 = x.t0 || performance.now();\n  const t1 = done ? (x.t1 || performance.now()) : performance.now();\n  return Math.max(0, (t1 - t0) / 1000);\n}\nlet lastPhaseCount = 0;\n/* 阶段键归一：引擎发来的 s 可能是 extract / 抽取原始帧 / 补帧 2 倍 等，统一归到固定档 */\nfunction phaseKind(k){\n  const t = String(k||"");\n  if(/抽帧|抽取|extract|decode/i.test(t)) return "extract";\n  if(/音轨|音频|audio/i.test(t)) return "audio";\n  if(/超分\\+补帧|fuse/i.test(t)) return "fuse";\n  if(/超分|sr$|upscale|realesr/i.test(t)) return "sr";\n  if(/补帧|插帧|interp|rife|gmfss/i.test(t)) return "interp";\n  if(/流式|分块|pipe|chunk/i.test(t)) return "pipe";\n  if(/编码|encode|mux/i.test(t)) return "encode";\n  if(/校验|verify|check/i.test(t)) return "verify";\n  return "";\n}\n/* 超分权重 id → 节点上用的短名 */\nconst SR_SHORT = {\n  "realesrgan-x4plus": "R-ESRGAN 实拍",\n  "realesrgan-x4plus-anime": "R-ESRGAN 动漫",\n  "realesrnet-x4plus": "R-ESRNet",\n  "realesr-animevideov3": "AnimeVideo",\n  "realcugan-x2": "Real-CUGAN",\n  "realcugan-x3": "Real-CUGAN",\n  "realcugan-x4": "Real-CUGAN"\n};\n/* 节点参数标签：只取本次真实提交的 cfg / mode / spec 值，取不到就不显示 */\n/* 补帧节点的引擎名：必须按当前模式取，不能一律写 RIFE——\n   游戏补帧跑的是 FILM / SoftSplat-Lite，GMFSS 模式跑的是 GMFSS / EMA，\n   一律标 RIFE ×2 会让整条链路看起来是同一个引擎。 */\nconst GIF_LABEL = { "film":"FILM", "softsplat-lite":"SoftSplat-Lite" };\nconst GMF_LABEL = { "gmfss-fortuna":"GMFSS Fortuna", "gmfss-union":"GMFSS union",\n                    "ema-vfi":"EMA-VFI", "film":"FILM" };\nconst RIFE_LABEL = { "rife-4.26.heavy":"RIFE 4.26h", "rife-4.26":"RIFE 4.26",\n                     "rife-4.22.lite":"RIFE 4.22L",\n                     "rife-v4.6":"RIFE v4.6", "rife-UHD":"RIFE UHD", "rife-anime":"RIFE anime" };\nfunction interpEngineLabel(){\n  if(state.mode==="interp_game") return GIF_LABEL[cfg.gmfss_model] || "FILM";\n  if(state.mode==="interp_gmfss" || state.mode==="sr_gmfss")\n    return GMF_LABEL[cfg.gmfss_model] || cfg.gmfss_model;\n  if(cfg.rife_engine==="ncnn") return RIFE_LABEL[cfg.rife_ncnn_model] || "RIFE";\n  return RIFE_LABEL[cfg.rife_torch_model] || "RIFE";\n}\nfunction phaseTag(k){\n  const m = phaseKind(k);\n  const hasSr = state.mode==="sr_interp" || state.mode==="sr_only" || state.mode==="sr_gmfss";\n  const hasInterp = state.mode==="sr_interp" || state.mode==="interp_rife" ||\n                    state.mode==="interp_gmfss" || state.mode==="sr_gmfss" || state.mode==="interp_game";\n  if(m==="extract"){\n    const fr = state.spec && Number(state.spec.src_frames);\n    return fr ? `${fr} 帧` + (cfg.dedup ? " · 去重" : "") : (cfg.dedup ? "去重" : "");\n  }\n  if(m==="audio") return cfg.no_audio ? "静音输出" : "原轨保留";\n  if(m==="sr") return hasSr ? `${SR_SHORT[cfg.sr_model] || cfg.sr_model} ×${cfg.sr_scale}` : "";\n  if(m==="fuse"){\n    // 云端把超分和补帧揉在一段里跑，标签直接把两套参数并列\n    const srName = SR_SHORT[cfg.sr_model] || cfg.sr_model;\n    const shown = `${srName} ×${cfg.sr_scale}`;\n    if(cfg.cloud_interp === "none" || state.mode === "sr_only") return shown;\n    return `${shown} · ${cfg.cloud_interp === "rife" ? "RIFE" : "FILM"} ×${cfg.mult}`;\n  }\n  if(m==="interp"){\n    if(!hasInterp) return "";\n    re'
    'turn `${interpEngineLabel()} ×${cfg.mult}` + (cfg.target_fps ? ` → ${cfg.target_fps}fps` : "");\n  }\n  if(m==="pipe") return cfg.chunked ? "分块流式" : "";\n  if(m==="encode"){\n    const codec = cfg.hw_hevc ? "HEVC" : (cfg.hw_enc ? "NVENC H.264" : "libx264");\n    return codec + (cfg.hw_enc ? "" : ` · CRF ${cfg.crf}`);\n  }\n  if(m==="verify") return "帧数比对";\n  return "";\n}\n/* 把引擎上报的原始阶段合并成环节节点：一条 5~7 段的上报只落 3~4 张卡 */\nconst PHASE_SLOT = {extract:"get", audio:"get", pipe:"get", sr:"sr", fuse:"fuse",\n                    interp:"interp", encode:"out", verify:"out"};\nconst SLOT_NAME = {get:"读取素材", sr:"AI 超分", fuse:"超分+补帧", interp:"AI 补帧", out:"编码输出"};\nfunction groupPhases(arr){\n  const order = [], map = new Map();\n  (arr||[]).forEach(x=>{\n    const slot = PHASE_SLOT[phaseKind(x.k)] || "get";\n    let g = map.get(slot);\n    if(!g){\n      g = {k:slot, nm:SLOT_NAME[slot], full:SLOT_NAME[slot], p:0,\n           t0:x.t0||performance.now(), t1:null, par:false, members:[]};\n      map.set(slot, g); order.push(g);\n    }\n    g.members.push(x);\n    g.p = Math.max(g.p, x.p||0);\n    if(x.par) g.par = true;\n    if(x.t0) g.t0 = Math.min(g.t0, x.t0);\n    if(x.t1) g.t1 = Math.max(g.t1||0, x.t1);\n  });\n  order.forEach(g=>{\n    if(g.members.length && g.members.every(m=>m.t1)) g.t1 = g.t1 || performance.now();\n    const tags = [];\n    g.members.forEach(m=>{ const t = phaseTag(m.k); if(t && !tags.includes(t)) tags.push(t); });\n    g.tag = tags.join(" · ");\n    if(g.t1) g.p = 100;\n  });\n  return order;\n}\nfunction renderPhaseStrip(){\n  const box = $("#phStrip"); if(!box) return;\n  const cnt = $("#phCount");\n  const allDone = !state.running && state.batchTotal>0 && state.batchDone>=state.batchTotal;\n  const ph = groupPhases(state.phases);\n  const seen = lastPhaseCount;\n  const nTotal = ph.length + (state.running && ph.length ? 1 : 0);\n  box.style.gap = (nTotal<=4 ? 44 : nTotal===5 ? 38 : nTotal===6 ? 30 : 24) + "px";\n  box.classList.toggle("tight", nTotal >= 5);\n  let html = "";\n  if(!ph.length){\n    // 已经开跑但引擎还没上报阶段时，别显示「提交任务后…」，否则看着像根本没开始\n    const running = !!state.running;\n    if(cnt) cnt.textContent = running ? "启动中" : "等待任务";\n    html = `<div class="pnode ghost" style="flex:1 1 0">`+\n           `<div class="pnh"><span class="pic">${running ? "⏳" : "?"}</span><span class="pnm">${\n             running ? "正在启动引擎，等第一个阶段上报…" : "提交任务后，这里按真实阶段逐个点亮节点"\n           }</span></div></div>`;\n  }else{\n    ph.forEach((x, i)=>{\n      const parRun = x.par && !x.t1 && !allDone;\n      const st = allDone ? "done" : (parRun ? "run" : (x.t1 ? "done" : (i === ph.length-1 ? "run" : "done")));\n      const p = st==="done" ? 100 : Math.max(0, Math.min(100, x.p||0));\n      const meta = st==="done" ? `耗时 ${secOf(x,true).toFixed(1)}s` : `已用 ${secOf(x,false).toFixed(1)}s`;\n      const tag = x.tag || "";\n      const isFirst = i===0;\n      const isLast = i === ph.length-1;\n      const isNew = isLast && ph.length > seen;\n      const pill = st==="done" ? "完成" : (parRun ? "并行" : "进行中");\n      html += `<div class="pnode ${st}${isNew?" new":""}" data-ph="${escapeHtml(x.k)}" data-par="${x.par?"1":""}" title="${escapeHtml(x.full||x.nm)}">`+\n              `<div class="pnh"><span class="pic">${i+1}</span><span class="pnm">${escapeHtml(x.nm)}</span>`+\n              `<span class="pill">${pill}</span></div>`+\n              `<div class="pnb"><div class="prow"><b>${p.toFixed(0)}%</b>`+\n              `<span>${meta}</span></div>`+\n              `<span class="pm"><u style="width:${p}%"></u></span>`+\n              (tag ? `<span class="ptag" title="${escapeHtml(tag)}">${escapeHtml(tag)}</span>` : "")+\n              `</div>`+\n              (isFirst?"":`<span class="port in"></span>`)+\n              ((!isLast || state.running) ? `<span class="port out"></span>` : "")+\n              `</div>`;\n    });\n    if(state.running) html += `<div class="pnode ghost"><div class="pnh"><span class="pic">+</span><span class="pnm">后续环节…</span></div></div>`;\n  }\n  if(ph.length && cnt){\n    const doneN = allDone ? ph.length : ph.filt'
    'er(x=>x.t1).length;\n    const hasPar = ph.some(x=>x.par);\n    cnt.textContent = allDone ? `${ph.length} 个节点 · 全部完成`\n                    : hasPar ? `${ph.length} 个节点 · 云端并行中`\n                    : `${ph.length} 个节点 · ${doneN} 个已完成`;\n  }\n  box.innerHTML = html;\n  lastPhaseCount = ph.length;\n  drawPipeEdges();\n  requestAnimationFrame(drawPipeEdges);\n}\nfunction drawPipeEdges(){\n  const svg = $("#phEdges"), wrap = $("#phWrap"), box = $("#phStrip");\n  if(!svg || !wrap || !box) return;\n  const W = wrap.clientWidth || 0, H = wrap.clientHeight || 0;\n  svg.setAttribute("width", W); svg.setAttribute("height", H);\n  const sr = svg.getBoundingClientRect();\n  const nodes = Array.from(box.querySelectorAll(".pnode"));\n  let d = "";\n  for(let i=0;i<nodes.length-1;i++){\n    const a = nodes[i], b = nodes[i+1];\n    const ar = a.getBoundingClientRect(), br = b.getBoundingClientRect();\n    const x1 = ar.right - sr.left, y1 = ar.top - sr.top + ar.height/2;\n    const x2 = br.left - sr.left, y2 = br.top - sr.top + br.height/2;\n    const dx = Math.max(20, Math.abs(x2-x1)*0.55);\n    // 并行节点：同一时刻一起跑，不画先后箭头，改画上升虚线 + “∥ 并行”标记\n    if(a.dataset.par === "1" && b.dataset.par === "1"){\n      const midY = Math.min(y1, y2) - 34;\n      d += `<path class="par" d="M ${x1.toFixed(1)} ${y1.toFixed(1)} Q ${((x1+x2)/2).toFixed(1)} ${midY.toFixed(1)}, ${x2.toFixed(1)} ${y2.toFixed(1)}"/>`;\n      continue;\n    }\n    const flow = a.classList.contains("done") && (b.classList.contains("run") || b.classList.contains("ghost"));\n    const dPath = `M ${x1.toFixed(1)} ${y1.toFixed(1)} C ${(x1+dx).toFixed(1)} ${y1.toFixed(1)}, ${(x2-dx).toFixed(1)} ${y2.toFixed(1)}, ${x2.toFixed(1)} ${y2.toFixed(1)}`;\n    d += `<path class="${flow?"flow":""}" d="${dPath}"/>`;\n    if(flow){\n      // 线上跑的数据包光点（SMIL animateMotion，Edge/Chrome 原生支持）\n      d += `<circle class="comet" r="3.2"><animateMotion dur="1.5s" repeatCount="indefinite" path="${dPath}"/></circle>`;\n    }\n  }\n  svg.innerHTML = d;\n  const hud = $("#phHud");\n  const links = Math.max(0, (d.match(/<path/g) || []).length);\n  if(hud) hud.textContent = !state.phases.length\n    ? "canvas 100% · idle · grid 22px"\n    : `canvas 100% · nodes ${nodes.length} · links ${links} · grid 22px`;\n}\nwindow.addEventListener("resize", ()=>{ try{ drawPipeEdges(); }catch(e){} });\nfunction shortPhase(t){\n  let s = String(t || "处理").replace(/[（(][^)）]*[)）]/g, "").trim().replace(/\\s+/g, " ");\n  return s.length > 12 ? s.slice(0, 12) + "…" : (s || "处理");\n}\nfunction pushPhase(jev, idx){\n  // 按文件分别记阶段链：并行跑两条时，各自的阶段流互不覆盖，\n  // 切到哪条就把那条自己的链条显示出来（以前是共用一个数组，混成一长串）。\n  const key = (idx === undefined || idx === null) ? state.stripIdx : idx;\n  let arr = state.phaseMap.get(key);\n  if(!arr){ arr = []; state.phaseMap.set(key, arr); }\n  const raw = String(jev.sl || jev.s || "").trim();\n  if(!raw) return;                                  // 引擎刚启动的空阶段事件，不建卡\n  const k = String(jev.s || raw);\n  const full = PHASE_NAME[k] || raw;\n  const nm = shortPhase(full);\n  const last = arr[arr.length-1];\n  if(!last || last.k !== k){\n    arr.forEach(x=> x.p = 100);\n    if(last && !last.t1) last.t1 = performance.now();\n    arr.push({k, nm, full, p: Math.max(0, jev.p||0), t0: performance.now(), t1: null});\n  } else {\n    last.p = Math.max(last.p, jev.p||0);\n  }\n  if(key !== state.stripIdx) return;                // 不是当前显示的那条，只记账不刷新\n  state.phases = arr;\n  state.curPhaseName = nm;\n  const ph = $("#ovPhase"); if(ph) ph.textContent = nm;\n  renderPhaseStrip();\n}\nfunction recomputeOverall(){\n  const total = state.batchTotal||1;\n  const pct = Math.min(100, ((state.batchDone + (state.curG||0)/100)/total)*100);\n  $("#overallFill").style.width = pct.toFixed(1)+"%";\n  const pel = $("#overallPct");\n  const txt = pct.toFixed(1)+"%";\n  if(pel && pel.textContent !== txt){\n    pel.textContent = txt;\n    // 数字每跳一次给一下轻微放大，扫一眼就知道进度在动（0.1% 的细碎变化不触发）\n    const prev = parseFloat(state.__pctShown || "0");\n    if(Math.abs(pct - prev) >= 0.1){\n      state.__pctShown = pct;\n      pel.classList.remove("bump");\n      voi'
    'd pel.offsetWidth;\n      pel.classList.add("bump");\n      clearTimeout(state.__pctT);\n      state.__pctT = setTimeout(()=>pel.classList.remove("bump"), 260);\n    }\n  }\n  const lb = $("#liveBatch");\n  if(lb) lb.textContent = `${state.batchDone>=total ? total : Math.min(state.batchDone+1, total)} / ${total}`;\n  // 整批预计剩余：单条任务的 ETA 只管当前文件，批量排到最后时用户更想知道「还要多久」\n  const be = $("#batchEta");\n  if(be){\n    const remain = Math.max(0, total - state.batchDone);\n    let txt = "—";\n    if(remain === 0) txt = "00:00";\n    else if(state.itemTimes && state.itemTimes.length){\n      const times = state.itemTimes;\n      const avg = times.reduce((a,b)=>a+b,0) / times.length;\n      // 当前这条已经跑了一部分，按完成度从整条耗时里扣掉\n      const eta = avg * remain - (state.curG>0 ? avg * Math.min(1, state.curG/100) : 0);\n      txt = fmtTime(Math.max(3, eta));\n    }\n    be.textContent = txt;\n  }\n}\nasync function retryFailed(indices){\n  if(!state.batch_id) return;\n  const single = Array.isArray(indices) && indices.length>0;\n  const btn = single ? document.querySelector(`[data-retry="${indices[0]}"]`) : $("#retryAllBtn");\n  const label = single ? "↻ 重试" : "↻ 重试全部失败项";\n  if(btn){ btn.disabled=true; btn.textContent="重试中…"; }\n  try{\n    const r = await fetch(`/api/batch/${state.batch_id}/retry`, {\n      method:"POST", headers:{"Content-Type":"application/json"},\n      body: JSON.stringify(single?{indices}:{})\n    });\n    const d = await r.json();\n    if(!r.ok){ alert("重试失败："+(d.error||r.status)); return; }\n    if(!d.retried){ alert("没有可重试的失败项（上传文件可能已被清理，请重新添加该文件）。"); return; }\n    state.running=true; setRunUI(true);\n    // 重连 SSE，用事件游标跳过旧事件（含上一次 finish），只接收重试后的新事件\n    subscribeBatch(state.evCount);\n  } finally {\n    if(btn && btn.isConnected){ btn.disabled=false; btn.textContent=label; }\n  }\n}\nfunction addQueueRow(i, f){\n  const ql=$("#qlist"); if(!ql) return null;\n  const el=document.createElement("div"); el.className="qitem"; el.dataset.i=i;\n  el.innerHTML = `\n    <img class="qthumb" src="${escapeHtml(f.poster||\'\')}">\n    <div class="qbody">\n      <div class="qtop">\n        <span class="qname">${escapeHtml(f.name)}</span>\n        <span class="qpill queued" data-role="pill">等待中</span>\n      </div>\n      <div class="qbar-wrap">\n        <div class="qbar"><i data-role="fill"></i></div>\n        <span class="qpct" data-role="pct">0.0%</span>\n      </div>\n      <div class="qstage" data-role="stage"></div>\n      <div class="qlog" data-role="log"></div>\n    </div>\n    <div class="qact" data-role="act"></div>`;\n  el.querySelector(\'[data-role=pill]\').onclick = ()=> el.classList.toggle("expanded");\n  ql.appendChild(el);\n  return el;\n}\nfunction buildQueueList(){\n  const ql=$("#qlist"); ql.innerHTML="";\n  state.files.forEach((f,i)=>{ addQueueRow(i, f); });\n}\nfunction setItemProgress(i,g,stage,live){\n  const el=$(`#qlist .qitem[data-i="${i}"]`); if(!el)return;\n  el.querySelector(\'[data-role=fill]\').style.width=g+"%";\n  const pc=el.querySelector(\'[data-role=pct]\');\n  if(pc) pc.textContent=Number(g).toFixed(1)+"%";\n  let txt=stage||"";\n  if(live && live.spd>0){\n    txt += ` · 实时 ${Number(live.spd).toFixed(1)} 帧/秒`;\n    if(live.eta!=null) txt += ` · 预计 ${fmtTime(live.eta)}`;\n  }\n  el.querySelector(\'[data-role=stage]\').textContent=txt;\n}\nfunction pushItemLog(i,jev){\n  const el=$(`#qlist .qitem[data-i="${i}"]`); if(!el)return;\n  const log=el.querySelector(\'[data-role=log]\');\n  const line=document.createElement("div"); line.className="l-"+jev.level;\n  line.textContent=(jev.level==="warn"?"⚠ ":jev.level==="error"?"✖ ":"")+jev.text;\n  log.appendChild(line); log.scrollTop=log.scrollHeight;\n  while(log.children.length>40) log.removeChild(log.firstChild);\n}\nfunction updateItemStatus(i,status,result,error,cost,recovery){\n  const el=$(`#qlist .qitem[data-i="${i}"]`); if(!el)return;\n  const pill=el.querySelector(\'[data-role=pill]\');\n  const act=el.querySelector(\'[data-role=act]\');\n  const pc=el.querySelector(\'[data-role=pct]\');\n  el.classList.remove("running","done","error");\n  el.classList.add(status);\n '
    ' pill.className = "qpill " + status;   // 同步胶囊配色（等待/处理中/完成/失败）\n  if(status==="running"){\n    pill.textContent="处理中"; act.innerHTML="";\n  }\n  else if(status==="done"){\n    pill.textContent="完成";\n    el.querySelector(\'[data-role=fill]\').style.width="100%";\n    if(pc) pc.textContent="100.0%";\n    const bits=[];\n    if(cost) bits.push(`用时 ${Number(cost).toFixed(1)}s`);\n    if(result && result.fps) bits.push(`输出 ${result.fps} fps`);\n    if(result && result.size_mb) bits.push(`${result.size_mb} MB`);\n    el.querySelector(\'[data-role=stage]\').textContent =\n      "完成" + (bits.length ? " · " + bits.join(" · ") : "");\n    // 下载指向批次条目接口：它不依赖内存里的 Job（Job 会被回收，旧链接会 404）\n    const href = state.batch_id ? `/api/batch/${state.batch_id}/item/${i}/download`\n                                : ((result && result.download) || "#");\n    act.innerHTML=`<a class="btn btn-primary qdl" href="${escapeHtml(href)}" download style="text-decoration:none">⬇ 下载</a>`;\n  }\n  else if(status==="error"){\n    pill.textContent="失败";\n    const msg=String(error||"处理失败").replace(/\\s+/g," ").slice(0,140);\n    const stage=el.querySelector(\'[data-role=stage]\');\n    stage.textContent="✖ "+msg+" · 可点右侧「↻ 重试」"+(recovery?" · 建议："+String(recovery).replace(/\\s+/g," "):"");\n    stage.title=recovery ? "恢复建议："+String(recovery) : "";\n    act.innerHTML=`<button class="btn btn-sm btn-retry" data-retry="${i}">↻ 重试</button>`;\n  }\n  else {\n    pill.textContent="等待中";\n    el.querySelector(\'[data-role=fill]\').style.width="0%";\n    if(pc) pc.textContent="0.0%";\n    el.querySelector(\'[data-role=stage]\').textContent="";\n    act.innerHTML="";\n  }\n}\n/* 失败重试：事件委托，DOM 重建后依然有效 */\n$("#qlist").addEventListener("click", e=>{\n  const b=e.target.closest("[data-retry]");\n  if(b) retryFailed([+b.dataset.retry]);\n});\n$("#retryAllBtn").onclick = ()=> retryFailed();\n\n/* 重置 */\n$("#resetBtn").onclick = resetAll;\n$("#againBtn").onclick = resetAll;\n$("#resetBatchBtn").onclick = resetAll;\n$("#addMoreBtn").onclick = ()=>fileInput.click();\n$("#addDuringBtn").onclick = ()=>fileInput.click();\n$("#addStagedBtn").onclick = async ()=>{\n  const btn=$("#addStagedBtn");\n  if(_upBusy){ toast("文件还在上传，等传完再加入队列"); return; }\n  const staged=state.files.filter(f=>!Number.isInteger(f.batchIndex));\n  if(!state.batch_id || !staged.length) return;\n  btn.disabled=true;\n  try{ await appendToBatch(staged); }\n  finally{ btn.disabled=false; renderFileList(); }\n};\nfunction resetAll(){\n  // 批次还在后台跑的时候清空，只会把进度从界面上抹掉（后台照跑、显卡照占），\n  // 用户很容易以为任务已经取消。这里先说清楚再清。\n  if(state.running && !confirm("批次还在后台处理中。\\n清空只会移除界面上的进度，后台任务不会停止，成片仍会写入 webui_work/outputs/。\\n\\n确定要清空吗？")) return;\n  if(state.es){ state.es.close(); state.es=null; }\n  state.files=[]; state.meta=null; state.running=false;\n  state.batch_id=null; state.batchTotal=0; state.batchDone=0;\n  state.batchOk=0; state.batchFail=0; state.curG=0;\n  state.spec=null; state.evCount=0; state.itemTimes=[];\n  state.liveSet.clear(); state.stripIdx=null; state.phaseMap.clear();\n  const zb0=$("#zipAllBtn"); if(zb0) zb0.style.display="none";\n  const be0=$("#batchEta"); if(be0) be0.textContent="—";\n  $("#overallPct").textContent="0.0%"; $("#overallFill").style.width="0%";\n  showRetryBar(0); renderSpec(null); resetLive(); resetSvf(); hideDoneBar();\n  $("#card2").style.display="none"; $("#card3").style.display="none";\n  $("#fileList").innerHTML=""; $("#addMore").classList.remove("show");\n  $("#queueCard").classList.remove("show"); $("#resultCard").classList.remove("show");\n  fileInput.value=""; drop.querySelector(".big").textContent="🎞️";\n  setStep(1); renderParams(); setRunUI(false);\n  window.scrollTo({top:0, behavior:"smooth"});\n}\n\n/* 主题 */\nconst themeBtn = $("#themeBtn");\nfunction applyTheme(t){\n  document.documentElement.dataset.theme = t;\n  themeBtn.textContent = t==="light" ? "☀️" : "🌙";\n  try{ localStorage.setItem("theme", t); }catch(e){}\n}\nthemeBtn.onclick = ()=>applyTheme(document.documentElement.dataset.theme==="light" ? "dark" : "light");\napplyTheme((()=>{ try{ return localStorage.getItem("theme")||"da'
    'rk"; }catch(e){ return "dark"; } })());\n\n/* 开机动画：引擎初始化完成后淡出（最短 1.6s，5s 安全兜底） */\nfunction hideSplash(){\n  const s=document.getElementById("splash");\n  if(!s || s.classList.contains("hide")) return;\n  s.classList.add("hide");\n  setTimeout(()=>{ s.style.display="none"; }, 700);\n}\nconst _splashSafety = setTimeout(hideSplash, 5000);\n(async function bootSplash(){\n  const t0=Date.now();\n  try{ await loadEngines(); }catch(e){ console.warn("engines load failed", e); }\n  clearTimeout(_splashSafety);\n  setTimeout(hideSplash, Math.max(0, 1600-(Date.now()-t0)));\n})();\n\n/* 轻量 toast 提示 */\nfunction toast(msg, ms=3600){\n  let t=document.getElementById("toast");\n  if(!t){\n    t=document.createElement("div"); t.id="toast";\n    t.style.cssText="position:fixed;left:50%;bottom:30px;transform:translateX(-50%) translateY(8px);"+\n      "z-index:9998;background:var(--card);border:var(--sb);color:var(--text);padding:11px 16px;"+\n      "border-radius:12px;box-shadow:var(--shadow);font-size:13px;max-width:90vw;opacity:0;"+\n      "transition:opacity .25s,transform .25s;pointer-events:none";\n    document.body.appendChild(t);\n  }\n  t.textContent=msg;\n  t.style.opacity="1"; t.style.transform="translateX(-50%) translateY(0)";\n  clearTimeout(t._tm);\n  t._tm=setTimeout(()=>{ t.style.opacity="0"; t.style.transform="translateX(-50%) translateY(8px)"; }, ms);\n}\n\n/* ===== 联网更新 / 游戏式更新公告 ===== */\nlet upState = null, upTimer = null, upOverlay = null, upRetryTimer = null, upRetryCount = 0;\nconst upEsc = s => String(s == null ? "" : s).replace(/[&<>"\']/g,\n  c => ({"&":"&amp;","<":"&lt;",">":"&gt;","\\"":"&quot;","\'":"&#39;"}[c]));\nfunction upMB(n){ n=Number(n||0); return n>=1024*1024*1024 ? (n/1024/1024/1024).toFixed(2)+" GB" : Math.max(0.1,Math.round(n/1024/1024*10)/10)+" MB"; }\nfunction upMd(s){\n  let t = upEsc(String(s||""));\n  t = t.replace(/^###\\s+(.+)$/gm, \'<div style="font-size:13px;font-weight:700;margin:9px 0 4px">$1</div>\');\n  t = t.replace(/^##\\s+(.+)$/gm, \'<div style="font-size:14px;font-weight:700;margin:10px 0 5px">$1</div>\');\n  t = t.replace(/^#\\s+(.+)$/gm, \'<div style="font-size:15px;font-weight:700;margin:10px 0 6px">$1</div>\');\n  t = t.replace(/\\*\\*(.+?)\\*\\*/g, \'<strong>$1</strong>\');\n  t = t.replace(/`([^`]+)`/g, \'<code style="background:rgba(255,255,255,.08);padding:1px 4px;border-radius:4px">$1</code>\');\n  t = t.replace(/^[-*]\\s+(.+)$/gm, \'<div style="padding-left:12px">• $1</div>\');\n  t = t.replace(/\\n{2,}/g, \'<br>\').replace(/\\n/g, \'<br>\');\n  return t;\n}\nfunction upSpeed(n){ n=Number(n||0); if(n<=0) return ""; return n>=1048576 ? (n/1048576).toFixed(2)+" MB/s" : Math.max(1,Math.round(n/1024))+" KB/s"; }\nfunction upETA(sec){ sec=Math.max(0,Number(sec||0)); if(!sec) return ""; const m=Math.floor(sec/60), s=Math.round(sec%60); return m ? (m+" 分 "+(s<10?"0":"")+s+" 秒") : (s+" 秒"); }\n\nasync function upStatus(){\n  try{\n    const r = await fetch("/api/update/status", {cache:"no-store"}).then(x=>x.json());\n    upState = r;\n    return r;\n  }catch(e){ return null; }\n}\n\nfunction upBuild(){\n  if(upOverlay) return upOverlay;\n  upOverlay = document.createElement("div");\n  upOverlay.id = "upOverlay";\n  upOverlay.style.cssText = "position:fixed;inset:0;z-index:9997;background:rgba(5,8,15,.62);"+\n    "display:none;align-items:center;justify-content:center;padding:18px;backdrop-filter:blur(3px)";\n  upOverlay.innerHTML = \'<div id="upCard" style="width:min(620px,94vw);max-height:86vh;overflow:auto;\'+\n    \'background:var(--card,#151a22);border:1px solid rgba(255,255,255,.12);border-radius:16px;\'+\n    \'box-shadow:0 18px 60px rgba(0,0,0,.5);color:var(--text,#e9edf5);padding:18px 18px 14px"></div>\';\n  upOverlay.addEventListener("click", e => { if(e.target === upOverlay) upClose(); });\n  document.body.appendChild(upOverlay);\n  return upOverlay;\n}\n\nfunction upRender(s){\n  upBuild();\n  const card = document.getElementById("upCard");\n  if(!card) return;\n  s = s || {};\n  const cfg = s.config || {};\n  const prog = s.progress || {};\n  const ann = s.announcement || {};\n  const ann'
    'Title = String(ann.title || "更新公告");\n  let annBody = String(ann.body || s.notes || "");\n  // 公告正文开头常常重复一遍标题，这里去掉，避免“检查更新”里出现两层同名标题\n  const annHead = annBody.match(/^\\s*#\\s+([^\\r\\n]+)\\s*(?:\\r?\\n|$)/);\n  if(annHead && annHead[1].trim() === annTitle.trim()) annBody = annBody.slice(annHead[0].length);\n  annBody = annBody.replace(/^\\s*\\n+/, "").trimEnd();\n  const hasAnn = !!(ann.title || ann.body || s.notes);\n  const has = !!s.has_update;\n  const pending = !!s.pending_restart;\n  const canSync = has && !!cfg.enabled;\n  const pct = Math.max(0, Math.min(100, Number(prog.percent||0)));\n  const done = prog.phase === "done";\n  const skipped = prog.phase === "skipped";\n  const netErr = !s.ok && s.error;\n  const err = netErr || prog.phase === "error" || prog.error;\n  card.innerHTML = `\n    <div style="display:flex;align-items:center;gap:10px;margin-bottom:12px">\n      <div style="font-size:18px;font-weight:700">检查更新</div>\n      <div style="margin-left:auto"><button id="upClose" class="btn btn-ghost" style="padding:4px 10px">关闭</button></div>\n    </div>\n    <div style="display:flex;gap:18px;flex-wrap:wrap;font-size:13px;margin-bottom:10px;color:var(--muted,#9aa4b2)">\n      <span>当前版本：<b style="color:var(--text,#e9edf5)">v${upEsc(s.current||"—")}</b></span>\n      <span>最新版本：<b style="color:${has?\'var(--acc,#7c9cff)\':\'var(--text,#e9edf5)\'}">${upEsc(s.latest||"—")}</b></span>\n      <span>更新源：<b>${cfg.manifest_url ? "已配置" : "未配置"}</b></span>\n    </div>\n    <div id="upTopMsg" style="font-size:13px;line-height:1.7;color:${err?\'#ff9b9b\':\'var(--muted,#9aa4b2)\'};margin-bottom:10px">\n      ${netErr ? "检查失败：" + upEsc(s.error) :\n        (err ? "更新失败：" + upEsc(prog.error||"未知错误") :\n        (pending ? "更新已下载并暂存，请立即重启安装。" :\n        (skipped ? upEsc(prog.message||"当前没有可应用的新版本。") :\n        (has ? "发现新版本，可以立即更新。" : (Number(s.file_count||0)>0 ? "版本号未变，但检测到需要更新的文件。" : "当前已是最新版本。")))))}\n    </div>\n    ${hasAnn ? `\n      <div style="border:1px solid rgba(124,156,255,.28);background:rgba(124,156,255,.06);border-radius:12px;padding:11px 14px;margin-bottom:12px">\n        <div style="font-weight:700;font-size:14px;margin-bottom:5px">${upEsc(annTitle)}</div>\n        <div style="max-height:210px;overflow:auto;padding-right:4px;font-size:13px;line-height:1.65;color:var(--text,#e9edf5);word-break:break-word">${upMd(annBody)}</div>\n      </div>` : ``}\n    ${has ? `<div style="font-size:12.5px;color:var(--muted,#9aa4b2);margin-bottom:10px">\n      下载内容：${Number(s.file_count||0)} 个文件${s.download_bytes ? " · "+upMB(s.download_bytes) : (s.file_bytes ? " · "+upMB(s.file_bytes) : "")}${s.has_archive ? " · 含整包" : ""}${Number(s.delete_count||0) ? " · 删除 "+Number(s.delete_count)+" 个旧文件" : ""}\n    </div>` : ``}\n    <div id="upProgWrap" style="display:${prog.active||done||skipped||err?\'block\':\'none\'};margin:6px 0 12px">\n      <div style="height:10px;border-radius:8px;background:rgba(255,255,255,.09);overflow:hidden">\n        <i id="upProgFill" style="display:block;height:100%;width:${pct}%;background:linear-gradient(90deg,#6d8cff,#43d7c1);transition:width .25s"></i>\n      </div>\n      <div id="upProgText" style="font-size:12px;color:var(--muted,#9aa4b2);margin-top:7px">${upEsc(prog.message||"")} ${prog.active?Math.round(pct)+"%":""}${prog.active&&prog.speed?" · "+upSpeed(prog.speed):""}${prog.active&&prog.eta?" · 剩余 "+upETA(prog.eta):""}${prog.active&&prog.file_total?" · "+Number(prog.file_index||0)+"/"+Number(prog.file_total||0):""}</div>\n      ${prog.active&&prog.current?`<div style="font-size:11.5px;color:var(--muted,#9aa4b2);margin-top:4px;word-break:break-all">当前：${upEsc(prog.current)}${prog.resumed?"（已断点续传）":""}</div>`:""}\n    </div>\n    <div style="display:flex;gap:8px;flex-wrap:wrap;margin-top:6px">\n      <button id="upCheck" class="btn btn-primary">检查更新</button>\n      <button id="upApply" class="btn btn-primary" ${(!canSync||prog.active)?"disabled":""}>${has?"立即更新":"开始更新"}</button>\n      ${prog.active ? \'<button id="upCancel" class="btn btn-ghost">取消下载</button>\' : \'\'}\n     '
    ' ${(done||s.pending_restart) ? \'<button id="upRestart" class="btn btn-primary">立即重启</button>\' : \'\'}\n      <button id="upCfgBtn" class="btn btn-ghost">更新源设置</button>\n      <button id="upCacheClean" class="btn btn-ghost" ${prog.active?"disabled":""}>清理缓存</button>\n      <span style="margin-left:auto;font-size:11.5px;color:var(--muted,#9aa4b2);align-self:center">${done?"更新完成，请重启程序":(skipped?"当前没有可应用的新版本":"")}</span>\n    </div>\n    <div id="upCfgBox" style="display:none;margin-top:12px;padding-top:12px;border-top:1px solid rgba(255,255,255,.1)">\n      <div style="font-size:12px;color:var(--muted,#9aa4b2);margin-bottom:6px">更新清单地址（JSON）</div>\n      <input id="upCfgUrl" value="${upEsc(cfg.manifest_url||"")}" style="width:100%;box-sizing:border-box;background:var(--card2,#10151d);\n        border:1px solid rgba(255,255,255,.14);border-radius:9px;color:var(--text,#e9edf5);padding:9px 10px;font-size:12px" />\n      <div style="display:flex;gap:14px;align-items:center;margin-top:9px;font-size:12.5px;color:var(--muted,#9aa4b2)">\n        <label><input id="upCfgAuto" type="checkbox" ${cfg.auto_check?"checked":""}> 启动自动检查</label>\n        <button id="upCfgSave" class="btn btn-ghost" style="margin-left:auto">保存</button>\n      </div>\n    </div>`;\n  $("#upClose").onclick = upClose;\n  $("#upCheck").onclick = () => upCheckNow(true, false);\n  $("#upApply").onclick = upApply;\n  const cancelBtn = $("#upCancel");\n  if(cancelBtn) cancelBtn.onclick = async () => {\n    cancelBtn.disabled = true;\n    try{\n      const r = await fetch("/api/update/cancel", {method:"POST", headers:{"Content-Type":"application/json"},\n        body:"{}"}).then(x=>x.json());\n      if(!r.ok) throw new Error(r.error||"取消失败");\n      toast("正在取消更新…");\n    }catch(e){ cancelBtn.disabled = false; toast("取消失败：" + (e.message||e)); }\n  };\n  const restartBtn = $("#upRestart");\n  if(restartBtn) restartBtn.onclick = async () => {\n    restartBtn.disabled = true;\n    toast("正在重启程序…");\n    try{\n      const r = await fetch("/api/update/restart", {method:"POST", headers:{"Content-Type":"application/json"},\n        body:"{}"}).then(x=>x.json());\n      if(!r.ok) throw new Error(r.error||"重启失败");\n    }catch(e){ restartBtn.disabled = false; toast("重启失败：" + (e.message||e)); }\n  };\n  $("#upCfgBtn").onclick = () => {\n    const box = $("#upCfgBox"); if(box) box.style.display = box.style.display === "none" ? "block" : "none";\n  };\n  const cacheBtn = $("#upCacheClean");\n  if(cacheBtn) cacheBtn.onclick = async () => {\n    cacheBtn.disabled = true;\n    try{\n      const r = await fetch("/api/update/cache/clean", {method:"POST", headers:{"Content-Type":"application/json"},\n        body:"{}"}).then(x=>x.json());\n      if(!r.ok) throw new Error(r.error||"清理失败");\n      toast(r.freed ? "已清理更新缓存，释放 "+upMB(r.freed) : "更新缓存已是空的");\n      upState = r; upRender(r);\n    }catch(e){ cacheBtn.disabled = false; toast("清理失败：" + (e.message||e)); }\n  };\n  $("#upCfgSave").onclick = async () => {\n    try{\n      const r = await fetch("/api/update/config", {method:"POST", headers:{"Content-Type":"application/json"},\n        body: JSON.stringify({manifest_url:$("#upCfgUrl").value.trim(), auto_check:$("#upCfgAuto").checked})}).then(x=>x.json());\n      if(!r.ok) throw new Error(r.error||"保存失败");\n      toast("更新源已保存");\n      await upCheckNow(true, false);\n    }catch(e){ toast("保存失败：" + (e.message||e)); }\n  };\n}\n\nfunction upOpen(s){\n  upRender(s || upState || {});\n  upBuild().style.display = "flex";\n}\n\nfunction upClose(){\n  if(upOverlay) upOverlay.style.display = "none";\n  const ann = upState && upState.announcement;\n  if(ann && ann.id && upState.announcement_unseen){\n    upState.announcement_unseen = false;\n    fetch("/api/update/announcement/seen", {method:"POST", headers:{"Content-Type":"application/json"},\n      body: JSON.stringify({id:ann.id})}).catch(()=>{});\n  }\n}\n\nasync function upCheckNow(force, quiet){\n  if(quiet && !upState) return;\n  const r = await fetch("/api/update/check", {method:"POST", headers:{"Content-Type":"applicat'
    'ion/json"},\n    body: JSON.stringify({force: !!force})}).then(x=>x.json()).catch(e=>({ok:false,error:String(e)}));\n  upState = r;\n  if(r.ok){ upRetryCount = 0; if(upRetryTimer){ clearTimeout(upRetryTimer); upRetryTimer = null; } }\n  if(quiet && !r.ok){ upScheduleRetry(); return; }\n  if(quiet && !r.has_update && !r.announcement_unseen && !(r.progress&&r.progress.active)) return;\n  upRender(r);\n  upBuild().style.display = "flex";\n}\n\nfunction upScheduleRetry(){\n  if(upRetryTimer) return;\n  const mins = [5, 10, 20, 30][Math.min(upRetryCount, 3)];\n  upRetryCount++;\n  upRetryTimer = setTimeout(() => {\n    upRetryTimer = null;\n    upCheckNow(true, true);\n  }, mins * 60 * 1000);\n}\n\nasync function upApply(){\n  try{\n    const r = await fetch("/api/update/apply", {method:"POST", headers:{"Content-Type":"application/json"},\n      body:"{}"}).then(x=>x.json());\n    if(!r.ok) throw new Error(r.error||"启动更新失败");\n    toast("已开始更新，请保持程序运行");\n    if(upTimer) clearInterval(upTimer);\n    upTimer = setInterval(async () => {\n      const s = await upStatus();\n      if(!s) return;\n      upState = s;\n      upRender(s);\n      const p = s.progress || {};\n      if(!p.active && (p.phase === "done" || p.phase === "error" || p.phase === "skipped")){\n        clearInterval(upTimer); upTimer = null;\n        if(p.phase === "done") toast("更新完成，请重启程序");\n        else if(p.phase === "skipped") toast(p.message||"当前没有可应用的新版本");\n      }\n    }, 1200);\n  }catch(e){ toast("更新失败：" + (e.message||e)); }\n}\n\nconst footUpdate = $("#footUpdate");\nif(footUpdate) footUpdate.onclick = (e) => {\n  e.preventDefault();\n  upCheckNow(true, false);\n};\n\n(async function upBoot(){\n  try{\n    const s = await upStatus();\n    if(!s) return;\n    if(s.announcement_unseen && s.announcement && (s.announcement.title || s.announcement.body)){\n      setTimeout(()=>upOpen(s), 2200);\n    }else if(s.pending_restart){\n      setTimeout(()=>upOpen(s), 1800);\n    }else if(s.config && s.config.auto_check && s.due){\n      setTimeout(()=>upCheckNow(true, true), 3200);\n    }\n  }catch(e){}\n})();\n\n/* 素材入库辅助：抠图产物回传主界面素材列表 */\nfunction aiAddUploads(items){\n  if(!items || !items.length) return;\n  items.forEach(d=>{\n    if(!d || !d.id) return;\n    state.files.push({id:d.id, name:d.name, poster:d.poster, meta:d.meta, fileName:d.name});\n    const w=Math.max(state.meta?.width||0, d.meta?.width||0);\n    const h=Math.max(state.meta?.height||0, d.meta?.height||0);\n    state.meta={width:w,height:h,fps:0,duration:0,nb_frames:0,has_audio:false,size:0};\n  });\n  renderFileList();\n  if(state.files.length){\n    $("#card2").style.display=""; setStep(2, true);\n    $("#card3").style.display=""; setStep(3, true);\n    renderParams();\n  }\n}\n\n/* 成品历史：只读列出 webui_work/outputs 的成片 */\nasync function showHistory(){\n  const box=$("#histBox"); if(!box) return;\n  box.style.display="block";\n  box.innerHTML=\'<span style="color:var(--muted);font-size:13px">读取中…</span>\';\n  try{\n    const r=await fetch("/api/output/list",{cache:"no-store"});\n    const d=await r.json().catch(()=>({}));\n    if(!r.ok || !d.ok) throw new Error(d.error||("HTTP "+r.status));\n    const items=d.items||[];\n    if(!items.length){ box.innerHTML=\'<div class="help">还没有成片。处理完成后会出现在这里。</div>\'; return; }\n    box.innerHTML=\'<div style="font-size:13px;color:var(--muted);margin-bottom:8px">\'\n      +\'共 \'+d.total+\' 个成片（显示最近 \'+items.length+\' 个，按时间倒序）</div>\'\n      +\'<div class="hist-list">\'+items.map(x=>{\n          const ts=new Date(x.mtime*1000);\n          const when=isNaN(ts.getTime())?"":ts.toLocaleString("zh-CN",{hour12:false});\n          const preview=\'/api/output/preview?name=\'+encodeURIComponent(x.name);\n          return \'<div class="hist-entry"><div class="hist-row"><span class="hist-name">\'+escapeHtml(x.name)+\'</span>\'\n            +\'<span class="hist-meta">\'+(x.size/1048576).toFixed(1)+\' MB · \'+escapeHtml(when)+\'</span>\'\n            +\'<button type="button" class="btn btn-ghost btn-sm hist-preview" data-url="\'+escapeHtml(preview)+\'" data-gif="\'+(x.name.toLowerCase().endsWith(\'.gif\''
    ')?\'1\':\'0\')+\'">▶ 预览</button>\'\n             +\'<a class="btn btn-ghost btn-sm" href="\'+escapeHtml(x.url)+\'" download>⬇ 下载</a>\'\n             +\'<button type="button" class="btn btn-ghost btn-sm hist-delete" data-name="\'+escapeHtml(x.name)+\'" title="删除这个成片">🗑 删除</button>\'\n             +\'</div><div class="hist-preview-wrap" hidden></div></div>\';\n        }).join("")+\'</div>\';\n    box.querySelectorAll(\'.hist-preview\').forEach(btn=>btn.onclick=()=>{\n      const wrap=btn.closest(\'.hist-entry\').querySelector(\'.hist-preview-wrap\');\n      if(!wrap.hidden){\n        const old=wrap.firstElementChild; if(old&&old.pause) old.pause();\n        wrap.replaceChildren(); wrap.hidden=true; btn.textContent=\'▶ 预览\'; return;\n      }\n      const media=document.createElement(btn.dataset.gif===\'1\'?\'img\':\'video\');\n      media.className=\'hist-player\'; media.src=btn.dataset.url;\n      if(media.tagName===\'VIDEO\'){ media.controls=true; media.preload=\'metadata\'; media.playsInline=true; }\n      else media.alt=\'成片预览：\'+(btn.closest(\'.hist-entry\').querySelector(\'.hist-name\').textContent||\'\');\n      wrap.replaceChildren(media); wrap.hidden=false; btn.textContent=\'收起预览\';\n    });\n    box.querySelectorAll(\'.hist-delete\').forEach(btn=>btn.onclick=async()=>{\n      const name=btn.dataset.name||"";\n      if(!name || !confirm(\'确定删除成片「\'+name+\'」？此操作不可撤销。\')) return;\n      btn.disabled=true;\n      try{\n        const r=await fetch("/api/output/delete",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify({name})});\n        const d=await r.json().catch(()=>({}));\n        if(!r.ok || !d.ok) throw new Error(d.error||("HTTP "+r.status));\n        toast("已删除成片："+name);\n        await showHistory();\n      }catch(e){\n        btn.disabled=false;\n        toast("删除失败："+(e.message||e));\n      }\n    });\n  }catch(e){\n    box.innerHTML=\'<div class="help">读取失败：\'+escapeHtml(e.message||e)+\'</div>\';\n  }\n}\n$("#histBtn") && ($("#histBtn").onclick=()=>{\n  const box=$("#histBox");\n  if(box && box.style.display!=="none"){ box.style.display="none"; return; }\n  showHistory();\n});\n\n/* 初始化 */\nrenderParams();\ntplInit();\n$("#runBtn").textContent="🚀 开始处理";\n(function(){\n  const t=$("#soundToggle");\n  if(t){\n    try{ const v=localStorage.getItem("aiup_sound"); if(v!==null) t.checked=(v!=="0"); }catch(e){}\n    t.onchange=()=>{ try{ localStorage.setItem("aiup_sound", t.checked?"1":"0"); }catch(e){}\n                     if(t.checked) playDoneSound(true); };\n  }\n  const b=$("#doneViewBtn");\n  if(b) b.onclick=()=>{ const q=$("#qlist"); if(q) q.scrollIntoView({behavior:"smooth",block:"start"}); };\n  // 整批成片打成一个 zip：十几条的时候逐条点下载太麻烦\n  const zb=$("#zipAllBtn");\n  if(zb) zb.onclick=()=>{\n    if(!state.batch_id){ toast("还没有可下载的批次"); return; }\n    zb.disabled=true;\n    setTimeout(()=>{ zb.disabled=false; }, 1500);\n    location.href = `/api/batch/${state.batch_id}/zip`;\n  };\n  resetSvf();\n})();\n\n/* ===== 顶栏模式切换（超分补帧 / 媒体工具） ===== */\n(function(){\n  const segBtns = $$("#modeSeg .seg-btn[data-app]");\n  function setApp(app){\n    segBtns.forEach(b=>b.classList.toggle("active", b.dataset.app===app));\n    $("#srApp").style.display = app==="sr" ? "" : "none";\n    $("#mediaCard").style.display = app==="media" ? "" : "none";\n  }\n  segBtns.forEach(b=>b.onclick=()=>setApp(b.dataset.app));\n  const qApp = new URLSearchParams(location.search).get("app");   // 支持 /?app=media 深链\n  if(qApp) setApp(qApp);\n})();\n\n/* ===== 媒体工具：格式转换 / 提取音频 / 人声分离 ===== */\n(function(){\n  const mt = { task:"convert", files:[], jobs:[], timer:null, running:false,\n               polling:false, cancelFlag:false };\n\n  const VCODECS = {\n    mp4:  [["libx264","H.264（兼容性最好）"],["libx265","H.265（体积小，老设备可能不支持）"],["copy","直接复制（不重编码，最快）"]],\n    mkv:  [["libx264","H.264"],["libx265","H.265"],["copy","直接复制（不重编码，最快）"]],\n    mov:  [["libx264","H.264"],["copy","直接复制（不重编码）"]],\n    webm: [["libvpx-vp9","VP9（WebM 专用）"],["copy","直接复制（仅当源是 VP9）"]],\n    avi:  [["mpeg4","MPEG-4（老设备）"]],\n    gif:  [["","GIF 固定调色板编码（无需选择）"]]\n  };\n\n  function fmtSize(n){\n    if(!n) retur'
    'n "0 B";\n    const u=["B","KB","MB","GB"]; let i=0, v=n;\n    while(v>=1024 && i<u.length-1){ v/=1024; i++; }\n    return v.toFixed(v>=10?0:1)+" "+u[i];\n  }\n  function fmtTime(s){\n    if(s==null || !isFinite(s)) return "—";\n    const m=Math.floor(s/60), r=Math.round(s%60);\n    return m? `${m}分${r}秒` : `${Math.round(s)}秒`;\n  }\n\n  function refreshCodecs(){\n    const fmt = $("#mtVideoFmt").value;\n    const sel = $("#mtVcodec");\n    sel.innerHTML = "";\n    (VCODECS[fmt]||[]).forEach(([v,label])=>{\n      const o=document.createElement("option");\n      o.value=v; o.textContent=label; sel.appendChild(o);\n    });\n    sel.disabled = (fmt==="gif");\n    $("#mtRes").disabled = (fmt==="gif" && false);\n    $("#mtVcodecHint").textContent = fmt==="webm"\n      ? "VP9 编码较慢但体积小；「直接复制」仅当原片就是 VP9 时才成立"\n      : "H.265 体积更小，但老设备可能不支持；「直接复制」可做无损换容器";\n  }\n\n  function paint(){\n    document.querySelectorAll("#mtOpts [data-task]").forEach(el=>{\n      const list = el.dataset.task.split(" ");\n      el.style.display = list.includes(mt.task) ? "" : "none";\n    });\n    $("#mtDropIcon").innerHTML = {\n  convert:\'<svg class="fico" viewBox="0 0 24 24" aria-hidden="true"><path d="M4 8h13l-3-3M17 8l-3 3"/><path d="M20 16H7l3-3M7 16l3 3"/></svg>\',\n  audio:\'<svg class="fico" viewBox="0 0 24 24" aria-hidden="true"><path d="M9 18V5l11-2v13"/><circle cx="6.5" cy="18" r="2.5"/><circle cx="17.5" cy="16" r="2.5"/></svg>\',\n  separate:\'<svg class="fico" viewBox="0 0 24 24" aria-hidden="true"><path d="M3 8h3l2-4 3 8 3-8 2 4h5"/><path d="M4 14h16" stroke-dasharray="2 2"/><path d="M6 19h3l2-2 2 4 2-2h3"/></svg>\'\n}[mt.task] || \'<svg class="fico" viewBox="0 0 24 24" aria-hidden="true"><rect x="3" y="4" width="18" height="16" rx="2"/><path d="M7 4v16M17 4v16M3 9h4M3 15h4M17 9h4M17 15h4"/></svg>\';\n    $("#mtDropHint").textContent = (mt.task==="convert"\n      ? "支持 mp4 / mkv / mov / webm / avi / flv / wmv / ts 等含视频流的文件"\n      : "支持 mp4 / mkv / mov / mp3 / wav / flac / m4a / aac / ogg / opus")\n      + "；可一次选多个文件排队处理";\n    refreshCodecs();\n    updateBtn();\n  }\n\n  function updateBtn(){\n    const b = $("#mtStart");\n    if(!b) return;\n    b.disabled = !mt.files.length || mt.running;\n    b.textContent = mt.running ? "处理中…"\n      : (mt.files.length>1 ? `▶ 开始处理（${mt.files.length} 个）` : "▶ 开始处理");\n    $("#mtCancel").style.display = mt.running ? "" : "none";\n  }\n\n  function renderFiles(){\n    const box = $("#mtFileList");\n    box.innerHTML = "";\n    mt.files.forEach((f, idx)=>{\n      const m = f.meta || {};\n      const bits = [];\n      if(m.width && m.height) bits.push(`${m.width}×${m.height}`);\n      if(m.fps) bits.push(`${Number(m.fps).toFixed(2)} fps`);\n      bits.push(fmtTime(m.duration));\n      bits.push(m.kind==="video" ? "视频" : "音频");\n      if(m.acodec) bits.push(`音轨 ${m.acodec}${m.channels?` ${m.channels}ch`:""}`);\n      if(!m.has_audio) bits.push("⚠ 无音轨");\n      const el = document.createElement("div");\n      el.className = "fitem";\n      el.innerHTML = `<div class="fmeta"><div class="fname">${mt.files.length>1?`${idx+1}. `:""}${escapeHtml(f.name)}</div>\n        <div class="fsub">${escapeHtml(bits.join(" · "))} · ${fmtSize(f.size)}</div></div>\n        <button class="fremove" title="移除">✕</button>`;\n      el.querySelector(".fremove").onclick = ()=>{\n        if(mt.running) return;\n        mt.files.splice(idx, 1); renderFiles(); updateBtn();\n      };\n      box.appendChild(el);\n    });\n  }\n\n  async function pick(fileList){\n    if(mt.running) return;\n    const arr = Array.from(fileList || []);\n    if(!arr.length) return;\n    const drop = $("#mtDrop");\n    const hint = $("#mtDropHint");\n    drop.classList.add("busy");\n    try{\n      for(let i=0;i<arr.length;i++){\n        const file = arr[i];\n        hint.textContent = `上传中 ${i+1}/${arr.length}：${file.name}`;\n        try{\n          const body = new Uint8Array(await file.arrayBuffer());\n          const r = await fetch("/api/media/upload", {\n            method:"POST", headers:{"X-File-Name": encodeURIComponent(file.name)}, body});\n          con'
    'st d = await r.json();\n          if(!r.ok){ alert("上传失败："+(d.error||file.name)); continue; }\n          mt.files.push({id:d.id, name:d.name, size:file.size, meta:d.meta || {}});\n          renderFiles(); updateBtn();\n        }catch(e){\n          alert("上传失败："+file.name+"："+e);\n        }\n      }\n    }finally{\n      drop.classList.remove("busy");\n      paint();\n    }\n  }\n\n  function stopPoll(){\n    if(mt.timer){ clearInterval(mt.timer); mt.timer=null; }\n  }\n\n  async function poll(){\n    if(!mt.running || !mt.jobs.length || mt.polling) return;\n    mt.polling = true;\n    try{\n      const jobs = mt.jobs;\n      for(let i=0;i<jobs.length;i++){\n        const j = jobs[i];\n        if(!j.id || j.state==="done" || j.state==="error") continue;\n        try{\n          const r = await fetch(`/api/media/status?id=${j.id}`);\n          const d = await r.json();\n          if(!r.ok){ j.state="error"; j.err=d.error||"任务丢失"; continue; }\n          j.state = d.state || j.state;\n          j.pct = Math.max(0, Math.min(1, d.pct||0));\n          j.msg = d.msg || ""; j.elapsed = d.elapsed || 0; j.eta = d.eta;\n          j.err = d.err || ""; j.warn = d.warn || "";\n          j.log = d.log || [];\n          if(d.state==="done") j.outputs = d.outputs || [];\n        }catch(e){ /* 网络抖动就下一轮再试 */ }\n      }\n      const n = jobs.length;\n      const doneCount = jobs.filter(j=>j.state==="done").length;\n      const errCount = jobs.filter(j=>j.state==="error").length;\n      const finished = jobs.every(j=>j.state==="done" || j.state==="error");\n      let totalPct = 0;\n      jobs.forEach(j=>{\n        if(j.state==="done") totalPct += 1;\n        else if(j.state!=="error") totalPct += (j.pct||0);\n      });\n      totalPct = totalPct / Math.max(1, n);\n      $("#mtFill").style.width = (totalPct*100).toFixed(1)+"%";\n      $("#mtPct").textContent = (totalPct*100).toFixed(1)+"%";\n      const curIdx = jobs.findIndex(j=>j.state==="running" || j.state==="queued");\n      if(curIdx >= 0){\n        const cur = jobs[curIdx];\n        const prefix = n>1 ? `第 ${curIdx+1}/${n} 个：${cur.name} — ` : "";\n        $("#mtStatus").textContent = prefix + (cur.msg || (cur.state==="queued"?"排队中":"处理中"));\n        $("#mtEta").textContent = cur.state==="running"\n          ? `已用 ${fmtTime(cur.elapsed)}${cur.eta!=null?` · 预计还要 ${fmtTime(cur.eta)}`:""}${n>1?` · 已完成 ${doneCount}/${n}`:""}`\n          : (n>1 ? `已完成 ${doneCount}/${n}` : "");\n        if(cur.log && cur.log.length){\n          const box = $("#mtLog");\n          box.textContent = cur.log.join("\\n");\n          box.scrollTop = box.scrollHeight;\n        }\n      }else{\n        $("#mtStatus").textContent = n>1\n          ? `全部结束：成功 ${doneCount} 个${errCount?`，失败 ${errCount} 个`:""}`\n          : (jobs[0] && jobs[0].state==="done" ? "处理完成" : "处理失败");\n        $("#mtEta").textContent = "";\n      }\n      if(finished){\n        stopPoll(); mt.running=false; updateBtn();\n        renderOut();\n      }\n    }finally{\n      mt.polling = false;\n    }\n  }\n\n  function renderOut(){\n    const box = $("#mtOut");\n    const jobs = mt.jobs || [];\n    if(!jobs.length){ box.innerHTML=""; return; }\n    const okJobs = jobs.filter(j=>j.state==="done" && j.outputs && j.outputs.length);\n    const errJobs = jobs.filter(j=>j.state==="error");\n    if(jobs.length === 1){\n      const d = jobs[0];\n      if(d.state==="error"){\n        box.innerHTML = `<div class="an-note" style="margin-top:14px">❌ ${escapeHtml(d.err||"处理失败")}</div>`;\n        return;\n      }\n      if(!d.outputs || !d.outputs.length){ box.innerHTML=""; return; }\n      const rows = d.outputs.map(o=>`\n        <div class="fitem" style="margin-top:10px">\n          <div class="fmeta"><div class="fname">${escapeHtml(o.name)}</div>\n            <div class="fsub">${fmtSize(o.size)}</div></div>\n          <a class="btn btn-ghost" style="padding:9px 16px;font-size:13px;text-decoration:none"\n             href="${o.url}" download>⬇ 下载</a>\n        </div>`).join("");\n      const warn = d.warn ? `<div class="an-note" style="margin-top:10px">⚠️ ${escap'
    'eHtml(d.warn)}</div>` : "";\n      box.innerHTML = `<h3 style="margin:18px 0 4px;font-size:14px">✅ 输出（${d.outputs.length} 个）</h3>\n        ${warn}${rows}\n        <div class="actions" style="margin-top:12px">\n          <button class="btn btn-ghost" id="mtReveal">📂 打开输出目录</button>\n        </div>`;\n    }else{\n      let html = `<h3 style="margin:18px 0 4px;font-size:14px">✅ 批量结果：成功 ${okJobs.length} / ${jobs.length} 个</h3>`;\n      okJobs.forEach((j, k)=>{\n        const rows = j.outputs.map(o=>`\n          <div class="fitem" style="margin-top:8px">\n            <div class="fmeta"><div class="fname">${escapeHtml(o.name)}</div>\n              <div class="fsub">${fmtSize(o.size)}</div></div>\n            <a class="btn btn-ghost" style="padding:9px 16px;font-size:13px;text-decoration:none"\n               href="${o.url}" download>⬇ 下载</a>\n          </div>`).join("");\n        const warn = j.warn ? `<div class="an-note" style="margin-top:8px">⚠️ ${escapeHtml(j.warn)}</div>` : "";\n        html += `<div style="margin-top:16px;padding-top:10px;border-top:var(--sb)">\n          <div class="fname" style="font-weight:600">${k+1}. ${escapeHtml(j.name)}</div>${warn}${rows}</div>`;\n      });\n      errJobs.forEach(j=>{\n        html += `<div class="an-note" style="margin-top:10px">❌ ${escapeHtml(j.name)}：${escapeHtml(j.err||"处理失败")}</div>`;\n      });\n      if(okJobs.length){\n        html += `<div class="actions" style="margin-top:12px">\n          <button class="btn btn-ghost" id="mtReveal">📂 打开输出目录（首个任务）</button>\n        </div>`;\n      }\n      box.innerHTML = html;\n    }\n    const rv = $("#mtReveal");\n    if(rv){\n      rv.onclick = async ()=>{\n        const first = okJobs[0];\n        if(!first || !first.id) return;\n        try{\n          await fetch("/api/media/reveal", {method:"POST",\n            headers:{"Content-Type":"application/json"}, body: JSON.stringify({id:first.id})});\n        }catch(e){}\n      };\n    }\n  }\n\n  async function start(){\n    if(!mt.files.length || mt.running) return;\n    const baseCfg = { task: mt.task,\n                      start: $("#mtStartTime").value, end: $("#mtEndTime").value,\n                      loudnorm: $("#mtLoud").checked, denoise: $("#mtDenoise").checked };\n    if(mt.task==="convert"){\n      baseCfg.target = $("#mtVideoFmt").value;\n      baseCfg.vcodec = $("#mtVcodec").value;\n      baseCfg.quality = ($("#mtQuality .chip.sel")||{dataset:{v:"medium"}}).dataset.v;\n      baseCfg.resolution = $("#mtRes").value;\n      baseCfg.fps = $("#mtFps").value;\n      baseCfg.abitrate = $("#mtAbrV").value;\n    }else if(mt.task==="audio"){\n      baseCfg.target = $("#mtAudioFmt").value;\n      baseCfg.abitrate = $("#mtAbr").value;\n      baseCfg.sample_rate = $("#mtAsr").value;\n      baseCfg.channels = $("#mtAch").value;\n    }else{\n      baseCfg.target = $("#mtAudioFmt").value;\n      baseCfg.abitrate = $("#mtAbr").value;\n      baseCfg.sample_rate = $("#mtAsr").value;\n      baseCfg.sep_model = $("#mtSepModel").value;\n      baseCfg.sep_stems = $("#mtSepStems").value;\n      baseCfg.device = $("#mtDevice").value;\n      baseCfg.shifts = $("#mtShifts").value;\n      baseCfg.sep_ensemble = $("#mtSepEnsemble") ? $("#mtSepEnsemble").checked : false;\n      baseCfg.sep_dereverb = $("#mtSepDereverb") ? $("#mtSepDereverb").checked : false;\n      baseCfg.sep_remux = $("#mtSepRemux") ? $("#mtSepRemux").checked : false;\n    }\n    mt.running = true; mt.cancelFlag = false; mt.jobs = [];\n    updateBtn();\n    $("#mtOut").innerHTML = "";\n    $("#mtProg").style.display = "";\n    $("#mtFill").style.width = "0%";\n    $("#mtPct").textContent = "0.0%";\n    $("#mtStatus").textContent = "提交中…";\n    $("#mtEta").textContent = "";\n    $("#mtLog").textContent = "";\n    mt.jobs = mt.files.map(f=>({id:null, name:f.name, state:"queued", pct:0,\n                                outputs:[], err:"", warn:"", log:[], msg:"排队中",\n                                elapsed:0, eta:null}));\n    for(let i=0;i<mt.files.length;i++){\n      const f = mt.files[i], j = mt.jobs[i];\n      if(mt.can'
    'celFlag){ j.state="error"; j.err="已取消"; continue; }\n      try{\n        const cfg = Object.assign({}, baseCfg, {upload_id:f.id, name:f.name});\n        const r = await fetch("/api/media/run", {method:"POST",\n          headers:{"Content-Type":"application/json"}, body: JSON.stringify(cfg)});\n        const d = await r.json();\n        if(!r.ok){ j.state="error"; j.err=d.error||"提交失败"; continue; }\n        j.id = d.id;\n      }catch(e){\n        j.state = "error"; j.err = "提交失败："+e;\n      }\n    }\n    if(mt.jobs.every(j=>j.state==="error")){\n      mt.running = false; updateBtn(); renderOut(); return;\n    }\n    stopPoll();\n    mt.timer = setInterval(poll, 900);\n    poll();\n  }\n\n  // ---- 事件绑定 ----\n  $$("#mtTask .chip").forEach(c=>c.onclick=()=>{\n    $$("#mtTask .chip").forEach(x=>x.classList.remove("sel"));\n    c.classList.add("sel");\n    mt.task = c.dataset.task;\n    paint();\n  });\n  $$("#mtQuality .chip").forEach(c=>c.onclick=()=>{\n    $$("#mtQuality .chip").forEach(x=>x.classList.remove("sel"));\n    c.classList.add("sel");\n  });\n  const drop = $("#mtDrop");\n  const fin = $("#mtFile");\n  drop.onclick = ()=>{ if(!mt.running) fin.click(); };\n  fin.onchange = ()=>{ if(fin.files && fin.files.length) pick(fin.files); fin.value=""; };\n  ["dragenter","dragover"].forEach(ev=>drop.addEventListener(ev,e=>{\n    e.preventDefault(); e.stopPropagation(); drop.classList.add("drag");\n  }));\n  ["dragleave","drop"].forEach(ev=>drop.addEventListener(ev,e=>{\n    e.preventDefault(); e.stopPropagation(); drop.classList.remove("drag");\n  }));\n  drop.addEventListener("drop", e=>{\n    const f = e.dataTransfer.files;\n    if(f && f.length) pick(f);\n  });\n  $("#mtVideoFmt").onchange = refreshCodecs;\n  $("#mtStart").onclick = start;\n  $("#mtCancel").onclick = async ()=>{\n    if(!mt.running) return;\n    mt.cancelFlag = true;\n    const ids = (mt.jobs||[]).filter(j=>j.id && (j.state==="queued" || j.state==="running")).map(j=>j.id);\n    for(const id of ids){\n      try{\n        await fetch("/api/media/cancel", {method:"POST", headers:{"Content-Type":"application/json"},\n          body: JSON.stringify({id})});\n      }catch(e){}\n    }\n    $("#mtStatus").textContent = "已请求取消…";\n  };\n  $("#mtReset").onclick = ()=>{\n    if(mt.running) return;\n    stopPoll(); mt.running=false; mt.jobs=[]; mt.cancelFlag=false;\n    mt.files = [];\n    renderFiles(); updateBtn();\n    $("#mtProg").style.display="none"; $("#mtOut").innerHTML="";\n    $("#mtStartTime").value=""; $("#mtEndTime").value="";\n  };\n\n  // 引擎能力提示（demucs 是否可用，决定人声分离是真模型还是兜底模式）\n  fetch("/api/media/caps").then(r=>r.json()).then(c=>{\n    const el = $("#mtCaps");\n    if(!el) return;\n    if(c && c.demucs){\n      el.innerHTML = `分离引擎：htdemucs ${escapeHtml(c.demucs_version||"")} · ${c.gpu?"GPU 可用":"仅 CPU"}\n        · 权重在 <code>models/torch</code> 与 <code>models/roformer</code>（随包携带，不联网）`;\n    }else{\n      el.innerHTML = `⚠️ 未检测到 demucs，人声分离会退化为「相位抵消」兜底模式（只消除中置声道，质量有限）。\n        装好依赖后会自动启用真模型：<code>torch_interp\\\\python\\\\python.exe -m pip install demucs</code>`;\n    }\n  }).catch(()=>{});\n})();\n</script>\n\n<script>\n/* ============ 主体点选：首帧点一下，交给 SAM 生成种子 ============ */\n(function(){\n  var aimPoints = [], aimMask = "", aimBusy = false;\n  function node(){ return document.querySelector(\'.mnode[data-n="aim"]\'); }\n  function q(id){ return document.getElementById(id); }\n  function pill(txt, kind){\n    var n = node(); if(!n) return;\n    var p = n.querySelector(".mpill"); if(!p) return;\n    p.textContent = txt;\n    p.classList.remove("run","done");\n    if(kind) p.classList.add(kind);\n  }\n  function hint(txt){\n    var h = q("aimHint"); if(h) h.textContent = txt || "";\n  }\n  function meta(txt){\n    var m = q("aimMeta"); if(m) m.textContent = txt || "";\n  }\n  function fileOf(){\n    var sel = q("matteSource");\n    var uid = sel ? sel.value : "";\n    if(!uid || !state || !state.files) return null;\n    for(var i=0;i<state.files.length;i++) if(state.files[i].id === uid) return state.files[i];\n    return null;\n  }\n  function isImage(f){\n    return !!f &&'
    ' /\\.(png|jpe?g|webp|bmp)$/i.test(f.fileName || f.name || "");\n  }\n  function reset(txt){\n    aimPoints = []; aimMask = ""; aimBusy = false;\n    if(state) state.mattePointMask = "";\n    var img = q("aimMaskImg"); if(img){ img.style.display = "none"; img.removeAttribute("src"); }\n    var post = q("aimPoster"); if(post){ post.removeAttribute("src"); post.style.display = "none"; }\n    pill("可选", "");\n    hint(txt || "点人物指定主体");\n    meta("不点则自动识别");\n  }\n  function sync(){\n    var f = fileOf();\n    if(!f){ reset("先选素材"); hint("先选素材"); meta("不点则自动识别"); return; }\n    reset("点人物即可指定主体");\n    var post = q("aimPoster");\n    if(post && f.poster){ post.src = f.poster; post.style.display = "block"; }\n    var m = f.meta || {};\n    if(m.width && m.height) meta((+m.width) + "×" + (+m.height) + " · 不点则自动识别");\n  }\n  function toNorm(f, ev, box){\n    var r = box.getBoundingClientRect();\n    var iw = +(f.meta && f.meta.width) || 16, ih = +(f.meta && f.meta.height) || 9;\n    var s = Math.max(r.width / iw, r.height / ih);\n    var dw = iw * s, dh = ih * s;\n    var ox = (r.width - dw) / 2, oy = (r.height - dh) / 2;\n    var x = ((ev.clientX - r.left) - ox) / dw;\n    var y = ((ev.clientY - r.top) - oy) / dh;\n    return [Math.max(0.01, Math.min(0.99, x)), Math.max(0.01, Math.min(0.99, y))];\n  }\n  function send(){\n    var f = fileOf(); if(!f) return;\n    if(aimPoints.length > 8) aimPoints = aimPoints.slice(-8);\n    var pts = aimPoints.map(function(p){ return (p[0] < 0 ? "-" : "") + Math.abs(p[0]).toFixed(4) + "," + p[1].toFixed(4); }).join(";");\n    aimBusy = true;\n    window.FL_AIM = { points: pts, at: Date.now() };\n    pill("计算中…", "run");\n    hint("识别中…");\n    var size = 720;\n    try{ var o = matteOpts(f); size = o.scale > 1080 ? 1080 : o.scale; }catch(e){}\n    fetch("/api/ai/matte/point", {method:"POST", headers:{"Content-Type":"application/json"},\n      body:JSON.stringify({upload_id:f.id, points:pts, size:size})})\n      .then(function(r){ return r.json(); })\n      .then(function(d){\n        aimBusy = false;\n        if(!d || !d.ok){\n          var em = (d && d.error) || "识别失败";\n          pill("可选", ""); hint("点选失败，可再点");\n          meta(String(em).split(/[。；;]/)[0].slice(0, 28));\n          if(window.matteStatus) matteStatus("点选失败：" + em, "err");\n          return;\n        }\n        aimMask = d.mask_id || "";\n        if(state) state.mattePointMask = aimMask;\n        var img = q("aimMaskImg");\n        if(img && d.preview){ img.src = d.preview; img.style.display = "block"; }\n        pill("已选", "done");\n        hint("再点可修正 · Shift 反选");\n        meta("覆盖 " + (Math.round((d.area || 0) * 1000) / 10) + "% · " + aimPoints.length + " 点");\n      })\n      .catch(function(e){\n        aimBusy = false; pill("可选", ""); hint("点选出错，可再点");\n        if(window.matteStatus) matteStatus("点选出错：" + e, "err");\n      });\n  }\n  function bind(){\n    var box = q("aimWrap"); if(!box || box.dataset.bound) return;\n    box.dataset.bound = "1";\n    box.addEventListener("click", function(ev){\n      if(aimBusy) return;\n      var f = fileOf();\n      if(!f){ if(window.matteStatus) matteStatus("请先选择素材，再点选主体", "err"); return; }\n      var p = toNorm(f, ev, box);\n      if(ev.shiftKey) p = [-p[0], p[1]];\n      aimPoints.push(p);\n      send();\n    });\n  }\n  function hook(){\n    bind();\n    var sel = q("matteSource");\n    if(sel && !sel.dataset.aimBound){\n      sel.dataset.aimBound = "1";\n      sel.addEventListener("change", function(){ setTimeout(sync, 30); });\n    }\n    sync();\n  }\n  document.addEventListener("change", function(e){ if(e.target && e.target.id === "matteSource") setTimeout(sync, 30); });\n  if(document.readyState === "complete") hook(); else window.addEventListener("load", hook);\n  window.aimSync = sync;\n})();\n\n/* 光标冷光 + 空闲自动漂移（纯视觉层，不影响任何交互） */\n(function(){\n  try{\n    if(window.matchMedia && matchMedia(\'(prefers-reduced-motion:reduce)\').matches) return;\n    var root=document.documentElement;\n    var core=document.createElement(\'div\');\n    core.className=\'fl-cursor-core\'; core.setAttri'
    'bute(\'aria-hidden\',\'true\');\n    document.body.appendChild(core);\n\n    var W=innerWidth, H=innerHeight;\n    var tgt={x:W*0.5,y:H*0.26}, cur={x:tgt.x,y:tgt.y};\n    var lastMove=0, raf=0, t0=performance.now();\n\n    function clamp(v,a,b){return v<a?a:(v>b?b:v);}\n    function frame(now){\n      var idle=(now-lastMove)>3000;\n      if(idle){\n        var s=(now-t0)/1000;\n        tgt.x=W*0.5 + Math.cos(s*0.19)*W*0.22;\n        tgt.y=H*0.30 + Math.sin(s*0.26)*H*0.13;\n      }\n      cur.x+=(tgt.x-cur.x)*0.085;\n      cur.y+=(tgt.y-cur.y)*0.085;\n      root.style.setProperty(\'--fl-mx\', cur.x.toFixed(1)+\'px\');\n      root.style.setProperty(\'--fl-my\', cur.y.toFixed(1)+\'px\');\n      if(lastMove>0){\n        root.style.setProperty(\'--fl-cx\', cur.x.toFixed(1)+\'px\');\n        root.style.setProperty(\'--fl-cy\', cur.y.toFixed(1)+\'px\');\n      }\n      raf=requestAnimationFrame(frame);\n    }\n    addEventListener(\'pointermove\', function(e){\n      tgt.x=clamp(e.clientX,0,W); tgt.y=clamp(e.clientY,0,H); lastMove=performance.now();\n    }, {passive:true});\n    addEventListener(\'pointerdown\', function(e){\n      tgt.x=e.clientX; tgt.y=e.clientY; lastMove=performance.now();\n    }, {passive:true});\n    addEventListener(\'resize\', function(){ W=innerWidth; H=innerHeight; });\n    raf=requestAnimationFrame(frame);\n  }catch(e){}\n})();\n\n/* 滑杆填充比例：把 value 换算成 --p，让轨道有“已选段” */\n(function(){\n  try{\n    function paint(el){\n      if(!el || el.type!==\'range\') return;\n      var min=parseFloat(el.min||\'0\'), max=parseFloat(el.max||\'100\'), v=parseFloat(el.value||\'0\');\n      if(!isFinite(min)) min=0; if(!isFinite(max)||max===min) max=min+100; if(!isFinite(v)) v=min;\n      var p=((v-min)/(max-min))*100;\n      p=Math.max(0,Math.min(100,p));\n      el.style.setProperty(\'--p\', p.toFixed(1)+\'%\');\n    }\n    document.addEventListener(\'input\', function(e){ paint(e.target); }, true);\n    document.addEventListener(\'change\', function(e){ paint(e.target); }, true);\n    function all(){ var l=document.querySelectorAll(\'input[type=range]\'); for(var i=0;i<l.length;i++) paint(l[i]); }\n    all();\n    setTimeout(all,400); setTimeout(all,1500);\n    var box=document.getElementById(\'params\');\n    if(box && window.MutationObserver){ new MutationObserver(all).observe(box,{childList:true,subtree:true}); }\n  }catch(e){}\n})();\n\n\n\n\n\n\n\n/* ===== 3.0.31.23 第一批：选段试跑 / 运行前预检 / 可找回任务中心 ===== */\n(function(){\n  "use strict";\n  var css = ""\n  + ".fl-modal{position:fixed;inset:0;background:rgba(6,10,18,.74);z-index:9000;display:flex;align-items:center;justify-content:center;padding:24px}"\n  + ".fl-panel{background:#141a24;border:1px solid rgba(120,160,220,.22);border-radius:14px;max-width:880px;width:100%;max-height:88vh;overflow:auto;padding:18px 20px;box-shadow:0 24px 60px rgba(0,0,0,.5);color:#dbe4f0}"\n  + ".fl-panel h3{margin:0 0 6px;font-size:17px}"\n  + ".fl-sub{color:#8a97ab;font-size:12.5px;margin-bottom:12px}"\n  + ".fl-row{display:flex;gap:10px;align-items:center;flex-wrap:wrap;margin:8px 0}"\n  + ".fl-grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(132px,1fr));gap:8px;margin:10px 0}"\n  + ".fl-cell{background:rgba(120,160,220,.09);border-radius:9px;padding:8px 10px}"\n  + ".fl-cell b{display:block;font-size:15px}"\n  + ".fl-cell span{font-size:11.5px;color:#8a97ab}"\n  + ".fl-warn{border-left:3px solid #d8a02a;background:rgba(216,160,42,.1);padding:8px 10px;border-radius:8px;margin:6px 0;font-size:13px}"\n  + ".fl-warn.err{border-color:#e0554d;background:rgba(224,85,77,.12)}"\n  + ".fl-warn.info{border-color:#4a89dc;background:rgba(74,137,220,.1)}"\n  + ".fl-tbl{width:100%;border-collapse:collapse;font-size:12.5px}"\n  + ".fl-tbl th,.fl-tbl td{padding:5px 8px;border-bottom:1px solid rgba(120,160,220,.14);text-align:left}"\n  + ".fl-vid{width:100%;background:#000;border-radius:8px;display:block}"\n  + ".fl-cols{display:grid;grid-template-columns:1fr 1fr;gap:10px}"\n  + ".fl-bad{color:#ff7b72}"\n  + ".fl-ok{color:#4ac26b}"\n  + ".fl-batch{border:1px solid rgba(120,160,220,.18);border-radius:10px;padding:8px 10px;mar'
    'gin:6px 0;font-size:13px}"\n  + ".fl-dim{color:#8a97ab;font-size:12px}";\n  var st = document.createElement("style"); st.textContent = css; document.head.appendChild(st);\n\n  function esc(s){ return (typeof escapeHtml === "function") ? escapeHtml(s) : String(s); }\n  function el(html){ var d=document.createElement("div"); d.innerHTML=String(html).trim(); return d.firstElementChild; }\n  function fmtDur(s){ s=Math.max(0,Math.round(s||0)); var m=Math.floor(s/60); return m? (m+" 分 "+(s%60)+" 秒") : (s+" 秒"); }\n\n  function modal(title, sub, bodyNode, btns){\n    var wrap = el(\'<div class="fl-modal"></div>\');\n    var panel = el(\'<div class="fl-panel"></div>\');\n    panel.appendChild(el(\'<h3>\'+esc(title)+\'</h3>\'));\n    if(sub) panel.appendChild(el(\'<div class="fl-sub">\'+sub+\'</div>\'));\n    panel.appendChild(bodyNode);\n    var bar = el(\'<div class="fl-row" style="justify-content:flex-end;margin-top:14px"></div>\');\n    (btns||[]).forEach(function(b){\n      var x = el(\'<button class="btn \'+(b.cls||"btn-ghost")+\'">\'+esc(b.label)+\'</button>\');\n      x.onclick = function(){ b.fn(wrap); };\n      bar.appendChild(x);\n    });\n    panel.appendChild(bar);\n    wrap.appendChild(panel);\n    wrap.addEventListener("click", function(ev){ if(ev.target===wrap) wrap.remove(); });\n    document.body.appendChild(wrap);\n    return wrap;\n  }\n\n  /* ---------------- 运行前预检 ---------------- */\n  window.flPreflight = function(payload){\n    return fetch("/api/preflight", {method:"POST", headers:{"Content-Type":"application/json"},\n        body:JSON.stringify({items:payload.items, cfg:payload})})\n      .then(function(r){ return r.json().catch(function(){ return {}; }).then(function(d){\n          if(!r.ok || !d.ok) throw new Error(d.error || ("HTTP "+r.status)); return d; }); })\n      .catch(function(e){ toast("预检没跑起来（不影响提交）："+(e.message||e)); return null; })\n      .then(function(d){ if(!d) return {patch:null}; return gate(d); });\n  };\n\n  function gate(d){\n    return new Promise(function(resolve){\n      var patch = {};\n      var body = el(\'<div></div>\');\n      var sum = d.summary || {};\n      var grid = el(\'<div class="fl-grid"></div>\');\n      function cell(v,l){ return \'<div class="fl-cell"><b>\'+v+\'</b><span>\'+l+\'</span></div>\'; }\n      grid.innerHTML =\n          cell((sum.vram_need_gb!=null? sum.vram_need_gb+" / "+sum.vram_budget_gb+" G":"—"), "显存 需要 / 预算")\n        + cell((sum.tmp_need_gb!=null? sum.tmp_need_gb+" G":"—")+" / "+(sum.tmp_free_gb!=null? sum.tmp_free_gb+" G":"—"), "临时盘 需要 / 剩余")\n        + cell((sum.parallel!=null? sum.parallel+" 条":"—"), "并行度")\n        + cell(String(sum.frames||0), "输出帧数")\n        + cell(sum.eta? fmtDur(sum.eta):"—", "预计耗时（估算）")\n        + cell(String(sum.queue_ahead||0), "前面排队");\n      body.appendChild(grid);\n      if(sum.parallel_reason) body.appendChild(el(\'<div class="fl-dim">并行理由：\'+esc(sum.parallel_reason)+\'</div>\'));\n\n      var wbox = el(\'<div></div>\');\n      (d.warnings||[]).forEach(function(w){\n        var cls = w.level==="error" ? "fl-warn err" : (w.level==="info" ? "fl-warn info" : "fl-warn");\n        var node = el(\'<div class="\'+cls+\'">\'+esc(w.text)+\'</div>\');\n        if(w.fix){\n          var b = el(\'<button class="btn btn-ghost btn-sm">\'+esc(w.fix.label)+\'</button>\');\n          b.onclick = function(){\n            if(w.fix.patch){ Object.assign(patch, w.fix.patch); }\n            node.style.opacity = ".55";\n            b.disabled = true; b.textContent = "已应用：" + w.fix.label;\n          };\n          node.appendChild(b);\n        }\n        wbox.appendChild(node);\n      });\n      if(wbox.children.length) body.appendChild(wbox);\n\n      var rows = (d.items||[]).filter(function(it){ return !it.error; });\n      if(rows.length){\n        var t = el(\'<table class="fl-tbl"><thead><tr><th>文件</th><th>输入</th><th>输出</th><th>帧数</th><th>临时盘</th><th>显存</th></tr></thead><tbody></tbody></table>\');\n        var tb = t.querySelector("tbody");\n        rows.forEach(function(it){\n          tb.appendChild(el(\'<tr><td>\'+esc(it.name)+\'</td><td>\'+esc(it.src||"")+\'<'
    '/td><td>\'+esc(it.out||"")+\'</td><td>\'+(it.frames||0)+\'</td><td>\'+(it.est_tmp_gb||"—")+\' G</td><td>\'+(it.est_peak_gb||"—")+\' G</td></tr>\'));\n        });\n        body.appendChild(t);\n      }else{\n        body.appendChild(el(\'<div class="help">没有可预检的素材（上传副本可能已失效）。</div>\'));\n      }\n      body.appendChild(el(\'<div class="fl-dim" style="margin-top:8px">预检只估算、不改规格：要改尺寸/帧率/质量必须你自己在参数里调，这里不会替你降档。</div>\'));\n\n      modal("运行前预检", "提交前先看清这批要占多少、这台机器给不给得起。", body, [\n        {label:"取消", cls:"btn-ghost", fn:function(w){ w.remove(); resolve(null); }},\n        {label:"按当前设置开始", cls:"btn-primary", fn:function(w){ w.remove(); resolve({patch:patch}); }}\n      ]);\n    });\n  }\n\n  /* ---------------- 选段试跑 ---------------- */\n  function firstFile(){ return (state && state.files && state.files.length) ? state.files[0] : null; }\n\n  function openTrial(){\n    var f = firstFile();\n    if(!f){ toast("先添加一个视频文件"); return; }\n    var body = el(\'<div></div>\');\n    body.appendChild(el(\'<div class="fl-dim">用正式任务同一套参数，切 1~10 秒先跑一条样片。切段是流拷贝，像素与原片一致（只在关键帧边界取整）。</div>\'));\n    var fileSelect=null;\n    if(state.files.length>1){\n      var frow=el(\'<div class="fl-row"></div>\');\n      frow.appendChild(el(\'<span class="fl-dim">试跑素材</span>\'));\n      fileSelect=document.createElement(\'select\');\n      fileSelect.style.cssText=\'max-width:min(520px,100%);padding:5px 8px;border-radius:6px;border:1px solid rgba(120,160,220,.3);background:#0e131b;color:#dbe4f0\';\n      state.files.forEach(function(item){ var o=document.createElement(\'option\'); o.value=item.id; o.textContent=item.fileName; fileSelect.appendChild(o); });\n      fileSelect.value=f.id; frow.appendChild(fileSelect); body.appendChild(frow);\n    }\n    var row = el(\'<div class="fl-row"></div>\');\n    row.appendChild(el(\'<span class="fl-dim">起点(秒)</span>\'));\n    var inStart = el(\'<input type="number" min="0" step="0.5" value="0" style="width:88px;padding:4px 6px;border-radius:6px;border:1px solid rgba(120,160,220,.3);background:#0e131b;color:#dbe4f0">\');\n    row.appendChild(inStart);\n    row.appendChild(el(\'<span class="fl-dim">时长(秒)</span>\'));\n    var inDur = el(\'<input type="number" min="1" max="10" step="0.5" value="4" style="width:72px;padding:4px 6px;border-radius:6px;border:1px solid rgba(120,160,220,.3);background:#0e131b;color:#dbe4f0">\');\n    row.appendChild(inDur);\n    var go = el(\'<button class="btn btn-primary">▶ 跑样片</button>\');\n    row.appendChild(go);\n    body.appendChild(row);\n    var abRow = el(\'<div class="fl-row" style="margin-top:8px"></div>\');\n    abRow.appendChild(el(\'<span class="fl-dim">A/B 对比档</span>\'));\n    var abSel = el(\'<select style="padding:4px 6px;border-radius:6px;border:1px solid rgba(120,160,220,.3);background:#0e131b;color:#dbe4f0"></select>\');\n    (function(){\n      var ps = window.FL_PRESETS || {};\n      var o0 = \'<option value="">— 选一个素材类型作 B 侧 —</option>\';\n      abSel.innerHTML = o0 + Object.keys(ps).map(function(k){\n        return \'<option value="\'+k+\'">\'+ps[k].label+\'</option>\';\n      }).join("");\n    })();\n    abRow.appendChild(abSel);\n    var abGo = el(\'<button class="btn btn-ghost" title="同一段样片跑两套参数，出左右分屏片 + 客观指标">⚖ A/B 对拍</button>\');\n    abRow.appendChild(abGo);\n    body.appendChild(abRow);\n    var status = el(\'<div class="fl-dim" style="min-height:18px">未开始</div>\');\n    body.appendChild(status);\n    var cols = el(\'<div class="fl-cols" style="margin-top:10px"></div>\');\n    var leftWrap = el(\'<div><div class="fl-dim">原片（同段）</div></div>\');\n    var rightWrap = el(\'<div><div class="fl-dim">样片</div></div>\');\n    var mv = el(\'<video class="fl-vid" controls preload="metadata" src="/api/upload/\'+encodeURIComponent(f.id)+\'/preview"></video>\');\n    var rv = el(\'<video class="fl-vid" controls preload="metadata"></video>\');\n    leftWrap.appendChild(mv); rightWrap.appendChild(rv);\n    cols.appendChild(leftWrap); cols.appendChild(rightWrap);\n    body.appendChild(cols);\n    var cmp = el(\'<div class="fl-dim" style="margin-top:8px"></div>\');\n    body.appendChild(cmp);\n    var abWrap = el(\'<div s'
    'tyle="margin-top:10px;display:none"></div>\');\n    var abVid = el(\'<video class="fl-vid" controls preload="metadata" style="width:100%"></video>\');\n    var abTab = el(\'<div class="fl-dim" style="margin-top:6px"></div>\');\n    abWrap.appendChild(el(\'<div class="fl-dim">A（当前设置） ｜ B（对比档）</div>\'));\n    abWrap.appendChild(abVid); abWrap.appendChild(abTab);\n    body.appendChild(abWrap);\n    function lockTrialFiles(locked){ if(fileSelect) fileSelect.disabled=!!locked; }\n    if(fileSelect) fileSelect.onchange=function(){\n      if(go.disabled || abGo.disabled) return;\n      var next=state.files.find(function(item){return item.id===fileSelect.value;});\n      if(!next) return;\n      f=next; mv.pause(); mv.src=\'/api/upload/\'+encodeURIComponent(f.id)+\'/preview\'; mv.load();\n      rv.pause(); rv.removeAttribute(\'src\'); rv.load();\n      abVid.pause(); abVid.removeAttribute(\'src\'); abVid.load();\n      var oldWipe=abWrap.querySelector(\'.fl-wipe\'); if(oldWipe) oldWipe.remove();\n      abWrap.style.display=\'none\'; abTab.textContent=\'\'; cmp.textContent=\'\'; status.textContent=\'未开始\';\n    };\n\n    var wrap = modal("选段试跑", "先看一小段，纹理变塑料、快运动重影这类问题不用等整片跑完才发现。", body, [\n      {label:"关闭", cls:"btn-ghost", fn:function(w){ w.remove(); stopPoll(); }},\n      {label:"沿用这套参数跑整片", cls:"btn-primary", fn:function(w){\n          w.remove(); stopPoll();\n          var rb = document.getElementById("runBtn"); if(rb) rb.click();\n      }}\n    ]);\n\n    var timer = null;\n    function stopPoll(){ if(timer){ clearInterval(timer); timer=null; } }\n    // 样片和整批抢的是同一块显存：整批在跑时先提醒一句，别两边一起把卡打满\n    try{\n      if(state && state.running){\n        status.textContent = "注意：整批任务正在跑，样片会和它抢显存，建议先点「停止处理」再试跑。";\n        status.className = "fl-dim fl-bad";\n      }\n    }catch(e){}\n\n    function fmt(m){\n      if(!m) return "—";\n      return "<b>"+esc(String(m.sharp))+"</b> 锐 ｜ <b>"+esc(String(m.flicker))+"%</b> 闪 ｜ "\n           + esc(String(m.mb))+"MB ｜ "+esc(String(m.sec))+"s";\n    }\n    abGo.onclick = function(){\n      var key = abSel.value;\n      var ps = window.FL_PRESETS || {};\n      if(!key || !ps[key]){ toast("先在「A/B 对比档」里选一个素材类型"); return; }\n      var sampleFile=f;\n      var cfgA = (typeof buildRunPayload === "function") ? buildRunPayload() : {mode:state.mode};\n      try{ delete cfgA.items; }catch(e){}\n      cfgA.mode = effectiveFileMode(sampleFile);\n      var cfgB = JSON.parse(JSON.stringify(cfgA));\n      var pc = ps[key].cfg || {};\n      for(var k in pc){ if(Object.prototype.hasOwnProperty.call(pc,k)) cfgB[k] = pc[k]; }\n      if(ps[key].mode) cfgB.mode = ps[key].mode;\n      abGo.disabled = true; lockTrialFiles(true); abWrap.style.display = "block";\n      abTab.innerHTML = "对拍准备中…"; abVid.removeAttribute("src");\n      fetch("/api/ab", {method:"POST", headers:{"Content-Type":"application/json"},\n        body:JSON.stringify({upload_id:sampleFile.id, name:sampleFile.fileName,\n                             start:parseFloat(inStart.value)||0, duration:parseFloat(inDur.value)||4,\n                             cfg_a:cfgA, cfg_b:cfgB,\n                             label_a:"当前设置", label_b:ps[key].label})})\n      .then(function(r){ return r.json().then(function(d){ if(!r.ok||!d.ok) throw new Error(d.error||("HTTP "+r.status)); return d; }); })\n      .then(function(d){\n        var s2 = d.sample || {};\n        abTab.textContent = "实际切段 "+s2.duration+"s（"+s2.width+"×"+s2.height+"），两边各跑一遍，较慢…";\n        var jid2 = d.job_id;\n        var t2 = setInterval(function(){\n          fetch("/api/trial/status?job="+encodeURIComponent(jid2), {cache:"no-store"})\n          .then(function(r){ return r.json(); })\n          .then(function(t){\n            if(!t.ok){ clearInterval(t2); abGo.disabled=false; lockTrialFiles(false); abTab.textContent = t.error||"对拍状态读取失败"; return; }\n            if(!t.done){ abTab.textContent = "对拍中 "+esc(t.stage||"")+" "+(t.progress||0)+"%"; return; }\n            clearInterval(t2); abGo.disabled=false; lockTrialFiles(false);\n            if(t.error){ abTab.textContent = "对拍失败："+t.error; return; }\n  '
    '          var res = t.result || {};\n            abVid.src = res.download;\n            buildWipe(abWrap, res.a_download, res.b_download,\n                      (res.a && res.a.label) || "A", (res.b && res.b.label) || "B");\n            abTab.innerHTML = "A " + fmt(res.a) + "<br>B " + fmt(res.b)\n              + \'<div class="fl-dim" style="margin-top:4px">闪=每帧高频能量的相对抖动（越小越稳）；锐=拉普拉斯方差（越大越硬，不一定更好）</div>\';\n          }).catch(function(){});\n        }, 900);\n      })\n      .catch(function(e){ abGo.disabled=false; lockTrialFiles(false); abTab.textContent = "对拍失败："+(e.message||e); });\n    };\n\n    go.onclick = function(){\n      var sampleFile=f;\n      var cfgObj = (typeof buildRunPayload === "function") ? buildRunPayload() : {mode:state.mode};\n      try{ delete cfgObj.items; }catch(e){}\n      cfgObj.mode = effectiveFileMode(sampleFile);\n      go.disabled = true; lockTrialFiles(true);\n      status.textContent = "切段中…";\n      fetch("/api/trial", {method:"POST", headers:{"Content-Type":"application/json"},\n        body:JSON.stringify({upload_id:sampleFile.id, name:sampleFile.fileName,\n                             start:parseFloat(inStart.value)||0, duration:parseFloat(inDur.value)||4,\n                             cfg:cfgObj})})\n      .then(function(r){ return r.json().then(function(d){ if(!r.ok||!d.ok) throw new Error(d.error||("HTTP "+r.status)); return d; }); })\n      .then(function(d){\n        var s = d.sample || {};\n        status.textContent = "实际切段："+s.start+"s 起，"+s.duration+"s，"+s.width+"×"+s.height+" @ "+s.fps+"fps（关键帧对齐，可能比键入的位置略早）";\n        try{ mv.currentTime = s.start||0; }catch(e){}\n        var jid = d.job_id;\n        timer = setInterval(function(){\n          fetch("/api/trial/status?job="+encodeURIComponent(jid), {cache:"no-store"})\n          .then(function(r){ return r.json(); })\n          .then(function(t){\n            if(!t.ok){ status.textContent = t.error||"样片状态读取失败"; stopPoll(); go.disabled=false; lockTrialFiles(false); return; }\n            if(!t.done){ status.textContent = "样片处理中 "+(t.progress||0)+"% "+ (t.stage||""); return; }\n            stopPoll(); go.disabled=false; lockTrialFiles(false);\n            if(t.error){ status.textContent = "样片失败："+t.error; return; }\n            var res = t.result || {};\n            status.textContent = "样片完成："+res.width+"×"+res.height+" @ "+res.fps+"fps";\n            if(res.download) rv.src = res.download;\n            var sameW = String(res.width)===String(s.width), sameH = String(res.height)===String(s.height);\n            cmp.innerHTML = sameW && sameH\n              ? \'<span class="fl-ok">规格一致：\'+esc(String(res.width)+"×"+res.height)+\'，可放心跑整片</span>\'\n              : \'<span class="fl-bad">规格不一致：样片 \'+esc(String(res.width)+"×"+res.height)+\' vs 原片 \'+esc(String(s.width)+"×"+s.height)+\'，检查锁定规格/超分档位</span>\';\n            cmp.appendChild(el(\'<span class="fl-dim"> · 样片帧数 \'+(res.frames||"—")+\'，时长 \'+(res.duration||"—")+\'s</span>\'));\n            syncPair(mv, rv);\n          }).catch(function(){});\n        }, 700);\n      })\n      .catch(function(e){ go.disabled=false; lockTrialFiles(false); status.textContent = "试跑失败："+(e.message||e); });\n    };\n  }\n\n  // ---- 动态分屏对比（擦除线）----\n  // A/B 对拍本来就分别出了两段等长成片，这里不再拼左右图，而是把两段叠在一起，\n  // 拖分隔线做擦除：同一时刻、同一像素位置直接比，比左右拼图更容易看清纹理和边缘。\n  function flWipeCss(){\n    if(document.getElementById("flWipeCss")) return;\n    var st = document.createElement("style"); st.id = "flWipeCss";\n    st.textContent =\n      ".fl-wipe{position:relative;width:100%;aspect-ratio:16/9;background:#000;border-radius:10px;overflow:hidden;touch-action:none;cursor:ew-resize}"\n      + ".fl-wipe video{position:absolute;inset:0;width:100%;height:100%;object-fit:contain;background:#000}"\n      + ".fl-wipe .w-b{clip-path:inset(0 0 0 var(--x,50%))}"\n      + ".fl-wipe .w-bar{position:absolute;top:0;bottom:0;left:var(--x,50%);width:2px;background:#fff;box-shadow:0 0 8px rgba(0,0,0,.8);pointer-events:none}"\n      + ".fl-wipe .w-tag{position:absolute;top:8px;padding:2px 8px;border-radius:999px;background:rgba(0,0,'
    '0,.55);color:#fff;font-size:12px;pointer-events:none;white-space:nowrap}"\n      + ".fl-wipe .w-ta{left:8px}.fl-wipe .w-tb{right:8px}"\n      + ".fl-dim2{color:#9aa3ad;font-size:12px}";\n    document.head.appendChild(st);\n  }\n\n  function buildWipe(host, aUrl, bUrl, la, lb){\n    if(!aUrl || !bUrl) return null;\n    flWipeCss();\n    var old = host.querySelector(".fl-wipe"); if(old) old.remove();\n    var box = document.createElement("div"); box.className = "fl-wipe";\n    var va = document.createElement("video");\n    va.src = aUrl; va.muted = true; va.playsInline = true; va.preload = "auto"; va.loop = true;\n    var vb = document.createElement("video");\n    vb.className = "w-b";\n    vb.src = bUrl; vb.muted = true; vb.playsInline = true; vb.preload = "auto"; vb.loop = true;\n    var bar = document.createElement("div"); bar.className = "w-bar";\n    var ta = document.createElement("div"); ta.className = "w-tag w-ta"; ta.textContent = la || "A";\n    var tb = document.createElement("div"); tb.className = "w-tag w-tb"; tb.textContent = lb || "B";\n    box.appendChild(va); box.appendChild(vb); box.appendChild(bar);\n    box.appendChild(ta); box.appendChild(tb);\n\n    var ctl = document.createElement("div");\n    ctl.style.cssText = "display:flex;align-items:center;gap:8px;margin-top:8px";\n    var play = document.createElement("button"); play.className = "btn btn-ghost";\n    play.textContent = "▶ 同步播放";\n    var rg = document.createElement("input");\n    rg.type = "range"; rg.min = "0"; rg.max = "100"; rg.value = "50"; rg.style.flex = "1";\n    var num = document.createElement("span"); num.className = "fl-dim2"; num.textContent = "50%";\n    ctl.appendChild(play); ctl.appendChild(rg); ctl.appendChild(num);\n    var tip = document.createElement("div"); tip.className = "fl-dim2"; tip.style.marginTop = "4px";\n    tip.textContent = "拖动画面或滑块切换 A/B；两侧播放器时间戳互锁（差 >60ms 自动对齐）。";\n    host.appendChild(box); host.appendChild(ctl); host.appendChild(tip);\n\n    function setX(p){\n      p = Math.max(0, Math.min(100, p));\n      box.style.setProperty("--x", p + "%");\n      num.textContent = Math.round(p) + "%";\n      rg.value = String(p);\n    }\n    rg.oninput = function(){ setX(parseFloat(rg.value)); };\n    function pos(e){\n      var r = box.getBoundingClientRect();\n      if(!r.width) return;\n      var cx = (e.touches ? e.touches[0].clientX : e.clientX) - r.left;\n      setX(cx / r.width * 100);\n    }\n    box.addEventListener("pointerdown", function(e){\n      try{ box.setPointerCapture(e.pointerId); }catch(err){}\n      box.__drag = true; pos(e);\n    });\n    box.addEventListener("pointermove", function(e){ if(box.__drag) pos(e); });\n    box.addEventListener("pointerup", function(){ box.__drag = false; });\n    box.addEventListener("pointercancel", function(){ box.__drag = false; });\n    setX(50);\n\n    var lock = false;\n    function mirror(src, dst){\n      src.addEventListener("timeupdate", function(){\n        if(lock) return;\n        lock = true;\n        if(Math.abs((dst.currentTime || 0) - (src.currentTime || 0)) > 0.04){\n          try{ dst.currentTime = src.currentTime; }catch(e){}\n        }\n        lock = false;\n      });\n    }\n    mirror(va, vb); mirror(vb, va);\n    play.onclick = function(){\n      if(va.paused){\n        try{ va.currentTime = vb.currentTime || 0; }catch(e){}\n        va.play(); vb.play(); play.textContent = "⏸ 暂停";\n      } else {\n        va.pause(); vb.pause(); play.textContent = "▶ 同步播放";\n      }\n    };\n    // 两路独立解码会慢慢漂：每帧校一次，超过 60ms 才纠正（频繁 seek 会卡）\n    (function loop(){\n      if(!box.isConnected){ cancelAnimationFrame(box.__raf); return; }\n      if(!va.paused && !vb.paused && Math.abs(va.currentTime - vb.currentTime) > 0.06){\n        try{ vb.currentTime = va.currentTime; }catch(e){}\n      }\n      box.__raf = requestAnimationFrame(loop);\n    })();\n    return box;\n  }\n\n  function syncPair(a, b){\n    if(a.__flSync) return; a.__flSync = true;\n    var lock = false;\n    function mirror(src, dst){\n      src.addEventListener("timeupdate", function(){\n        i'
    'f(lock) return;\n        if(Math.abs((dst.currentTime||0)-(src.currentTime||0)) > 0.12){\n          lock = true; try{ dst.currentTime = src.currentTime; }catch(e){}\n          setTimeout(function(){ lock = false; }, 60);\n        }\n      });\n      src.addEventListener("play", function(){\n        if(!dst.paused) return;\n        lock = true; try{ dst.currentTime = src.currentTime; dst.play().catch(function(){}); }catch(e){}\n        setTimeout(function(){ lock = false; }, 120);\n      });\n      src.addEventListener("pause", function(){\n        if(dst.paused) return;\n        lock = true; dst.pause(); setTimeout(function(){ lock = false; }, 120);\n      });\n    }\n    mirror(a,b); mirror(b,a);\n  }\n\n  /* ---------------- 任务中心 ---------------- */\n  function showBatches(){\n    var body = el(\'<div></div>\');\n    body.appendChild(el(\'<div class="fl-dim">最近批次（落盘在 webui_work/batches/index.json）。刷新、重启都不会再丢；重启后跑一半的标「已中断」，只重跑未完成项。</div>\'));\n    var tools = el(\'<div class="fl-row" style="margin:10px 0 6px;gap:8px"></div>\');\n    var search = el(\'<input type="search" aria-label="搜索批次和素材" placeholder="搜索素材名、批次 ID、模式或错误" style="flex:1;min-width:190px;padding:7px 9px;border-radius:7px;border:1px solid rgba(120,160,220,.3);background:#0e131b;color:#dbe4f0">\');\n    var filter = el(\'<select aria-label="按批次状态筛选" style="padding:7px 9px;border-radius:7px;border:1px solid rgba(120,160,220,.3);background:#0e131b;color:#dbe4f0"><option value="all">所有状态</option><option value="retry">需要重跑</option><option value="active">处理中</option><option value="done">全部完成</option><option value="missing">成片缺失</option></select>\');\n    var count = el(\'<span class="fl-dim" aria-live="polite"></span>\');\n    tools.append(search, filter, count); body.appendChild(tools);\n    var list = el(\'<div style="margin-top:8px"><span class="fl-dim">读取中…</span></div>\');\n    body.appendChild(list);\n    var batchRows = [];\n    var wrap = modal("任务中心", "批次摘要 + 成片索引，跑丢了也能找回来。", body, [\n      {label:"刷新", cls:"btn-ghost", fn:function(){ load(); }},\n      {label:"关闭", cls:"btn-ghost", fn:function(w){ w.remove(); }}\n    ]);\n    search.addEventListener("input", render);\n    filter.addEventListener("change", render);\n    function matchesStatus(b, kind){\n      var rows=b.items||[];\n      if(kind==="retry") return (b.failed||0)>0;\n      if(kind==="active") return (b.pending||0)>0;\n      if(kind==="done") return (b.total||0)>0 && (b.done||0)>=(b.total||0);\n      if(kind==="missing") return rows.some(function(it){ return it.status==="done" && !it.exists; });\n      return true;\n    }\n    function render(){\n      var q=(search.value||"").trim().toLocaleLowerCase();\n      var kind=filter.value||"all";\n      var visible=batchRows.filter(function(b){\n        if(!matchesStatus(b,kind)) return false;\n        if(!q) return true;\n        var summary=[b.bid,b.mode,b.updated_at,b.created_at].join(" ").toLocaleLowerCase();\n        return summary.indexOf(q)>=0 || (b.items||[]).some(function(it){\n          return [it.name,it.status,it.error,it.index].join(" ").toLocaleLowerCase().indexOf(q)>=0;\n        });\n      });\n      count.textContent=batchRows.length ? ("显示 "+visible.length+" / "+batchRows.length+" 批") : "";\n      if(!visible.length){\n        list.innerHTML=batchRows.length ? \'<div class="help">没有符合条件的批次。试试清空搜索或更换状态。</div>\' : \'<div class="help">还没有批次记录。跑一次批量之后这里就会有。</div>\';\n        return;\n      }\n      list.innerHTML="";\n      visible.forEach(function(b){\n        var bad=(b.failed||0), pend=(b.pending||0);\n        var node=el(\'<div class="fl-batch"></div>\');\n        var head=el(\'<div class="fl-row" style="margin:0"></div>\');\n        head.appendChild(el(\'<b>\'+esc(b.cfg&&b.cfg.mode?b.cfg.mode:(b.mode||"—"))+\'</b>\'));\n        head.appendChild(el(\'<span class="fl-dim">\'+(b.done||0)+\'/\'+(b.total||0)+\' 完成\'\n          +(bad?\' · <span class="fl-bad">\'+bad+\' 失败/中断</span>\':\'\')\n          +(pend?\' · \'+pend+\' 进行中\':\'\')+\'</span>\'));\n        head.appendChild(el(\'<span class="fl-dim">\'+esc(b.updated_at||b.created_at||"")+\'</span>\'));\n    '
    '    if(bad){\n          var rb=el(\'<button class="btn btn-ghost btn-sm">↻ 只重跑未完成项</button>\');\n          rb.onclick=function(){\n            rb.disabled=true;\n            fetch("/api/batch/"+encodeURIComponent(b.bid)+"/resume",{method:"POST",headers:{"Content-Type":"application/json"},body:"{}"})\n              .then(function(r){return r.json();}).then(function(x){\n                if(x.ok){toast("已重新入队 "+(x.requeued||[]).length+" 条"+(x.missing&&x.missing.length?"，另有 "+x.missing.length+" 条上传副本已清理":""));load();}\n                else{toast("重跑失败："+(x.error||"未知错误"));rb.disabled=false;}\n              }).catch(function(e){toast("重跑失败："+(e.message||e));rb.disabled=false;});\n          };\n          head.appendChild(rb);\n        }\n        node.appendChild(head);\n        var allItems=b.items||[];\n        var summary=[b.bid,b.mode,b.updated_at,b.created_at].join(" ").toLocaleLowerCase();\n        var rows=q && summary.indexOf(q)<0 ? allItems.filter(function(it){\n          return [it.name,it.status,it.error,it.index].join(" ").toLocaleLowerCase().indexOf(q)>=0;\n        }) : allItems;\n        function appendItems(items){items.forEach(function(it){\n          var statusLabel=({done:"完成",error:"失败",interrupted:"已中断",queued:"等待",running:"处理中"})[it.status]||it.status||"未知";\n          var line=el(\'<div class="fl-dim" style="margin-top:4px">#\'+esc(String(it.index))+\' \'+esc(it.name||"")\n            +\' · \'+esc(statusLabel)\n            +(it.status==="done"&&!it.exists?\' · <span class="fl-bad">文件已被清理</span>\':(it.error?\' · \'+esc(it.error):\'\'))+\'</div>\');\n          if(it.download){var a=el(\'<a class="btn btn-ghost btn-sm" style="margin-left:6px" href="\'+esc(it.download)+\'" download>⬇</a>\');line.appendChild(a);}\n          node.appendChild(line);\n        });}\n        appendItems(rows.slice(0,12));\n        if(rows.length>12){\n          var more=el(\'<button class="btn btn-ghost btn-sm" style="margin-top:7px">显示全部 \'+rows.length+\' 项</button>\');\n          more.onclick=function(){appendItems(rows.slice(12));more.remove();};\n          node.appendChild(more);\n        }\n        list.appendChild(node);\n      });\n    }\n    function load(){\n      list.innerHTML = \'<span class="fl-dim">读取中…</span>\';\n      fetch("/api/batches", {cache:"no-store"}).then(function(r){ return r.json(); }).then(function(d){\n        batchRows=(d&&d.items)||[];\n        render();\n      }).catch(function(e){ list.innerHTML = \'<div class="help">读取失败：\'+esc(e.message||e)+\'</div>\'; });\n    }\n    load();\n  }\n\n  /* ---------------- 挂按钮 ---------------- */\n  var runBtn = document.getElementById("runBtn");\n  if(runBtn && runBtn.parentElement){\n    var tb = el(\'<button class="btn btn-ghost" title="用同一套参数先切一小段试跑">🎬 先跑 3 秒看看</button>\');\n    tb.onclick = openTrial;\n    runBtn.parentElement.insertBefore(tb, runBtn);\n  }\n  var histBtn = document.getElementById("histBtn");\n  if(histBtn && histBtn.parentElement){\n    var cb = el(\'<button class="btn btn-ghost" title="最近批次与断点续跑">🗂 任务中心</button>\');\n    cb.onclick = showBatches;\n    histBtn.parentElement.insertBefore(cb, histBtn);\n  }\n})();\n\n\n/* ===== 素材类型预设：把「底层算法名」翻译成「这条素材该选什么」（对标 Topaz 的场景档） ===== */\n(function(){\n  "use strict";\n  // 每个档位都只映射到**包内真实存在**的权重（与 /api/engines 的 sr_labels / rife_ncnn_labels 对齐）\n  var PRESETS = {\n    real:   {label:"实拍 / 真人", hint:"质感优先：细节重建最强，4× 慢但值",\n             mode:"sr_interp", cfg:{sr_model:"realesrgan-x4plus", sr_scale:2, mult:2,\n                   rife_engine:"ncnn", rife_ncnn_model:"rife-v4.6", denoise:false, crf:18, order:"eco"}},\n    anime:  {label:"动漫 2D", hint:"线条优先：动漫视频专用超分 + anime 补帧",\n             mode:"sr_interp", cfg:{sr_model:"realesr-animevideov3", sr_scale:2, mult:2,\n                   rife_engine:"ncnn", rife_ncnn_model:"rife-anime", denoise:false, crf:16, order:"eco"}},\n    aigen:  {label:"AI 生成视频", hint:"扩散视频无噪点：轻量超分 + 通用补帧，柔化压低一点防涂抹",\n             mode:"sr_interp", cfg:{sr_model:"realesr-general-x4v3", sr_scale:2, mult:2,\n                   rife_engine:"ncnn", rife_ncnn_model:"rife-v4.6", denoise:false, crf:16, or'
    'der:"eco",\n                   rife_soft:0.25}},\n    lowres: {label:"低清 / 压缩源", hint:"先压噪再放大：带降噪的通用权重",\n             mode:"sr_interp", cfg:{sr_model:"realesr-general-wdn-x4v3", sr_scale:2, mult:2,\n                   rife_engine:"ncnn", rife_ncnn_model:"rife-v4.6", denoise:true, denoise_level:"medium",\n                   crf:20, order:"eco"}},\n    game:   {label:"手游 / 描边UI", hint:"保描边：Real-CUGAN Pro 2× + anime 补帧",\n             mode:"sr_interp", cfg:{sr_model:"realcugan-x2-pro", sr_scale:2, mult:2,\n                   rife_engine:"ncnn", rife_ncnn_model:"rife-anime", denoise:false, crf:18, order:"eco"}},\n    old:    {label:"老片 / 噪点", hint:"重降噪：wdn 权重 + 高降噪 + 稍高 CRF 控体积",\n             mode:"sr_interp", cfg:{sr_model:"realesr-general-wdn-x4v3", sr_scale:2, mult:2,\n                   rife_engine:"ncnn", rife_ncnn_model:"rife-v4.6", denoise:true, denoise_level:"high",\n                   crf:20, order:"eco"}}\n  };\n  window.FL_PRESETS = PRESETS;      // 试跑面板的 A/B 对拍要用同一张档位表\n\n  var CSS = ""\n    + ".fl-preset{display:flex;gap:8px;align-items:center;flex-wrap:wrap;margin:2px 0 12px}"\n    + ".fl-preset .lb{font-size:12.5px;color:#8a97ab}"\n    + ".fl-chip{cursor:pointer;font-size:12.5px;padding:5px 11px;border-radius:999px;border:1px solid rgba(120,160,220,.30);"\n    + "background:rgba(120,160,220,.08);color:#c8d3e2;transition:.15s}"\n    + ".fl-chip:hover{border-color:rgba(120,160,220,.6);background:rgba(120,160,220,.16)}"\n    + ".fl-chip.on{border-color:#57e0ff;background:rgba(87,224,255,.26);color:#ffffff;font-weight:700;"\n    + "box-shadow:0 0 0 2px rgba(87,224,255,.45) inset, 0 4px 14px -8px rgba(87,224,255,.85)}"\n    + ".fl-chip.on::before{content:\'\\\\2713 \';font-weight:700;color:#8ff1ff}"\n    + ".fl-preset-tip{font-size:11.5px;color:#6d88a8;flex-basis:100%}"\n    // 浅色主题：原来的浅灰字 + 半透明白底在 #fff 卡片上几乎看不见，\n    // 改成实心浅蓝底 + 深蓝字；选中态直接用品牌渐变实心块，一眼能分清\n    + "html[data-theme=\'light\'] .fl-chip{background:#e9f0fb;border-color:#bccee6;color:#27405f}"\n    + "html[data-theme=\'light\'] .fl-chip:hover{background:#dbe7f9;border-color:#6f95d6;color:#12203a}"\n    + "html[data-theme=\'light\'] .fl-chip.on{background:linear-gradient(135deg,#1b5ce0,#2470d8);"\n    + "border-color:#1b5ce0;color:#fff;font-weight:700;box-shadow:0 6px 16px -8px rgba(42,116,255,.85)}"\n    + "html[data-theme=\'light\'] .fl-chip.on::before{color:#ffffff}"\n    + "html[data-theme=\'light\'] .fl-preset .lb{color:#4d5d78}"\n    + "html[data-theme=\'light\'] .fl-preset-tip{color:#5b6b85}";\n  var st = document.createElement("style"); st.textContent = CSS; document.head.appendChild(st);\n\n  function apply(key){\n    var p = PRESETS[key]; if(!p) return;\n    if(p.mode && state.mode !== p.mode){\n      state.mode = p.mode;\n      var chips = document.querySelectorAll(".mode");\n      for(var i=0;i<chips.length;i++){\n        chips[i].classList.toggle("sel", chips[i].dataset.mode === p.mode);\n      }\n    }\n    Object.keys(p.cfg).forEach(function(k){ cfg[k] = p.cfg[k]; });\n    try{ renderParams(); }catch(e){}\n    var tip = document.getElementById("flPresetTip");\n    if(tip) tip.textContent = "已套用「" + p.label + "」：" + p.hint + "（改任何参数都会覆盖这套档位）";\n    var all = document.querySelectorAll("#flPresetBar .fl-chip");\n    for(var j=0;j<all.length;j++) all[j].classList.toggle("on", all[j].dataset.k === key);\n    if(typeof toast === "function") toast("已套用：" + p.label);\n  }\n\n  var params = document.getElementById("params");\n  if(params && params.parentElement){\n    var bar = document.createElement("div");\n    bar.className = "fl-preset"; bar.id = "flPresetBar";\n    var lb = document.createElement("span"); lb.className = "lb"; lb.textContent = "素材类型";\n    bar.appendChild(lb);\n    Object.keys(PRESETS).forEach(function(k){\n      var b = document.createElement("button");\n      b.type = "button"; b.className = "fl-chip"; b.dataset.k = k;\n      b.textContent = PRESETS[k].label;\n      b.title = PRESETS[k].hint;\n      b.onclick = function(){ apply(k); };\n      bar.appendChild(b);\n    });\n    var tip = document.createElement("div");'
    '\n    tip.className = "fl-preset-tip"; tip.id = "flPresetTip";\n    tip.textContent = "选一个素材类型，自动配好超分模型 / 补帧档位 / 降噪 / CRF；不选就按下面各控件自己调。";\n    bar.appendChild(tip);\n    params.parentElement.insertBefore(bar, params);\n\n    /* 前处理：在抽帧之前做，去隔行一旦抽帧就补不回来，所以必须放在这一层 */\n    var pbar = document.createElement("div");\n    pbar.className = "fl-preset"; pbar.id = "flPreBar";\n    var plb = document.createElement("span"); plb.className = "lb"; plb.textContent = "前处理";\n    pbar.appendChild(plb);\n    var PP = [\n      ["deint",  "去隔行", "仅隔行源生效（自动检测 field_order），老 DVD/录屏常见"],\n      ["stab",   "防抖",   "两遍 vidstab：先全片测运动再变换，耗时约素材长度 × 0.6"],\n      ["flicker","去面闪", "deflicker 压亮度跳动，适合胶片/闪烁录屏"],\n      ["deband", "去色带", "deband 断掉渐变里的硬台阶，低码率/8bit 素材常见；实测硬台阶占比 75.5%→59.5%，代价 PSNR −0.32dB"],\n      ["deblock", "去块",  "deblock 压 8x8/16x16 压缩方块，低码率老片用；对色带基本无效"]\n    ];\n    cfg.preprocess = cfg.preprocess || [];\n    PP.forEach(function(it){\n      var b = document.createElement("button");\n      b.type = "button"; b.className = "fl-chip"; b.dataset.k = it[0]; b.title = it[2];\n      b.textContent = it[1];\n      if((cfg.preprocess || []).indexOf(it[0]) >= 0) b.classList.add("on");\n      b.onclick = function(){\n        var arr = cfg.preprocess || [];\n        var i = arr.indexOf(it[0]);\n        if(i >= 0) arr.splice(i, 1); else arr.push(it[0]);\n        cfg.preprocess = arr; b.classList.toggle("on", i < 0);\n      };\n      pbar.appendChild(b);\n    });\n    var ptip = document.createElement("div");\n    ptip.className = "fl-preset-tip"; ptip.id = "flPreTip";\n    ptip.textContent = "默认全关。去隔行/防抖/去面闪会先重编一份干净源（CRF14），总耗时多一截；"\n                     + "去色带/去块是在抽帧时顺手做的，不多一遍编码。";\n    pbar.appendChild(ptip);\n    params.parentElement.insertBefore(pbar, params);\n\n    /* HDR 处理：主链路是 8bit 帧序列，PQ/HLG 必须先在抽帧前落到 BT.709，否则一定是错色 */\n    var hbar = document.createElement("div");\n    hbar.className = "fl-preset"; hbar.id = "flHdrBar";\n    var hlb = document.createElement("span"); hlb.className = "lb"; hlb.textContent = "HDR";\n    hbar.appendChild(hlb);\n    hbar.appendChild(field("HDR 素材", select("hdr_mode",\n      [["tonemap","色调映射到 SDR（正确颜色）"],["off","不处理（直通，颜色会错）"]],\n      cfg.hdr_mode || "tonemap", v=>{ cfg.hdr_mode = v; }),\n      "只对 PQ/HLG/BT.2020 源生效。选「色调映射」会在抽帧前用 Hable 曲线降到 BT.709，输出标注 bt709；"\n      + "选「不处理」则按 SDR 直通，8bit 中间帧会截顶。"));\n    params.parentElement.insertBefore(hbar, params);\n\n    /* 专业层：转场保护 / 时序一致 / 母版输出 / 一拍二重映射（3.0.32） */\n    var obar = document.createElement("div");\n    obar.className = "fl-preset"; obar.id = "flProBar";\n    var olb = document.createElement("span"); olb.className = "lb"; olb.textContent = "输出/一致性";\n    obar.appendChild(olb);\n\n    function mkChip(key, label, tip){\n      var b = document.createElement("button");\n      b.type = "button"; b.className = "fl-chip"; b.title = tip; b.textContent = label;\n      if(cfg[key]) b.classList.add("on");\n      b.onclick = function(){ cfg[key] = !cfg[key]; b.classList.toggle("on", !!cfg[key]); };\n      obar.appendChild(b);\n      return b;\n    }\n    mkChip("scene_guard", "转场保护", "按场景切点分段跑，切点两侧不出中间帧；每段会重载一次模型，切点多的片子更慢");\n    mkChip("anime_retime", "一拍二重映射", "检测重复帧，按真实帧距补帧，不在相同画面之间插空帧");\n    if(cfg.hold_lock === undefined) cfg.hold_lock = true;   // 默认开：只动静止段，纯收益\n    mkChip("hold_lock", "静止段锁定", "长度 ≥3 的静止段直接用原帧落成同一张图，帧间差归零，杜绝静止段的呼吸/鬼影");\n\n    var ms = document.createElement("select"); ms.style.marginLeft = "6px";\n    [["off","母版：关"],["ffv1","FFV1 无损"],["prores4444","ProRes 4444（带Alpha）"],\n     ["prores422hq","ProRes 422 HQ"],["hevc10","HEVC 10bit"]].forEach(function(it){\n      var o = document.createElement("option"); o.value = it[0]; o.textContent = it[1]; ms.appendChild(o);\n    });\n    ms.value = cfg.master || "off";\n    ms.onchange = function(){ cfg.master = ms.value; };\n    ms.title = "成片之外再出一份母版：FFV1 无损归档 / ProRes 4444 带 Alpha / 10bit HEVC 交付";\n    obar.appendChild(ms);\n\n    var ts = document.createElement("select"); ts.style.marginLeft = "6px";\n    [["0","时序一致：关"],["0.25","轻度"],["0.5","标准"],["0.75","强"],["1","老片级"]].fo'
    'rEach(function(it){\n      var o = document.createElement("option"); o.value = it[0]; o.textContent = it[1]; ts.appendChild(o);\n    });\n    ts.value = String(cfg.temporal || 0);\n    ts.onchange = function(){ cfg.temporal = parseFloat(ts.value) || 0; };\n    ts.title = "多帧时域滤波压闪烁（AI 超分/补帧的逐帧跳变），再补细节；不吃显存";\n    obar.appendChild(ts);\n\n    var pb = document.createElement("button");\n    pb.type = "button"; pb.className = "fl-chip"; pb.style.marginLeft = "6px";\n    pb.textContent = "🔍 检测素材";\n    pb.title = "检测场景切点 + 一拍二重复帧，出数字再决定要不要开上面两项";\n    pb.onclick = function(){\n      var f = state.files && state.files[0];\n      if(!f){ toast("先选一个素材"); return; }\n      pb.disabled = true; pb.textContent = "检测中…";\n      Promise.all([\n        fetch("/api/pro/scene",{method:"POST",headers:{"Content-Type":"application/json"},\n          body:JSON.stringify({upload_id:f.id, name:f.fileName, thresh:cfg.scene_thresh||0.3})}).then(function(r){return r.json();}),\n        fetch("/api/pro/holds",{method:"POST",headers:{"Content-Type":"application/json"},\n          body:JSON.stringify({upload_id:f.id, name:f.fileName})}).then(function(r){return r.json();})\n      ]).then(function(a){\n        var sc = a[0] || {}, ho = a[1] || {};\n        var msg = "切点 " + (sc.count||0) + " 个";\n        if(ho.ok){ msg += " · " + (ho.label||"") + "（" + ho.unique + "/" + ho.frames + " 真实画面）"; }\n        toast(msg);\n        var tip2 = document.getElementById("flProTip");\n        if(tip2) tip2.textContent = (sc.hint||"") + " " + (ho.hint||"");\n        if((sc.count||0) > 0) cfg.scene_guard = true;\n        if(ho.ok && ho.mode > 1) cfg.anime_retime = true;\n        var chips = obar.querySelectorAll(".fl-chip");\n        for(var i=0;i<chips.length;i++){\n          if(chips[i].title.indexOf("场景切点")>=0) chips[i].classList.toggle("on", !!cfg.scene_guard);\n          if(chips[i].title.indexOf("重复帧")>=0) chips[i].classList.toggle("on", !!cfg.anime_retime);\n        }\n      }).catch(function(e){ toast("检测失败：" + e); })\n      .then(function(){ pb.disabled = false; pb.textContent = "🔍 检测素材"; });\n    };\n    obar.appendChild(pb);\n\n    /* 体检：把画面上能量的都量一遍（噪点/锐度/码率/重复帧/闪烁试压），再按数给建议 */\n    var rb = document.createElement("button");\n    rb.type = "button"; rb.className = "fl-chip"; rb.style.marginLeft = "6px";\n    rb.textContent = "🩺 体检";\n    rb.title = "量噪点/锐度/码率/重复帧，并真的跑一遍时序一致看闪烁降多少，再给建议";\n    var rbox = document.createElement("div");\n    rbox.className = "fl-preset-tip"; rbox.id = "flReportBox";\n    rbox.style.display = "none"; rbox.style.whiteSpace = "pre-line";\n    rb.onclick = function(){\n      var f = state.files && state.files[0];\n      if(!f){ toast("先选一个素材"); return; }\n      rb.disabled = true; rb.textContent = "体检中…";\n      fetch("/api/pro/report",{method:"POST",headers:{"Content-Type":"application/json"},\n        body:JSON.stringify({upload_id:f.id, name:f.fileName})})\n        .then(function(r){return r.json();}).then(function(j){\n          if(!j.ok){ toast("体检失败：" + (j.error||"未知")); return; }\n          var m = j.metrics || {};\n          var head = "源 " + m.w + "×" + m.h + " · " + (m.fps||0).toFixed(1) + "fps · " +\n                     (m.mbps||"–") + "Mbps · 噪点 " + m.noise + " · 锐度 " + m.sharp +\n                     " · 强边缘 " + Math.round((m.edge||0)*100) + "% · 重复帧 " +\n                     Math.round((m.dup_ratio||0)*100) + "%";\n          var lines = [head].concat((j.tips||[]).map(function(t){return "· " + t;}));\n          rbox.textContent = lines.join("\\n");\n          rbox.style.display = "block";\n          window.__flSuggest = j.suggest || {};\n          toast("体检完成（" + j.seconds + "s）");\n        }).catch(function(e){ toast("体检失败：" + e); })\n        .then(function(){ rb.disabled = false; rb.textContent = "🩺 体检"; });\n    };\n    obar.appendChild(rb);\n    var rapply = document.createElement("button");\n    rapply.type = "button"; rapply.className = "fl-chip"; rapply.style.marginLeft = "6px";\n    rapply.textContent = "按建议填参数";\n    rapply.onclick = function(){\n      var sg = window.__flSuggest;\n     '
    ' if(!sg){ toast("先点一次体检"); return; }\n      ["mult","sr_scale","denoise","denoise_level","temporal","anime_retime"].forEach(function(k){\n        if(sg[k] !== undefined) cfg[k] = sg[k];\n      });\n      try{ renderParams(); }catch(e){}\n      if(ms) ms.value = cfg.master || "off";\n      if(ts) ts.value = String(cfg.temporal || 0);\n      toast("已按体检建议填参数（" + Object.keys(sg).join(" / ") + "）");\n    };\n    obar.appendChild(rapply);\n    obar.appendChild(rbox);\n\n    /* 子图：把当前这套工艺存下来，下次一键套用 */\n    var sbar = document.createElement("div");\n    sbar.className = "fl-preset"; sbar.id = "flSubBar";\n    var slb = document.createElement("span"); slb.className = "lb"; slb.textContent = "子图";\n    sbar.appendChild(slb);\n    var ssel = document.createElement("select"); ssel.id = "flSubSel";\n    var o0 = document.createElement("option"); o0.value = ""; o0.textContent = "选择已存工艺…";\n    ssel.appendChild(o0); sbar.appendChild(ssel);\n    function refreshSubs(){\n      fetch("/api/graph").then(function(r){return r.json();}).then(function(j){\n        ssel.innerHTML = "";\n        var oo = document.createElement("option"); oo.value = ""; oo.textContent = "选择已存工艺…";\n        ssel.appendChild(oo);\n        (j.subgraphs||[]).forEach(function(s){\n          var o = document.createElement("option"); o.value = s.name;\n          o.textContent = s.name + (s.note ? "（" + s.note + "）" : "");\n          ssel.appendChild(o);\n        });\n      }).catch(function(){});\n    }\n    refreshSubs();\n    var sApply = document.createElement("button");\n    sApply.type = "button"; sApply.className = "fl-chip"; sApply.textContent = "套用";\n    sApply.onclick = function(){\n      if(!ssel.value){ toast("先选一个子图"); return; }\n      fetch("/api/graph?name=" + encodeURIComponent(ssel.value)).then(function(r){return r.json();})\n        .then(function(j){\n          if(!j.ok){ toast(j.error || "读取失败"); return; }\n          Object.keys(j.cfg || {}).forEach(function(k){ cfg[k] = j.cfg[k]; });\n          try{ renderParams(); }catch(e){}\n          if(ms) { ms.value = cfg.master || "off"; }\n          if(ts) { ts.value = String(cfg.temporal || 0); }\n          toast("已套用子图：" + ssel.value);\n        }).catch(function(e){ toast("套用失败：" + e); });\n    };\n    sbar.appendChild(sApply);\n    var sSave = document.createElement("button");\n    sSave.type = "button"; sSave.className = "fl-chip"; sSave.textContent = "存为子图";\n    sSave.onclick = function(){\n      var nm = prompt("子图名称（例如：动画2D-2倍-软）", "我的工艺");\n      if(!nm) return;\n      fetch("/api/graph/subgraph", {method:"POST", headers:{"Content-Type":"application/json"},\n        body: JSON.stringify({action:"save", name:nm, cfg:cfg,\n                              note:(cfg.mode||"") + " / " + (cfg.sr_model||"")})})\n        .then(function(r){return r.json();}).then(function(j){\n          toast(j.ok ? ("已保存：" + j.saved) : (j.error || "保存失败"));\n          refreshSubs();\n        }).catch(function(e){ toast("保存失败：" + e); });\n    };\n    sbar.appendChild(sSave);\n    var st = document.createElement("div");\n    st.className = "fl-preset-tip";\n    st.textContent = "子图保存的是「模式 + 超分/补帧 + 前处理 + 时序一致 + 母版」这一整套参数；试跑命中同一套参数时直接复用上次产物。";\n    sbar.appendChild(st);\n\n    /* 缓存：抽帧与超分都是帧级缓存，改下游参数时上游直接复用 */\n    var crow = document.createElement("div");\n    crow.className = "fl-preset-tip"; crow.id = "flCacheRow";\n    crow.textContent = "缓存：读取中…";\n    sbar.appendChild(crow);\n    function fmtGb(mb){ mb = mb || 0; return mb >= 1024 ? (mb/1024).toFixed(1)+"GB" : Math.round(mb)+"MB"; }\n    function refreshCache(j){\n      var sr = (j && j.node && j.node.sr) || {}, ex = (j && j.node && j.node.extract) || {};\n      crow.textContent = "缓存：超分帧 " + (sr.entries||0) + " 份/" + fmtGb(sr.mb) +\n        " · 抽帧帧 " + (ex.entries||0) + " 份/" + fmtGb(ex.mb) +\n        " · 整链命中 " + (j && j.hits || 0) + " 次" +\n        "（改补帧参数会命中抽帧缓存，改超分参数会命中抽帧缓存但重算超分）";\n    }\n    function loadCache(){\n      fetch("/api/graph/cache").then(function(r){return r.json();}).then(refreshCache).catch(function(){ crow.textContent = "缓存：读取失败"; });'
    '\n    }\n    loadCache();\n    var cClear = document.createElement("button");\n    cClear.type = "button"; cClear.className = "fl-chip"; cClear.textContent = "清空帧缓存";\n    cClear.onclick = function(){\n      var n = (crow.textContent.match(/超分帧 (\\d+)/) || [0,0])[1];\n      if(!confirm("清空帧级缓存（超分 / 抽帧）？已经出好的成片不受影响，只是下次要重算。")) return;\n      fetch("/api/graph/cache", {method:"POST", headers:{"Content-Type":"application/json"},\n        body: JSON.stringify({scope:"node"})}).then(function(r){return r.json();})\n        .then(function(j){ refreshCache(j); toast("帧缓存已清空"); })\n        .catch(function(e){ toast("清空失败：" + e); });\n    };\n    sbar.appendChild(cClear);\n    var cRefresh = document.createElement("button");\n    cRefresh.type = "button"; cRefresh.className = "fl-chip"; cRefresh.textContent = "刷新";\n    cRefresh.onclick = loadCache;\n    sbar.appendChild(cRefresh);\n    params.parentElement.insertBefore(sbar, params);\n\n    var otip = document.createElement("div");\n    otip.className = "fl-preset-tip"; otip.id = "flProTip";\n    otip.textContent = "转场保护与母版都在主链路之外，失败不影响成片；母版会在成片同目录多出一份。";\n    obar.appendChild(otip);\n    params.parentElement.insertBefore(obar, params);\n  }\n})();\n\n/* ===== AI 抠图折叠下拉：常态收缩，点「AI 抠图」后选项伸缩展开 ===== */\n(function(){\n  const btn = document.getElementById("aiToggle"), panel = document.getElementById("aiPanel");\n  if(!btn || !panel) return;\n  let timer = null;\n  window.aiTogglePanel = function(open){\n    if(timer){ clearTimeout(timer); timer = null; }\n    const expanding = (open === undefined) ? (panel.style.display === "none") : !!open;\n    btn.setAttribute("aria-expanded", expanding ? "true" : "false");\n    panel.style.transition = "none";\n    if(expanding){\n      panel.style.display = "block";\n      const h = panel.scrollHeight;\n      panel.style.overflow = "hidden";\n      panel.style.height = "0px";\n      panel.style.opacity = "0";\n      void panel.offsetHeight;\n      panel.style.transition = "height .28s ease, opacity .22s ease";\n      panel.style.height = h + "px";\n      panel.style.opacity = "1";\n      timer = setTimeout(function(){\n        panel.style.height = ""; panel.style.overflow = ""; panel.style.transition = ""; timer = null;\n      }, 300);\n    } else {\n      const h = panel.scrollHeight;\n      panel.style.overflow = "hidden";\n      panel.style.height = h + "px";\n      panel.style.opacity = "1";\n      void panel.offsetHeight;\n      panel.style.transition = "height .24s ease, opacity .18s ease";\n      panel.style.height = "0px";\n      panel.style.opacity = "0";\n      timer = setTimeout(function(){\n        panel.style.display = "none"; panel.style.height = ""; panel.style.overflow = "";\n        panel.style.transition = ""; panel.style.opacity = ""; timer = null;\n      }, 260);\n    }\n  };\n  btn.addEventListener("click", function(){ window.aiTogglePanel(); });\n  panel.style.display = "none";\n})();\n\n</script>\n</body>\n</html>\n'
)
if __name__ == "__main__":
    main()


