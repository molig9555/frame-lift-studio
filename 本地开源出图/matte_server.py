# -*- coding: utf-8 -*-
"""
AI 抠图 / 抠视频人物服务（本地开源，MatAnyone2 + u2net 回退）。

零 Web 框架依赖（仅标准库 http.server），依赖 rembg + PIL + ffmpeg。

接口：
    POST /remove-bg          图片去背景，body={"image_b64": "..."} 或 {"path": "..."}
                             返回 {"ok":true,"image_b64":"...","format":"png"}
    POST /remove-bg-video    视频逐帧抠像，body={"path":"...","fps":30,"scale":1280}
                             返回 {"ok":true,"id":"..."}（异步，轮询状态）
    GET  /remove-bg-video/{id}  查询视频抠像进度，完成后返回 download url
    GET  /file?path=...         下载结果文件
    GET  /health                健康检查

产物：图片 PNG（RGBA 透明）；视频 MOV（ProRes 4444，带 alpha 通道，AE/PR 可直接导入）。
"""
import base64
import gc
import io
import json
import os
import re
import shutil
import subprocess
import sys
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor, as_completed
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse, parse_qs, unquote, quote

from PIL import Image
import onnxruntime as ort

# onnxruntime-gpu 的 CUDA EP 依赖 cublas/cudnn DLL；本机这些 DLL 随 torch (cu128)
# 一起安装，这里提前把目录加入 DLL 搜索路径，失败则静默回退 CPU。
def _preload_cuda_dlls():
    try:
        import torch
        tdir = str(Path(torch.__file__).parent / "lib")
        os.add_dll_directory(tdir)
        os.environ["PATH"] = tdir + os.pathsep + os.environ.get("PATH", "")
        return True
    except Exception:
        return False

_HAS_TORCH_CUDA = _preload_cuda_dlls()

HERE = Path(__file__).resolve().parent
APP_DIR = HERE.parent
WORK = APP_DIR / "webui_work"
OUT_DIR = WORK / "matte_out"
OUT_DIR.mkdir(parents=True, exist_ok=True)
FFMPEG = APP_DIR / "ffmpeg" / "ffmpeg.exe"
FFPROBE = APP_DIR / "ffmpeg" / "ffprobe.exe"

# 日志写文件而非 stdout：本服务常以管道/后台方式启动，若对端不读管道，
# print 会在缓冲区满后永久阻塞工作线程（表现为任务卡在 processing 不翻转状态）。
LOG_PATH = HERE / "matte_server.log"
_LOG_LOCK = threading.Lock()

# 便携化：u2net 权重随包放在 models/ 目录，避免 rembg 首次运行去 GitHub 下载。
# U2NET_HOME 是 rembg 官方支持的模型目录环境变量（优先级高于默认 ~/.u2net）。
os.environ.setdefault("U2NET_HOME", str(HERE / "models"))


def log(*parts):
    line = "[%s] %s" % (time.strftime("%H:%M:%S"), " ".join(str(p) for p in parts))
    try:
        with _LOG_LOCK:
            with open(LOG_PATH, "a", encoding="utf-8") as f:
                f.write(line + "\n")
    except OSError:
        pass

CFG_PATH = HERE / "matte_config.json"
DEFAULT_CFG = {
    "port": 8191,
    "model": "u2net",
    "video_fps": 30,
    "video_scale": 1280,
    "alpha_quality": "high",
    "workers": 1,
    "use_gpu": True,
    "video_model": "matanyone2",  # matanyone2 = 软 alpha 时序；rvm = 旧时序；u2net = 旧逐帧
    "rvm_model": "rvm_mobilenetv3_fp32.onnx",  # 可换 rvm_resnet50_fp32.onnx（质量更高、更慢）
    "rvm_ratio": 0.375,          # RVM downsample_ratio，512 宽抽帧实测 0.375 最佳
    "matanyone2_runtime_dir": str(HERE / "matanyone2_runtime"),
    "matanyone2_weights": str(HERE / "matanyone2_runtime" / "pretrained_models" / "matanyone2.pth"),
    "matanyone2_keyframe": 0,    # 0 = 整段一次跟踪；>0 = 每 N 帧重新锚定（长片可选）
    "matanyone2_segment_frames": 600,  # 0 = 不分块；600 = 30fps 约 20 秒一块，控制长片 RAM
    "matanyone2_segment_overlap": 0,  # 分块续接直接沿用上一帧 Alpha，不需要重叠
    "matanyone2_profile": "balanced",  # 720p / 8GB 显存
    "matanyone2_alpha_gamma": 0.65,  # <1 收紧边缘、减少半透明发丝；1 = 不处理
    "sam_checkpoint": str(HERE / "models" / "sam_vit_b_01ec64.pth"),  # MatAnyone2 首帧自动锚定可选
    "force_video": True,         # True = 忽略前端传来的 fps/scale，统一按本配置输出
    "idle_unload_sec": 300,      # 空闲超过 N 秒卸载 MatAnyone2 权重（0 = 不释放）
    "idle_session_sec": 60,      # 空闲超过 N 秒释放 rembg 会话（0 = 不释放，重建约 1 秒）
}
CFG = dict(DEFAULT_CFG)
JOBS = {}
JOBS_LOCK = threading.Lock()
_JOBS_KEEP = 40          # 只保留最近 N 条任务记录，避免长跑把任务字典越堆越大
_LAST_ACTIVITY = time.time()
# 8GB 显存只够跑一份 MatAnyone2；多个视频任务并发会各自建 InferenceCore，
# 很容易把显存打满后整段回退。视频任务统一串行，第二个任务在 queued 等锁。
_VIDEO_RUN_LOCK = threading.Lock()
_RESULT_TTL_SEC = 86400
_SESSION = None
_SESSION_LOCK = threading.Lock()
_RVM_SESSION = None
_RVM_NAME = None


def load_cfg():
    global CFG
    CFG = dict(DEFAULT_CFG)
    if CFG_PATH.is_file():
        try:
            with open(CFG_PATH, "r", encoding="utf-8") as f:
                saved = json.load(f)
            if isinstance(saved, dict):
                for k in DEFAULT_CFG:
                    if k in saved and saved[k] is not None:
                        CFG[k] = saved[k]
        except Exception as e:
            log("[cfg]", e)
    # 配置里的模型路径写成相对路径，按本文件所在目录解析；绝对路径保持原样。
    for k in ("matanyone2_runtime_dir", "matanyone2_weights", "sam_checkpoint"):
        v = str(CFG.get(k) or "")
        if v and not Path(v).is_absolute():
            CFG[k] = str((HERE / v).resolve())


def cleanup_old_jobs():
    """清掉超过 24h 的已完成任务和结果，避免长期运行把磁盘吃满。

    结果文件是 36MB 级的 ProRes；只在启动时清理的话，连续跑几天就会堆积。
    这里只删 succeeded/failed 且已过期的任务，不碰队列中和正在处理的任务。
    """
    now = time.time()
    expired = []
    with JOBS_LOCK:
        for jid, job in list(JOBS.items()):
            if job.get("status") not in ("succeeded", "failed"):
                continue
            if now - float(job.get("created") or now) > _RESULT_TTL_SEC:
                expired.append(JOBS.pop(jid))
    for job in expired:
        for key in ("result_path", "mp4_path"):
            p = str(job.get(key) or "")
            if not p:
                continue
            try:
                fp = Path(p).resolve()
                if OUT_DIR.resolve() in fp.parents and fp.is_file():
                    fp.unlink()
            except OSError:
                pass
        try:
            d = OUT_DIR / (str(job.get("id") or "") + "_frames")
            if d.is_dir():
                for fp in d.glob("*.png"):
                    try:
                        fp.unlink()
                    except OSError:
                        pass
                d.rmdir()
        except OSError:
            pass


def _free_gpu_cache():
    """把 torch 显存缓存还给驱动。

    Windows(WDDM) 把显存分配算进进程私有提交：一次 90 帧任务跑完，提交量
    会停在 5.9GB 不回落（基线 1.4GB），第二次任务就在 16GB 机器上开始换页。
    torch 已经由 _preload_cuda_dlls 导入过，这里只从 sys.modules 取，不重新 import。
    """
    torch = sys.modules.get("torch")
    if torch is None:
        return
    try:
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass


def trim_jobs(keep=_JOBS_KEEP):
    """只保留最近 N 条已结束任务，避免长时间运行后 JOBS 字典无限增长。"""
    with JOBS_LOCK:
        finished = [(float(j.get("created") or 0), jid) for jid, j in JOBS.items()
                    if j.get("status") in ("succeeded", "failed")]
        if len(finished) <= keep:
            return
        finished.sort()
        for _, jid in finished[:len(finished) - keep]:
            JOBS.pop(jid, None)


def release_session():
    """释放 rembg/onnxruntime 会话（实测占 1.2GB 私有提交，卸载后立刻归还）。"""
    global _SESSION
    with _SESSION_LOCK:
        if _SESSION is not None:
            _SESSION = None
            gc.collect()


def _shed_memory(tag=""):
    """把本进程的常驻模型整体让出来，给子进程腾提交内存。

    背景（本轮实测）：跑完一条 90 帧 MatAnyone2 任务后，本进程私有提交 4.2GB
    （rembg/CUDA 会话 1.2GB + MatAnyone2 权重 + torch CUDA 上下文），此时点选主体
    会再起一个 SAM 子进程（实测峰值 1.86GB）；16GB 机器上提交量直接顶到上限，
    子进程被杀、本进程连接被重置，前端只看到 WinError 10054。
    点选只需要 SAM，u2net / MatAnyone2 / RVM 一个都不需要，先全部卸掉再跑。
    代价：下一次视频任务重建 u2net 约 1 秒、MatAnyone2 约 12 秒。
    """
    global _RVM_SESSION, _RVM_NAME
    freed = []
    try:
        if _SESSION is not None:
            release_session()
            freed.append("rembg")
        with _SESSION_LOCK:
            if _RVM_SESSION is not None:
                _RVM_SESSION = None
                _RVM_NAME = None
                freed.append("rvm")
        try:
            import matanyone2_matte
            if getattr(matanyone2_matte, "_MODEL", None) is not None:
                matanyone2_matte.unload_models()
                freed.append("matanyone2")
        except Exception as e:
            log("[mem] shed matanyone2 failed:", str(e)[:160])
        gc.collect()
        _free_gpu_cache()
        if freed:
            log("[mem] shed %s%s" % ("+".join(freed), (" (" + tag + ")") if tag else ""))
    except Exception as e:
        log("[mem] shed failed:", str(e)[:200])


def _cfg_int(key, default):
    try:
        v = int(CFG.get(key) if CFG.get(key) is not None else default)
    except (TypeError, ValueError):
        v = default
    return v


def idle_reaper():
    """空闲回收：先丢 rembg 会话（省 1.2GB，重载约 1 秒），再卸 MatAnyone2 权重。

    两档 TTL 分开，是因为代价不同：onnx 会话重建几乎无感，torch 模型重载要 12 秒。
    """
    while True:
        time.sleep(60)
        sess_ttl = _cfg_int("idle_session_sec", 60)
        model_ttl = _cfg_int("idle_unload_sec", 300)
        idle = time.time() - _LAST_ACTIVITY
        if _VIDEO_RUN_LOCK.locked():
            continue
        try:
            if sess_ttl > 0 and idle >= sess_ttl and _SESSION is not None:
                release_session()
                _free_gpu_cache()
                log("[mem] 空闲 %ds，已释放 rembg 会话" % idle)
            if model_ttl > 0 and idle >= model_ttl:
                import matanyone2_matte
                if getattr(matanyone2_matte, "_MODEL", None) is not None:
                    matanyone2_matte.unload_models()
                    gc.collect()
                    _free_gpu_cache()
                    log("[mem] 空闲 %ds，已卸载 MatAnyone2 并归还缓存" % idle)
        except Exception as e:
            log("[mem] idle unload failed:", str(e)[:200])


def get_session():
    global _SESSION
    with _SESSION_LOCK:
        if _SESSION is None:
            from rembg import new_session
            log("[matte] loading model:", CFG["model"])
            # 优先 CUDA ExecutionProvider（RTX 显卡上单帧约 340ms -> 40ms）；
            # GPU 不可用时 rembg/onnxruntime 自动回退 CPU，不会报错。
            providers = None
            if CFG.get("use_gpu") and _HAS_TORCH_CUDA:
                providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]
            try:
                if providers:
                    _SESSION = new_session(CFG["model"], providers=providers)
                    log("[matte] model ready (GPU: CUDAExecutionProvider)")
                else:
                    _SESSION = new_session(CFG["model"])
                    log("[matte] model ready (CPU)")
            except Exception as e:
                log("[matte] GPU session failed, fallback to CPU:", str(e)[:200])
                _SESSION = new_session(CFG["model"])
                log("[matte] model ready (CPU fallback)")
        return _SESSION


def remove_bg_pil(img):
    from rembg import remove
    return remove(img, session=get_session())


_RVM_NAME_RE = re.compile(r"^[A-Za-z0-9_.\-]{1,64}\.onnx$")


def rvm_model_path(name):
    """把请求里的 rvm_model 归一化成 models 目录内的 .onnx 文件路径。

    只接受纯文件名：请求体传 "../../x.onnx"、绝对路径或带分隔符的名字
    一律拒绝，避免任意 ONNX 被加载进推理会话（越权读盘 / 崩溃面）。
    """
    raw = str(name or "").strip().replace("\\", "/")
    base = raw.rsplit("/", 1)[-1]
    if not base or base in (".", "..") or not _RVM_NAME_RE.match(base):
        raise RuntimeError("RVM 模型名非法: " + str(name)[:80])
    mdir = (HERE / "models").resolve()
    path = (mdir / base).resolve()
    if path.parent != mdir:
        raise RuntimeError("RVM 模型名非法: " + str(name)[:80])
    return path


def get_rvm_session(name=None):
    """RVM 视频抠像会话（ONNX + CUDA）。带时序记忆，逐帧串行推理。

    name 允许按任务切换权重（轻量 mobilenet / 高清 resnet50），切换时重建会话。
    """
    global _RVM_SESSION, _RVM_NAME
    name = str(name or CFG.get("rvm_model") or "rvm_mobilenetv3_fp32.onnx")
    with _SESSION_LOCK:
        if _RVM_SESSION is None or _RVM_NAME != name:
            import numpy as np
            model_path = rvm_model_path(name)
            if not model_path.is_file():
                raise RuntimeError("RVM 模型不存在: " + str(model_path.name))
            so = ort.SessionOptions()
            so.log_severity_level = 3
            providers = ["CPUExecutionProvider"]
            if CFG.get("use_gpu") and _HAS_TORCH_CUDA:
                providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]
            _RVM_SESSION = (ort.InferenceSession(str(model_path), so, providers=providers),
                            np)
            _RVM_NAME = name
            log("[rvm] model ready:", model_path.name, "(",
                "/".join(p.split("Execution")[0] for p in providers), ")")
        return _RVM_SESSION


def remove_bg_video_rvm(frames_dir, frames, job):
    """RVM 逐帧抠像：RGB 原帧 + 时序 alpha。串行推理（帧间有记忆依赖）。"""
    import numpy as np
    sess, _ = get_rvm_session(job.get("rvm_model"))
    ratio = np.array([float(CFG.get("rvm_ratio") or 0.375)], dtype=np.float32)
    rec = {k: np.zeros((1, 1, 1, 1), dtype=np.float32)
           for k in ("r1i", "r2i", "r3i", "r4i")}
    total = len(frames)
    job["total"] = total
    job["stage"] = "matte"
    job["percent"] = 0
    for i, fp in enumerate(frames):
        im = Image.open(fp).convert("RGB")
        src = np.asarray(im, dtype=np.float32) / 255.0
        src = src.transpose(2, 0, 1)[None]
        feeds = {"src": src, "downsample_ratio": ratio, **rec}
        fgr, pha, *outs = sess.run(None, feeds)
        rec = dict(zip(("r1i", "r2i", "r3i", "r4i"), outs))
        a8 = (pha[0, 0] * 255.0).clip(0, 255).astype(np.uint8)
        rgba = np.dstack([np.asarray(im, dtype=np.uint8), a8])
        Image.fromarray(rgba, "RGBA").save(fp)
        job["done"] = i + 1
        job["percent"] = int(round((i + 1) * 90.0 / max(1, total)))
        if (i + 1) % 50 == 0 or i + 1 == total:
            log("[rvm] %s: %d/%d" % (job["id"], i + 1, total))


MAX_IMAGE_BYTES = 48 * 1024 * 1024
MAX_IMAGE_PIXELS = 64_000_000


def _load_guarded(fp):
    """解码前先看尺寸，挡掉压缩炸弹（小体积 PNG 声明上亿像素）。

    Pillow 自带的 MAX_IMAGE_PIXELS 只在解压到 2 倍阈值时才抛错，
    声明 20000x20000 的图仍会先分配几 GB 再报错，直接把进程拖死。
    """
    try:
        im = Image.open(fp)
    except Image.DecompressionBombError:
        raise ValueError("图片尺寸过大，疑似压缩炸弹")
    w, h = im.size
    if w <= 0 or h <= 0 or w * h > MAX_IMAGE_PIXELS:
        raise ValueError("图片尺寸过大：%dx%d（上限 %d 万像素）"
                         % (w, h, MAX_IMAGE_PIXELS // 10000))
    return im.convert("RGBA")


def decode_image(body):
    if body.get("image_b64"):
        b = str(body["image_b64"])[: MAX_IMAGE_BYTES * 4 // 3 + 1024]
        if "," in b and b.strip().startswith("data:"):
            b = b.split(",", 1)[1]
        try:
            raw = base64.b64decode(b)
        except Exception:
            raise ValueError("image_b64 不是合法的 base64")
        if len(raw) > MAX_IMAGE_BYTES:
            raise ValueError("图片过大（上限 %d MB）" % (MAX_IMAGE_BYTES // (1024 * 1024)))
        return _load_guarded(io.BytesIO(raw))
    if body.get("path"):
        p = safe_path(str(body["path"]))
        if not p:
            raise ValueError("path 不合法或文件不存在")
        try:
            if p.stat().st_size > MAX_IMAGE_BYTES:
                raise ValueError("图片过大（上限 %d MB）" % (MAX_IMAGE_BYTES // (1024 * 1024)))
        except OSError:
            raise ValueError("path 不合法或文件不存在")
        return _load_guarded(p)
    raise ValueError("需要 image_b64 或 path")


def safe_path(pstr):
    """只允许读取工具工作目录内的文件，防目录穿越。"""
    if not pstr:
        return None
    p = Path(pstr)
    if not p.is_absolute():
        p = WORK / p
    p = p.resolve()
    root = WORK.resolve()
    if root not in p.parents and p != root:
        return None
    return p if p.is_file() else None


SAM_POINT_SCRIPT = HERE / "sam_point.py"
_POINT_RE = re.compile(r"^-?[0-9.]+,[0-9.]+(;-?[0-9.]+,[0-9.]+)*$")


def sam_point_mask(body):
    """点选主体：跑一次 SAM 子进程，产出首帧掩码 + 预览图。

    SAM 只在子进程里活一次就退出，避免常驻占显存和 MatAnyone2 抢卡。
    """
    src = safe_path(str(body.get("path") or ""))
    if not src:
        raise ValueError("素材路径不合法，请先上传到素材列表")
    raw = str(body.get("points") or "").replace(" ", "")
    if not raw and body.get("x") is not None:
        raw = "%s,%s" % (body.get("x"), body.get("y"))
    if not _POINT_RE.match(raw) or len(raw) > 160:
        raise ValueError("落点格式不正确")
    if not SAM_POINT_SCRIPT.is_file():
        raise ValueError("缺少 sam_point.py")
    ckpt = Path(str(CFG.get("sam_checkpoint") or (HERE / "models" / "sam_vit_b_01ec64.pth")))
    if not ckpt.is_file():
        raise ValueError("缺少 SAM 权重 sam_vit_b_01ec64.pth")
    try:
        size = int(body.get("size") or CFG.get("video_scale") or 720)
    except (TypeError, ValueError):
        size = 720
    size = max(256, min(1280, size))

    mid = "pt_" + uuid.uuid4().hex[:12] + ".png"
    mask_path = OUT_DIR / mid
    prev_path = OUT_DIR / (mid[:-4] + "_preview.jpg")
    cmd = [sys.executable, str(SAM_POINT_SCRIPT), "--src", str(src),
           "--points", raw, "--out", str(mask_path), "--preview", str(prev_path),
           "--size", str(size), "--ckpt", str(ckpt), "--ffmpeg", str(FFMPEG)]
    # 起 SAM 子进程前先把本进程的 u2net / MatAnyone2 / RVM 全部卸掉：
    # 三者对本请求毫无用处，却让本进程常驻 4GB 级提交，正是点选被系统打断的根因。
    # 但正在跑视频任务时绝对不能卸（会把人家模型抽走），直接让用户等一会儿。
    try:
        busy = any(str(j.get("status") or "").lower() in ("queued", "processing", "running")
                   for j in list(JOBS.values()))
    except Exception:
        busy = False
    if busy:
        raise ValueError("视频抠像正在进行，等它跑完再点选主体（同时跑两份模型会挤爆内存）")
    t0 = time.time()
    _shed_memory("before sam-point")
    # 选设备：CUDA 版子进程峰值提交约 5.8GB（cuDNN/cuBLAS + 1024² embedding），
    # CPU 版约 4.8GB 且不会 OOM。机器还剩不到 7GB 时宁可慢十几秒，也要保证点选能出结果。
    avail_mb = 0
    try:
        import psutil as _ps
        avail_mb = int(_ps.virtual_memory().available / 1048576)
    except Exception:
        avail_mb = 0
    dev = "cuda" if avail_mb >= 7000 else "cpu"
    if body.get("device") in ("cpu", "cuda"):
        dev = str(body.get("device"))
    log("[mem] sam-point on %s (avail=%dMB)" % (dev, avail_mb))
    cmd += ["--device", dev]
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=900)
    except subprocess.TimeoutExpired:
        raise ValueError("点选超时（SAM 900 秒无响应），请改用自动识别或缩短素材后再试")
    finally:
        # 子进程的 CUDA 上下文随退出释放，父进程这边顺手把缓存也还掉。
        gc.collect()
        _free_gpu_cache()
    out = (r.stdout or "").strip().splitlines()
    info = {}
    for line in reversed(out):
        line = line.strip()
        if line.startswith("{"):
            try:
                info = json.loads(line)
            except Exception:
                info = {}
            break
    if not info.get("ok") or not mask_path.is_file():
        # 0xC0000409 / 0xC0000017 / -1073740791 一类退出码基本都是提交内存不够
        # （STATUS_STACK_BUFFER_OVERRUN / NO_MEMORY），直接把话说明白。
        rc = r.returncode
        err = info.get("error") or (r.stderr or "")[-300:] or "rc=%s" % rc
        log("[matte] sam-point failed rc=%s" % rc, err)
        if rc in (-1073740791, -1073741571, 3221226505, 3221225495, -1073741801):
            raise ValueError("点选进程被系统回收（内存不足）。请先关闭 ComfyUI 或多余页面后重试，"
                             "也可以直接用自动识别。rc=%s" % rc)
        raise ValueError(info.get("error") or "点选失败（SAM 没有返回结果）")
    prev_b64 = ""
    try:
        prev_b64 = base64.b64encode(prev_path.read_bytes()).decode("ascii")
    except OSError:
        pass
    log("[matte] sam-point ok area=%s score=%s %.1fs" % (info.get("area"), info.get("score"), time.time() - t0))
    return {"ok": True, "mask_id": mid, "area": info.get("area"),
            "score": info.get("score"), "points": info.get("points"),
            "width": info.get("w"), "height": info.get("h"),
            "preview": ("data:image/jpeg;base64," + prev_b64) if prev_b64 else ""}


def pil_to_b64(img, fmt="PNG"):
    buf = io.BytesIO()
    img.save(buf, format=fmt)
    return base64.b64encode(buf.getvalue()).decode("ascii")


def cutout_image(body):
    img = decode_image(body)
    out = remove_bg_pil(img)
    return {"ok": True, "image_b64": pil_to_b64(out), "format": "png",
            "width": out.width, "height": out.height}


def run_ffmpeg(args, timeout=3600):
    cmd = [str(FFMPEG), "-y", "-hide_banner", "-loglevel", "error"] + args
    # 输出直接写日志文件而非管道：capture_output 的大输出/长任务在 Windows
    # 上偶发与 onnxruntime CUDA 上下文共存时的原生崩溃，写文件更稳。
    try:
        with open(LOG_PATH, "a", encoding="utf-8") as lf:
            lf.write("[ffmpeg] " + " ".join(cmd[1:]) + "\n")
            lf.flush()
            return subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=lf,
                                  timeout=timeout)
    except subprocess.TimeoutExpired:
        raise RuntimeError("ffmpeg 超时")


def has_audio_stream(path):
    """判断源视频是否真有音轨；无音轨就跳过整片 remux。

    之前无论有没有音频都会生成一个 36MB 的 _audio.mov 再替换，纯属多一次
    整文件读写。ffprobe 不在时按“有音频”处理，保持原逻辑安全。
    """
    if not FFPROBE.exists():
        return True
    try:
        r = subprocess.run(
            [str(FFPROBE), "-v", "error", "-select_streams", "a:0",
             "-show_entries", "stream=index", "-of", "csv=p=0", str(path)],
            capture_output=True, text=True, timeout=30,
            encoding="utf-8", errors="ignore",
        )
        return r.returncode == 0 and bool(r.stdout.strip())
    except Exception:
        return True


def _matte_frames_u2net(frames, job):
    """旧路径：u2net 逐帧独立抠图（线程池并发）。回退用。"""
    import numpy as np  # noqa: F401（保持依赖一致）
    workers = max(1, min(8, int(CFG.get("workers") or 3)))
    total = len(frames)
    job["total"] = total
    job["stage"] = "matte"
    job["percent"] = 0

    def _matte_one(fp):
        im = Image.open(fp).convert("RGBA")
        out = remove_bg_pil(im)
        out.save(fp)

    done_n = 0
    with ThreadPoolExecutor(max_workers=workers) as ex:
        futs = {ex.submit(_matte_one, fp): fp for fp in frames}
        for fut in as_completed(futs):
            fut.result()
            done_n += 1
            job["done"] = done_n
            job["percent"] = int(round(done_n * 90.0 / max(1, total)))


def cutout_video_task(job):
    """逐帧抠图 -> ffmpeg 合成 WebM(alpha)。在后台线程执行。"""
    global _LAST_ACTIVITY
    jid = job["id"]
    src = job["src"]
    _LAST_ACTIVITY = time.time()
    # 第二个视频任务先在 queued 状态等锁；避免两份 MatAnyone2 同时抢 8GB 显存。
    job["stage"] = "queued"
    _VIDEO_RUN_LOCK.acquire()
    try:
        # force_video 只在任务没带参数时才按服务端配置强制（界面选的值优先）
        if CFG.get("force_video") and not (job.get("fps") or job.get("scale")):
            # 质量优先：前端默认传 30fps/1280；服务端仍可强制按本配置输出，
            # 避免后续有人改前端参数后把 720p 素材又降成 512×288。
            fps = max(1, min(30, int(CFG["video_fps"])))
            scale = max(256, min(1920, int(CFG["video_scale"])))
        else:
            fps = max(1, min(30, int(job.get("fps") or CFG["video_fps"])))
            scale = max(256, min(1920, int(job.get("scale") or CFG["video_scale"])))
        alpha_q = job.get("alpha_quality") or CFG["alpha_quality"]
        if alpha_q not in ("low", "high"):
            alpha_q = "low"

        frames_dir = OUT_DIR / (jid + "_frames")
        frames_dir.mkdir(parents=True, exist_ok=True)
        job["stage"] = "extract"
        job["percent"] = 0

        # 1) 用 ffmpeg 抽帧并缩放
        pattern = str(frames_dir / "f_%05d.png")
        r = run_ffmpeg([
            "-i", str(src),
            # -2：高度按偶数取整。原先 -1 会得到 720x405 这类奇数高度，
            # H.264(yuv420p) 要求宽高均为偶数，绿幕 MP4 会因为
            # "height not divisible by 2" 编译不了、被静默丢弃。
            "-vf", f"fps={fps},scale={scale}:-2:flags=lanczos",
            pattern,
        ], timeout=1800)
        if r.returncode != 0:
            raise RuntimeError("抽帧失败，详见 matte_server.log 中 [ffmpeg] 段")
        frames = sorted(frames_dir.glob("f_*.png"))
        if not frames:
            raise RuntimeError("没有抽到任何帧")
        total = len(frames)
        job["status"] = "processing"
        job["total"] = total
        job["done"] = 0

        # 2) 抠像：MatAnyone2（软 alpha + 短段重锚定）；RVM 保留为回退
        video_model = (job.get("video_model") or CFG.get("video_model") or "matanyone2").lower()
        if video_model == "matanyone2":
            job["stage"] = "load"
            job["percent"] = 0
            job["done"] = 0
            log("[matanyone2] loading model ...")
            try:
                from matanyone2_matte import matte_video_matanyone2
                matte_video_matanyone2(frames, job, CFG, get_session, log)
            except Exception as e:
                log("[matanyone2] failed, fallback to rvm:", str(e)[:300])
                job["done"] = 0
                try:
                    remove_bg_video_rvm(frames_dir, frames, job)
                except Exception as e2:
                    log("[rvm] fallback failed, fallback to u2net:", str(e2)[:200])
                    job["done"] = 0
                    _matte_frames_u2net(frames, job)
        elif video_model == "rvm":
            try:
                remove_bg_video_rvm(frames_dir, frames, job)
            except Exception as e:
                log("[rvm] failed, fallback to u2net:", str(e)[:200])
                job["done"] = 0
                _matte_frames_u2net(frames, job)
        else:
            _matte_frames_u2net(frames, job)

        # 3) 双格式输出：MatAnyone2 的回调会把 90–100 用完，进入编码时先压回
        # 99，避免 UI 在最后的 ProRes/绿幕合成阶段提前显示 100% 像“卡住”。
        job["stage"] = "encode"
        job["percent"] = 99
        # 3a) ProRes 4444 MOV：alpha 通道完整，AE/PR 直接可用。
        # （此 ffmpeg 的 VP9 编码会把 yuva420p 降级成 yuv420p 丢透明，故不用 WebM/MP4-alpha。）
        # -threads 0：启用 slice 级多线程编码，合成阶段可吃满多核（数倍提速）。
        result = OUT_DIR / (jid + ".mov")
        r = run_ffmpeg([
            "-framerate", str(fps),
            "-i", str(frames_dir / "f_%05d.png"),
            "-c:v", "prores_ks",
            "-profile:v", "4444",
            "-pix_fmt", "yuva444p10le",
            "-alpha_bits", "16",
            "-threads", "0",
            str(result),
        ], timeout=3600)
        if r.returncode != 0 or not result.exists():
            raise RuntimeError("合成失败，详见 matte_server.log 中 [ffmpeg] 段")

        # 3a-2) 回填原音轨：ProRes 4444 容器支持 PCM，-c:v copy 不会破坏 alpha。
        # 否则 AE/PR 里只有画面没有声音，还得手动对轨。无音轨则直接跳过 remux。
        audio_tmp = OUT_DIR / (jid + "_audio.mov")
        if not has_audio_stream(src):
            log("[matte] 源视频无音轨，跳过音频回填")
        else:
            try:
                r = run_ffmpeg([
                    "-i", str(result),
                    "-i", str(src),
                    "-map", "0:v:0", "-map", "1:a?",
                    "-c:v", "copy", "-c:a", "pcm_s16le",
                    "-shortest",
                    str(audio_tmp),
                ], timeout=1800)
                if r.returncode == 0 and audio_tmp.exists():
                    result.unlink(missing_ok=True)
                    audio_tmp.replace(result)
                else:
                    audio_tmp.unlink(missing_ok=True)
            except Exception as e:
                audio_tmp.unlink(missing_ok=True)
                log("[matte] 音轨回填失败（画面不受影响）:", str(e)[:200])

        # 3b) 绿幕 MP4：H.264 + 纯绿底合成。MP4(H.264) 无法存透明通道，
        #     绿幕版可直接播放预览，OBS/剪映/PR 用色度键一键抠掉绿色即可叠加。
        mp4 = OUT_DIR / (jid + "_绿幕.mp4")
        try:
            with Image.open(frames[0]) as im0:
                w0, h0 = im0.size
            r2 = run_ffmpeg([
                "-framerate", str(fps),
                "-i", str(frames_dir / "f_%05d.png"),
                "-f", "lavfi", "-i", "color=c=0x00B140:s=%dx%d:r=%d" % (w0, h0, fps),
                "-filter_complex",
                "[1:v][0:v]overlay=shortest=1:format=auto,"
                "scale=trunc(iw/2)*2:trunc(ih/2)*2,format=yuv420p[v]",
                "-map", "[v]",
                "-c:v", "libx264", "-preset", "fast", "-crf", "20",
                "-threads", "0",
                str(mp4),
            ], timeout=1800)
            if r2.returncode == 0 and mp4.exists() and has_audio_stream(src):
                # 绿幕版也把原音轨带上，剪映/PR 里丢进时间线就能直接剪，
                # 不用再单独对一条音频。
                muxed = OUT_DIR / (jid + "_绿幕_a.mp4")
                r3 = run_ffmpeg([
                    "-i", str(mp4), "-i", str(src),
                    "-map", "0:v:0", "-map", "1:a?",
                    "-c:v", "copy", "-c:a", "aac", "-b:a", "192k",
                    "-shortest", str(muxed),
                ], timeout=1800)
                if r3.returncode == 0 and muxed.exists() and muxed.stat().st_size > 1024:
                    mp4.unlink(missing_ok=True)
                    muxed.replace(mp4)
                else:
                    muxed.unlink(missing_ok=True)
                    log("[matte] 绿幕 MP4 音轨回填失败（画面不受影响）")
            if r2.returncode != 0 or not mp4.exists():
                mp4.unlink(missing_ok=True)
                mp4 = None
                job["mp4_error"] = (r2.stderr or "")[-300:] or "ffmpeg 返回 %s" % r2.returncode
                log("[matte] 绿幕 MP4 合成失败:", job["mp4_error"][-160:])
        except Exception as e:
            log("[matte] MP4 绿幕输出失败（MOV 不受影响）:", str(e)[:200])
            mp4 = None

        # 状态先翻转、结果先登记：帧文件清理改为后台异步执行。
        # （同步 unlink 在 Windows 上偶发阻塞数分钟/崩溃，两次大任务均卡死在
        #  清理循环，故不再阻塞主流程；残留目录由启动时兜底清理。）
        job["status"] = "succeeded"
        job["stage"] = "done"
        job["percent"] = 100
        # path 含中文（如 D:/桌面/...）必须 URL 编码，否则客户端 urlopen 抛 ASCII 编码错误
        job["url"] = "/file?path=" + quote(str(result).replace("\\", "/"))
        job["size"] = result.stat().st_size
        job["result_path"] = str(result)
        if mp4 is not None:
            job["mp4_url"] = "/file?path=" + quote(str(mp4).replace("\\", "/"))
            job["mp4_path"] = str(mp4)
            job["mp4_size"] = mp4.stat().st_size
        log(f"[matte] {jid} done: {result.name} {job['size']} bytes"
            + (" + 绿幕MP4" if mp4 is not None else ""))

        def _cleanup_frames():
            # 一次 rmtree 走完（目录遍历在 C 层），比逐个 unlink 快一个数量级：
            # 3 万帧时逐文件删除在 Windows 上要几十秒，每帧还要付一次 Python 调用。
            # frames 全部来自 frames_dir.glob("f_*.png")，整目录删掉与逐个删等价；
            # 有文件被占用而删不掉时，同样留给下次启动兜底清理。
            shutil.rmtree(frames_dir, ignore_errors=True)
        threading.Thread(target=_cleanup_frames, daemon=True).start()
    except Exception as e:
        job["status"] = "failed"
        job["stage"] = "failed"
        job["error"] = str(e)[:800]
        log(f"[matte] {jid} failed:", job["error"])
    finally:
        _VIDEO_RUN_LOCK.release()
        _LAST_ACTIVITY = time.time()
        # 任务结束统一回收：Python 堆 + CUDA 缓存都还掉，否则下一次任务是在
        # 已经吃掉 4GB 的进程上起步的。
        try:
            gc.collect()
            _free_gpu_cache()
            trim_jobs()
        except Exception as e:
            log("[mem] post-job cleanup failed:", str(e)[:200])


MAX_BODY_BYTES = 256 * 1024 * 1024    # 256 MiB：image_b64 里要装得下大图
MAX_DRAIN_BYTES = 512 * 1024 * 1024   # 超限但还不算离谱时先读掉再回 413

# 只允许本机工作台来源。本服务没有任何鉴权，唯一能挡住「任意网页把本机当成
# 免费抠图/文件读取服务」的就是 CORS：以前回 ACAO:* + OPTIONS 200，等于对
# 全网开放（firefox/safari 不做 Private Network Access 拦截）。
_LOOPBACK_ORIGIN_RE = re.compile(r"^http://(?:127\.0\.0\.1|localhost|\[::1\])(?::\d+)?$")


def _origin_ok(origin):
    return bool(origin) and bool(_LOOPBACK_ORIGIN_RE.match(str(origin)))


def _host_ok(host):
    """防 DNS rebinding：Host 必须指向本机。"""
    host = (host or "").strip().lower()
    if not host:
        return False
    if host.startswith("["):                      # IPv6 字面量 [::1]:port
        name = host.split("]", 1)[0] + "]"
    else:
        name = host.rsplit(":", 1)[0] if ":" in host else host
    return name in ("127.0.0.1", "localhost", "[::1]", "::1")


class Handler(BaseHTTPRequestHandler):
    def log_message(self, fmt, *args):
        log("[http] " + (fmt % args))

    def _cors(self):
        """按来源白名单下发 CORS 头；非法来源一个头都不给（浏览器即拦截）。"""
        origin = self.headers.get("Origin")
        if _origin_ok(origin):
            return {"Access-Control-Allow-Origin": origin, "Vary": "Origin"}
        return {}

    def _send(self, code, obj, raw=False, close=False):
        if raw:
            body = obj
            ctype = "application/octet-stream"
        else:
            body = json.dumps(obj, ensure_ascii=False).encode("utf-8")
            ctype = "application/json; charset=utf-8"
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        if close:
            # 明确告知客户端本条之后连接关闭；否则对端可能还在写请求体，
            # 我们直接关 socket 会让它收到 RST（Windows 10053）而不是这条响应。
            self.close_connection = True
            self.send_header("Connection", "close")
        for k, v in self._cors().items():
            self.send_header(k, v)
        self.send_header("X-Content-Type-Options", "nosniff")
        self.end_headers()
        self.wfile.write(body)

    def _drain(self, remaining, timeout=5.0):
        """把没读完的请求体读掉丢弃，避免关连接时给客户端发 RST。

        必须限时：对端声明了很大的 Content-Length 却慢慢发（或干脆不发），
        无限等待会把处理线程一直钉住。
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

    def _deny_cross_site(self):
        """Host 校验：挡掉恶意网页用重绑定域名访问本机服务。"""
        if not _host_ok(self.headers.get("Host")):
            self._send(403, {"ok": False, "error": "非法 Host"})
            return True
        return False

    def do_OPTIONS(self):
        origin = self.headers.get("Origin")
        if not _origin_ok(origin):
            return self._send(403, {"ok": False, "error": "来源不被允许"})
        self.send_response(204)
        self.send_header("Content-Length", "0")
        for k, v in self._cors().items():
            self.send_header(k, v)
        self.send_header("Access-Control-Allow-Headers", "Content-Type")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.end_headers()

    def do_GET(self):
        if self._deny_cross_site():
            return
        u = urlparse(self.path)
        path = u.path.rstrip("/") or "/"
        if path == "/health":
            return self._send(200, {"ok": True, "service": "local-matte",
                                    "model": CFG["model"], "jobs": len(JOBS)})
        if path == "/file":
            q = parse_qs(u.query)
            pstr = q.get("path", [""])[0]
            p = Path(unquote(pstr)) if pstr else None
            if not p or not p.is_file() or OUT_DIR.resolve() not in p.resolve().parents:
                return self._send(404, {"error": "file not found"})
            # 流式发送：ProRes 4444 成片动辄几个 GB，read_bytes() 会把整片读进内存
            size = p.stat().st_size
            self.send_response(200)
            self.send_header("Content-Type", "application/octet-stream")
            self.send_header("Content-Length", str(size))
            for k, v in self._cors().items():
                self.send_header(k, v)
            self.send_header("X-Content-Type-Options", "nosniff")
            self.end_headers()
            try:
                with p.open("rb") as fp:
                    while True:
                        chunk = fp.read(1 << 20)
                        if not chunk:
                            break
                        self.wfile.write(chunk)
            except (BrokenPipeError, ConnectionResetError, OSError):
                pass
            return
        if path.startswith("/remove-bg-video/"):
            jid = path.rsplit("/", 1)[-1]
            job = JOBS.get(jid)
            if not job:
                return self._send(404, {"ok": False, "error": "unknown job"})
            out = {"ok": True, "id": jid, "status": job["status"],
                   "done": job.get("done", 0), "total": job.get("total", 0),
                   "percent": job.get("percent", 0), "stage": job.get("stage"),
                   "url": job.get("url"), "size": job.get("size"),
                   "local_path": job.get("result_path"),
                   "mp4_url": job.get("mp4_url"),
                   "mp4_size": job.get("mp4_size"),
                   "mp4_error": job.get("mp4_error"),
                   "local_mp4_path": job.get("mp4_path")}
            if job["status"] == "failed":
                out["error"] = job.get("error")
            return self._send(200, out)
        return self._send(404, {"error": "not found", "path": path})

    def do_POST(self):
        if self._deny_cross_site():
            return
        u = urlparse(self.path)
        path = u.path.rstrip("/") or "/"
        try:
            length = int(self.headers.get("Content-Length", "0") or 0)
        except (TypeError, ValueError):
            return self._send(400, {"ok": False, "error": "invalid Content-Length"})
        # 负数会让 rfile.read(-1) 一直读到连接关闭，固定住处理线程；先挡掉。
        if length < 0:
            return self._send(400, {"ok": False, "error": "invalid Content-Length"}, close=True)
        if length > MAX_BODY_BYTES:
            if length <= MAX_DRAIN_BYTES:
                self._drain(length)
            return self._send(413, {"ok": False, "error": "请求体过大"}, close=True)
        raw = self.rfile.read(length) if length else b"{}"
        try:
            body = json.loads(raw.decode("utf-8"))
        except Exception:
            return self._send(400, {"ok": False, "error": "invalid JSON"})
        if path == "/remove-bg":
            try:
                return self._send(200, cutout_image(body))
            except ValueError as e:
                # 入参问题（非法 base64 / 超尺寸图 / 路径不合法）走 400，
                # 别和真正的服务端故障混成 500，前端也能给出准确提示。
                return self._send(400, {"ok": False, "error": str(e)[:600]})
            except Exception as e:
                return self._send(500, {"ok": False, "error": str(e)[:600]})
        if path == "/sam-point":
            try:
                return self._send(200, sam_point_mask(body))
            except ValueError as e:
                return self._send(400, {"ok": False, "error": str(e)})
            except Exception as e:
                return self._send(500, {"ok": False, "error": str(e)[:600]})
        if path == "/remove-bg-video":
            pstr = str(body.get("path") or "")
            src = safe_path(pstr)
            if not src:
                return self._send(400, {"ok": False, "error": "视频路径不合法（只接受工具工作目录内的文件），请先上传到素材列表"})
            if FFMPEG.exists() is False:
                # 具体路径只写日志，不回给调用方（避免把本机目录结构告诉外部页面）
                log("[matte] ffmpeg missing:", FFMPEG)
                return self._send(500, {"ok": False, "error": "ffmpeg 不存在，请确认发布包完整"})
            jid = uuid.uuid4().hex[:16]
            try:
                cleanup_old_jobs()
            except Exception as e:
                log("[matte] cleanup old jobs failed:", str(e)[:200])
            job = {"id": jid, "src": str(src), "status": "queued",
                   "fps": body.get("fps"), "scale": body.get("scale"),
                   "alpha_quality": body.get("alpha_quality"),
                   "video_model": body.get("video_model"), "rvm_model": body.get("rvm_model"),
                   "point_mask": body.get("point_mask"),
                   "done": 0, "total": 0,
                   "percent": 0, "stage": "queued",
                   "created": time.time()}
            pm = job.get("point_mask")
            if pm:
                pm_path = OUT_DIR / str(pm)
                if re.match(r"^pt_[0-9a-f]{12}\.png$", str(pm)) and pm_path.is_file():
                    job["point_mask"] = str(pm_path)
                    log("[matte] job %s use point mask %s" % (jid, pm))
                else:
                    log("[matte] job %s point mask invalid, fallback to auto" % jid)
                    job["point_mask"] = None
            with JOBS_LOCK:
                JOBS[jid] = job
            threading.Thread(target=cutout_video_task, args=(job,), daemon=True).start()
            return self._send(200, {"ok": True, "id": jid, "status": "queued"})
        return self._send(404, {"ok": False, "error": "not found", "path": path})


def main():
    load_cfg()
    # 启动兜底：清理上次运行遗留的帧目录和过期（>24h）结果文件
    def _startup_cleanup():
        import time as _t
        now = _t.time()
        for d in OUT_DIR.glob("*_frames"):
            for fp in d.glob("*.png"):
                try:
                    fp.unlink()
                except OSError:
                    pass
            try:
                d.rmdir()
            except OSError:
                pass
        for f in list(OUT_DIR.glob("*.mov")) + list(OUT_DIR.glob("*_绿幕.mp4")):
            try:
                if now - f.stat().st_mtime > 86400:
                    f.unlink()
            except OSError:
                pass
    threading.Thread(target=_startup_cleanup, daemon=True).start()
    threading.Thread(target=idle_reaper, daemon=True).start()
    print("=" * 58)
    print("  AI 抠图 / 抠视频人物服务 (MatAnyone2 · 本地开源)")
    print("=" * 58)
    print(f"  监听  : http://127.0.0.1:{CFG['port']}")
    print(f"  图片模型: {CFG['model']} (rembg, Apache-2.0)")
    print(f"  视频模型: {CFG.get('video_model', 'matanyone2')}")
    print(f"  ffmpeg: {FFMPEG}")
    print("  接口  : POST /remove-bg  ·  POST /remove-bg-video")
    print("=" * 58)
    log("server start, port", CFG["port"], "model", CFG["model"])
    srv = ThreadingHTTPServer(("127.0.0.1", int(CFG["port"])), Handler)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        log("server stopped")


if __name__ == "__main__":
    main()
