# -*- coding: utf-8 -*-
"""FrameLift Studio 专业层（3.0.32）

对标 Topaz Video AI / Flowframes 补齐的四块能力，全部用 ffmpeg + numpy
实现，不依赖编译过的 ai_upscale_interpolate.pyc，因此可以独立测试：

· scene_cuts()      场景切点检测（转场保护的前置）
· split_by_scene()  按切点把源拆段 → 每段单独跑引擎 → 无跨界插帧拼接
· temporal_post()   多帧时域一致性滤波（闪烁压制 + 细节回补）
· master_encode()   母版编码：FFV1 无损 / ProRes 4444（带 Alpha）/ 10bit HEVC
· detect_holds()    动漫一拍二 / 一拍三 检测（真实帧距，用于按 hold 重映射）
· flicker_score()   闪烁指标，可直接量化上面两项的收益

这里的函数都是「纯函数式」：给路径、给参数、返回结果 dict，不碰全局 JOBS，
上层（ui_server 的任务线程）负责报进度。
"""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import tempfile
import time
from pathlib import Path

# ------------------------------------------------- numpy 探测与转包
# 7860 的本地服务壳只带标准库，主进程可能没有 numpy。体检 / 重复帧 / 时序一致
# 这三个函数必须用 numpy，所以本进程算不了时就把活整包扔给随包的
# torch_interp\python\python.exe（3.13 + numpy），算完读回 JSON。
_PK = Path(__file__).resolve().parent
_NP_STATE = {"ok": None, "py": False}


def _numpy_ok():
    if _NP_STATE["ok"] is None:
        try:
            import numpy  # noqa: F401
            _NP_STATE["ok"] = True
        except Exception:
            _NP_STATE["ok"] = False
    return bool(_NP_STATE["ok"])


def _np_python():
    """找一个带 numpy 的解释器；随包的 torch_interp\\python 一定有。"""
    if _NP_STATE["py"] is False:
        cands = [_PK / "torch_interp" / "python" / "python.exe",
                 _PK / "python.exe",
                 _PK / "python" / "python.exe"]
        found = ""
        for c in cands:
            if Path(c).is_file():
                found = str(c)
                break
        if not found:
            import shutil as _sh
            g = _sh.which("python") or ""
            found = g if g and "WindowsApps" not in g else ""
        _NP_STATE["py"] = found
    return _NP_STATE["py"] or ""


def _need_delegate():
    """本进程没 numpy、又不在转包子进程里 → 把活扔出去。"""
    if os.environ.get("FL_PRO_NP_CHILD"):
        return False
    return not _numpy_ok()


def _json_default(o):
    if isinstance(o, Path):
        return str(o)
    try:
        return float(o)
    except Exception:
        return str(o)


def _delegate(fn, kw):
    """把一次计算转包给带 numpy 的解释器，结果以 JSON 读回。"""
    exe = _np_python()
    if not exe:
        return {"ok": False,
                "error": "本机找不到带 numpy 的 Python（体检需要它算画面统计量）"}
    script = _PK / "fl_pro_np.py"
    if not script.is_file():
        return {"ok": False, "error": "缺 fl_pro_np.py（体检算不了，文件没随包）"}
    payload = json.dumps({"fn": fn, "kw": kw}, ensure_ascii=False, default=_json_default)
    env = dict(os.environ)
    env["FL_PRO_NP_CHILD"] = "1"
    env["PYTHONIOENCODING"] = "utf-8"
    try:
        p = subprocess.run([exe, str(script)], input=payload.encode("utf-8"),
                           stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                           timeout=3600, env=env)
    except Exception as e:                                     # noqa: BLE001
        return {"ok": False, "error": "转包失败：%s" % (str(e)[:200],)}
    out = (p.stdout or b"").decode("utf-8", "replace").strip()
    if out:
        try:
            return json.loads(out)
        except Exception:
            pass
    err = (p.stderr or b"").decode("utf-8", "replace").strip()
    return {"ok": False, "error": ("转包执行失败：" + (err or "无输出"))[:400]}


# ---------------------------------------------------------------- 基础工具

def _run(cmd, cwd=None, timeout=7200, tail=4000):
    """跑一条外部命令，返回 (rc, stdout+stderr 尾部)。"""
    try:
        p = subprocess.run([str(c) for c in cmd], cwd=str(cwd) if cwd else None,
                           stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                           timeout=timeout, creationflags=0)
        out = (p.stdout or b"").decode("utf-8", "replace")
        return p.returncode, out[-tail:]
    except subprocess.TimeoutExpired:
        return -9, "timeout"
    except Exception as e:                                    # noqa: BLE001
        return -1, str(e)[:500]


HDR_TRANSFERS = ("smpte2084", "arib-std-b67")


def _hdr_side(v, key):
    """从 ffprobe 的 side_data_list 里捞 HDR 元数据（拿不到就返回空串）。"""
    for sd in (v.get("side_data_list") or []):
        name = str(sd.get("side_data_type") or "")
        if key.lower() in name.lower():
            parts = [f"{k}={sd[k]}" for k in sorted(sd) if k != "side_data_type"]
            return ", ".join(parts)
    return ""


def is_hdr(meta):
    """PQ(2084) / HLG(arib-std-b67) 或 BT.2020 都算 HDR 素材。"""
    if not meta:
        return False
    trc = str(meta.get("color_transfer") or "").lower()
    prim = str(meta.get("color_primaries") or "").lower()
    return ("smpte2084" in trc) or ("arib-std-b67" in trc) or ("bt2020" in prim)


def hdr_label(meta):
    trc = str(meta.get("color_transfer") or "").lower()
    if "smpte2084" in trc:
        return "HDR10 / PQ"
    if "arib-std-b67" in trc:
        return "HLG"
    if is_hdr(meta):
        return "宽色域 BT.2020"
    return "SDR"


def color_tag_args(meta):
    """把源片色彩标签原样打到输出上，避免播放器按 BT.709 猜。"""
    a = []
    if meta.get("color_primaries"):
        a += ["-color_primaries", str(meta["color_primaries"])]
    if meta.get("color_transfer"):
        a += ["-color_trc", str(meta["color_transfer"])]
    if meta.get("color_space"):
        a += ["-colorspace", str(meta["color_space"])]
    if meta.get("color_range"):
        a += ["-color_range", str(meta["color_range"])]
    return a


def tonemap_chain(peak=100.0, algo="hable", out_fmt="yuv420p"):
    """HDR → SDR 的正确做法：线性化 → 色调映射 → 回 BT.709 电视范围。

    out_fmt 跟着下游走：直接编码用 yuv420p，走抽帧（PNG/JPG）就用 rgb24。
    """
    return ("zscale=t=linear:npl=%g,format=gbrpf32le,"
            "zscale=p=bt709,tonemap=%s:desat=0,"
            "zscale=t=bt709:m=bt709:r=tv,format=%s" % (float(peak), algo, out_fmt))


def probe(path, ffprobe):
    """最小 ffprobe：宽高 / 帧率 / 时长 / 帧数 / 是否带音轨 / 像素格式。"""
    cmd = [ffprobe, "-v", "error", "-print_format", "json",
           "-show_streams", "-show_format", str(path)]
    try:
        # 单独调 subprocess：走 _run 会被 tail 截断，JSON 一断就整份解析失败
        p = subprocess.run([str(c) for c in cmd], stdout=subprocess.PIPE,
                           stderr=subprocess.PIPE, timeout=120)
        out = (p.stdout or b"").decode("utf-8", "replace")
    except Exception:                                          # noqa: BLE001
        return {}
    try:
        j = json.loads(out) if out.strip().startswith("{") else {}
    except Exception:                                          # noqa: BLE001
        return {}
    v = next((s for s in j.get("streams", []) if s.get("codec_type") == "video"), {})
    if not v:
        return {}
    num, den = (v.get("avg_frame_rate") or "0/1").split("/")[:2]
    try:
        fps = float(num) / float(den) if float(den) else 0.0
    except Exception:                                          # noqa: BLE001
        fps = 0.0
    return {
        "w": int(v.get("width") or 0), "h": int(v.get("height") or 0),
        "fps": round(fps, 4),
        "pix_fmt": v.get("pix_fmt") or "",
        "frames": int(v.get("nb_frames") or 0),
        "duration": float(j.get("format", {}).get("duration") or 0),
        "has_audio": any(s.get("codec_type") == "audio" for s in j.get("streams", [])),
        "has_alpha": "a" in str(v.get("pix_fmt") or ""),
        "bit_depth": int(v.get("bits_per_raw_sample") or 8) if str(v.get("bits_per_raw_sample") or "").isdigit() else 8,
        # 色彩信息：以前一概不读，HDR 素材被当 SDR 处理，输出色域/传递函数全错。
        "color_primaries": str(v.get("color_primaries") or ""),
        "color_transfer": str(v.get("color_transfer") or ""),
        "color_space": str(v.get("color_space") or ""),
        "color_range": str(v.get("color_range") or ""),
        "max_cll": _hdr_side(v, "Content light level"),
        "master_display": _hdr_side(v, "Mastering display"),
    }


# ---------------------------------------------------------------- 场景切点

def scene_cuts(src, ffmpeg, thresh=0.30, max_cuts=400):
    """返回切点列表（秒）。thresh 越大越保守：0.30 对应「硬切」，0.15 连快速摇镜都会切。"""
    th = max(0.05, min(0.9, float(thresh)))
    cmd = [ffmpeg, "-hide_banner", "-nostdin", "-i", str(src),
           "-filter:v", "select='gt(scene,%.3f)',showinfo" % th,
           "-an", "-f", "null", "-"]
    rc, out = _run(cmd, timeout=1800)
    cuts = []
    for m in re.finditer(r"pts_time:([0-9]+\.[0-9]+)", out):
        t = round(float(m.group(1)), 3)
        if not cuts or t - cuts[-1] > 0.08:
            cuts.append(t)
        if len(cuts) >= max_cuts:
            break
    return cuts


def split_segments(src, out_dir, cuts, ffmpeg, meta, max_seg=40.0):
    """用 -c copy 分段；任一段失败时返回空列表，避免拼出缺段成片。

    调用方把空列表当作不可分段并回退整片处理。
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    dur = float(meta.get("duration") or 0)
    pts = [0.0] + sorted(c for c in cuts if 0.15 < c < dur - 0.15) + [dur]
    merged = [pts[0]]
    for t in pts[1:]:
        if t - merged[-1] < 1.2:
            continue
        merged.append(t)
    if merged[-1] < dur:
        merged.append(dur)
    segs = []
    for i in range(len(merged) - 1):
        a, b = merged[i], merged[i + 1]
        while b - a > max_seg:
            segs.append((a, a + max_seg))
            a += max_seg
        if b - a > 0.15:
            segs.append((a, b))
    files = []
    for i, (a, b) in enumerate(segs):
        f = out_dir / ("seg_%03d.mp4" % i)
        cmd = [ffmpeg, "-hide_banner", "-nostdin", "-y", "-loglevel", "error",
               "-ss", "%.3f" % a, "-i", str(src), "-t", "%.3f" % (b - a),
               "-c", "copy", "-avoid_negative_ts", "make_zero", str(f)]
        rc, out = _run(cmd, timeout=900)
        if rc == 0 and f.is_file() and f.stat().st_size > 1024:
            files.append((f, a, b - a))
        else:
            # 分段列表必须完整；返回已经成功的前几段会让调用方误以为
            # 可以拼接，最终静默丢掉切割失败的区间。
            return []
    return files


def concat_segments(files, out, ffmpeg, work_dir, reencode=False):
    """拼接分段产物。默认尝试 -c copy，失败自动重编码兜底。"""
    work_dir = Path(work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)
    lst = work_dir / "concat.txt"
    lst.write_text("\n".join("file '%s'" % str(Path(f).as_posix()) for f in files),
                   encoding="utf-8")
    cmd = [ffmpeg, "-hide_banner", "-nostdin", "-y", "-loglevel", "error",
           "-f", "concat", "-safe", "0", "-i", str(lst), "-c", "copy", str(out)]
    rc, _ = _run(cmd, timeout=3600)
    if rc == 0 and Path(out).is_file() and Path(out).stat().st_size > 1024:
        return True
    cmd = [ffmpeg, "-hide_banner", "-nostdin", "-y", "-loglevel", "error",
           "-f", "concat", "-safe", "0", "-i", str(lst),
           "-c:v", "libx264", "-crf", "16", "-preset", "veryfast", str(out)]
    rc, _ = _run(cmd, timeout=7200)
    return rc == 0 and Path(out).is_file()


# ---------------------------------------------------------------- 时序一致性

def temporal_post(src, dst, ffmpeg, ffprobe, strength=0.5, sharpen=0.35,
                  crf=16, keep_audio=True):
    """多帧时域一致性：hqdn3d(时间项) + tmix(1-2-1 三帧加权) 得到平滑版，再与原片混合。

    为什么要「混合」而不是直接上重滤波：纯时域平均对静止/慢速镜头效果极好，
    但快速运动会糊。混合系数 m 随强度线性上升（0.15~0.85），既能把逐帧跳变
    压下去，又保留运动锐度；末尾 unsharp 把被平均掉的细节补回来。

    不吃显存、不看显卡型号，纯 CPU 滤镜；代价约为素材时长的 0.5~0.9 倍。
    """
    s = max(0.0, min(1.0, float(strength)))
    t = 2.0 + 14.0 * s                       # hqdn3d 时间强度 2~16
    m = round(min(0.85, 0.15 + 0.70 * s), 3)
    sh = max(0.0, min(1.5, float(sharpen)))
    chain = ("split=2[o][p];[p]hqdn3d=2:2:%.1f:%.1f,tmix=frames=3:weights='1 2 1'[q];"
             "[o][q]blend=all_expr='A*%.3f+B*%.3f'" % (t, t, 1.0 - m, m))
    if sh > 0:
        chain += ",unsharp=5:5:%.2f:5:5:0.0" % sh
    cmd = [ffmpeg, "-hide_banner", "-nostdin", "-y", "-loglevel", "error",
           "-i", str(src), "-filter_complex", chain,
           "-c:v", "libx264", "-preset", "medium", "-crf", str(int(crf)),
           "-pix_fmt", "yuv420p"]
    if keep_audio:
        cmd += ["-c:a", "copy"]
    cmd += ["-movflags", "+faststart", str(dst)]
    rc, out = _run(cmd, timeout=10800)
    if rc != 0 or not Path(dst).is_file():
        return {"ok": False, "error": out[-300:]}
    m2 = probe(dst, ffprobe)
    return {"ok": True, "path": str(dst), "temporal_frames": round(t, 1),
            "mix": m, "size_mb": round(Path(dst).stat().st_size / 1e6, 2), "meta": m2}


def flicker_score(path, ffmpeg, ffprobe, max_frames=600, width=320):
    """闪烁指标：逐像素「时间二阶差分」的均值。

    为什么不用「每帧锐度的标准差」：那个量被运动和画面内容主导，压闪烁时
    反而可能变大（空间去噪把锐度拉平）。真正的闪烁是同一像素在相邻帧之间
    来回跳，数学上就是 I[t+1]-2I[t]+I[t-1] 大；平滑运动在这个量上很小，
    所以它只对「跳变」敏感。

    返回 flicker（0~255 灰度尺度上的平均跳变量）与 flicker_pct（相对空间
    梯度归一化，便于跨素材比较），两者都是越小越稳。
    """
    if _need_delegate():
        return _delegate("flicker_score", dict(
            path=str(path), ffmpeg=str(ffmpeg), ffprobe=str(ffprobe),
            max_frames=int(max_frames), width=int(width)))
    import numpy as np
    meta = probe(path, ffprobe)
    if not meta.get("w"):
        return {}
    w = min(width, meta["w"])
    h = max(2, int(round(meta["h"] * w / meta["w"] / 2)) * 2)
    cmd = [ffmpeg, "-hide_banner", "-nostdin", "-loglevel", "error", "-i", str(path),
           "-vf", "scale=%d:%d,format=gray" % (w, h), "-f", "rawvideo", "-"]
    try:
        pr = subprocess.run([str(c) for c in cmd], stdout=subprocess.PIPE,
                            stderr=subprocess.DEVNULL, timeout=1800)
    except Exception:                                          # noqa: BLE001
        return {}
    fs = w * h
    data = pr.stdout or b""
    n = len(data) // fs
    if n < 4:
        return {}
    n = min(n, max_frames)
    arr = np.frombuffer(data[: n * fs], dtype=np.uint8).reshape(n, h, w).astype(np.float32)
    d2 = np.abs(arr[2:] - 2.0 * arr[1:-1] + arr[:-2])
    flick = float(d2.mean())
    gx = np.abs(np.diff(arr[1:-1], axis=2)).mean()
    gy = np.abs(np.diff(arr[1:-1], axis=1)).mean()
    grad = float((gx + gy) / 2.0) or 1e-6
    return {"frames": int(n), "flicker": round(flick, 3),
            "grad": round(grad, 3),
            "flicker_pct": round(flick / grad * 100, 2)}


# ---------------------------------------------------------------- 母版编码

MASTER_PROFILES = {
    # 无损归档：FFV1 level 3 + 10bit 444，体积约源文件的 8~15 倍，剪辑软件可直接读
    "ffv1": dict(ext=".mkv", v=["-c:v", "ffv1", "-level", "3", "-pix_fmt", "yuv444p10le",
                                "-g", "1", "-slicecrc", "1"],
                 a=["-c:a", "flac", "-compression_level", "5"]),
    # 带 Alpha 的合成母版（透明通道，AE/PR 直接叠）
    "prores4444": dict(ext=".mov", v=["-c:v", "prores_ks", "-profile:v", "4444",
                                      "-pix_fmt", "yuva444p10le", "-alpha_bits", "16",
                                      "-vendor", "apl0"],
                       a=["-c:a", "pcm_s16le"]),
    "prores422hq": dict(ext=".mov", v=["-c:v", "prores_ks", "-profile:v", "3",
                                       "-pix_fmt", "yuv422p10le", "-vendor", "apl0"],
                        a=["-c:a", "pcm_s16le"]),
    # 10bit HDR 友好的交付母版
    "hevc10": dict(ext=".mp4", v=["-c:v", "libx265", "-preset", "medium", "-crf", "16",
                                  "-pix_fmt", "yuv420p10le", "-tag:v", "hvc1",
                                  "-x265-params", "log-level=error"],
                   a=["-c:a", "copy"]),
}


def master_encode(src, dst_dir, ffmpeg, ffprobe, profile="ffv1", name=None,
                  hw_hevc=False):
    """把成片转成母版格式。纯 ffmpeg 后处理，不动主链路，失败不影响主产物。"""
    prof = MASTER_PROFILES.get(str(profile))
    if not prof:
        return {"ok": False, "error": "未知母版档位：%s" % profile}
    src = Path(src)
    dst_dir = Path(dst_dir)
    dst_dir.mkdir(parents=True, exist_ok=True)
    dst = dst_dir / ((name or src.stem) + prof["ext"])
    if dst.exists():
        dst = dst_dir / ((name or src.stem) + "_%d%s" % (int(time.time()) % 10000, prof["ext"]))
    v = list(prof["v"])
    smeta = probe(src, ffprobe)
    tags = color_tag_args(smeta)          # 母版必须原样带上色彩标签，否则调色软件会按 709 猜
    if hw_hevc and profile == "hevc10":
        v = ["-c:v", "hevc_nvenc", "-preset", "p6", "-rc", "vbr", "-cq", "17", "-b:v", "0",
             "-pix_fmt", "p10le", "-profile:v", "main10", "-tag:v", "hvc1"]
    cmd = [ffmpeg, "-hide_banner", "-nostdin", "-y", "-loglevel", "error",
           "-i", str(src), "-map", "0:v:0", "-map", "0:a?", *v, *tags, *prof["a"],
           str(dst)]
    t0 = time.time()
    rc, out = _run(cmd, timeout=21600)
    if rc != 0 or not dst.is_file() or dst.stat().st_size < 1024:
        return {"ok": False, "error": (out or "")[-400:] or "ffmpeg rc=%s" % rc}
    m = probe(dst, ffprobe)
    return {"ok": True, "path": str(dst), "profile": profile,
            "size_mb": round(dst.stat().st_size / 1e6, 1),
            "codec": m.get("pix_fmt"), "pix_fmt": m.get("pix_fmt"),
            "has_alpha": m.get("has_alpha"), "seconds": round(time.time() - t0, 1),
            "hdr": hdr_label(m), "color": {k: m.get(k) for k in
                                           ("color_primaries", "color_transfer",
                                            "color_space", "color_range")},
            "meta": m}


# ---------------------------------------------------------------- 一拍二 / 一拍三

def detect_holds(src, ffmpeg, ffprobe, thresh=2.2, max_frames=9000, width=192, with_map=False):
    """检测重复帧（动漫一拍二 / 一拍三、VFR 静帧）。

    返回：
      holds        每帧的「保持长度」（1=逐帧新画面，2=一拍二，3=一拍三）
      mode         众数（1/2/3...）
      unique       唯一画面数
      dup_ratio    重复帧占比
      max_hold     最长静帧
    判定用相邻帧平均绝对差（灰度、缩小到 192 宽），阈值按 8bit 灰度给，
    动漫平涂画面即使有轻微噪点也远低于它。
    """
    if _need_delegate():
        return _delegate("detect_holds", dict(
            src=str(src), ffmpeg=str(ffmpeg), ffprobe=str(ffprobe),
            thresh=float(thresh), max_frames=int(max_frames),
            width=int(width), with_map=bool(with_map)))
    import numpy as np
    meta = probe(src, ffprobe)
    if not meta.get("w"):
        return {}
    w = min(width, meta["w"])
    h = max(2, int(round(meta["h"] * w / meta["w"] / 2)) * 2)
    cmd = [ffmpeg, "-hide_banner", "-nostdin", "-loglevel", "error", "-i", str(src),
           "-vf", "scale=%d:%d,format=gray" % (w, h), "-f", "rawvideo", "-"]
    try:
        p = subprocess.run([str(c) for c in cmd], stdout=subprocess.PIPE,
                           stderr=subprocess.DEVNULL, timeout=7200)
    except Exception as e:                                     # noqa: BLE001
        return {"error": str(e)[:200]}
    fs = w * h
    data = p.stdout or b""
    n = min(len(data) // fs, max_frames)
    if n < 4:
        return {"error": "帧数不足"}
    arr = np.frombuffer(data[: n * fs], dtype=np.uint8).reshape(n, h, w)
    diffs = np.abs(np.diff(arr.astype(np.int16), axis=0)).mean(axis=(1, 2))
    dup = diffs < float(thresh)
    holds = []
    i = 0
    while i < len(dup) + 1:
        d = 1
        while i + d <= len(dup) and dup[i + d - 1]:
            d += 1
        holds.append(d)
        i += d
    from collections import Counter
    hist = Counter(holds)
    mode = hist.most_common(1)[0][0] if hist else 1
    out = {
        "frames": int(n), "unique": len(holds), "mode": int(mode),
        "dup_ratio": round(float(dup.mean()), 4),
        "hold_hist": {str(k): v for k, v in sorted(hist.items())},
        "max_hold": int(max(holds) if holds else 1),
        "holds_head": holds[:48],
        "suggest_mult": int(max(1, min(8, mode))),
    }
    if with_map:
        out["holds_map"] = holds       # 每段的保持长度（只在进程内用，不进 API 响应）
    return out


def remap_plan(holds, mult, out_frames_target=None):
    """把「一拍二 + 目标倍数」换算成每段需要插几帧。

    一拍二（hold=2）时每 2 个源帧才是 1 个真实画面位移，
    直接按 2 倍插帧等于在两张相同画面之间插空帧（画质白给、节奏还是 24/2）
    正确做法：以「唯一画面」为锚点，每段按 hold×mult 出帧，保持真实帧距。
    """
    plan = []
    for h in holds:
        h = max(1, int(h))
        plan.append(h * max(1, int(mult)))
    if out_frames_target:
        tot = sum(plan) or 1
        k = float(out_frames_target) / tot
        plan = [max(1, int(round(v * k))) for v in plan]
    return plan


# ---------------------------------------------------------------- DAG 缓存 / 引擎探测

def node_hash(payload):
    """节点级缓存键：参数 + 上游结果哈希，只重算下游变化的节点。"""
    import hashlib
    raw = json.dumps(payload, ensure_ascii=False, sort_keys=True, default=str)
    return hashlib.sha1(raw.encode("utf-8")).hexdigest()[:16]


def trt_status(python_exe=None):
    """TensorRT 是否可用 + 已缓存的引擎文件数。没有就明说没有，不假装加速。"""
    info = {"tensorrt": False, "version": "", "engine_cache": 0, "cache_dir": ""}
    try:
        import tensorrt as trt                                  # noqa: F401
        info["tensorrt"] = True
        info["version"] = getattr(trt, "__version__", "")
    except Exception:                                          # noqa: BLE001
        pass
    cache = Path(os.environ.get("FRAMELIFT_TRT_CACHE")
                 or (Path(__file__).parent / "torch_interp" / "trt_cache"))
    info["cache_dir"] = str(cache)
    if cache.is_dir():
        info["engine_cache"] = len(list(cache.glob("*.engine")))
    # onnxruntime 是否带 TensorRT EP：1.22 的 Windows 包默认编译了该 EP，
    # 但真正跑起来还需要 tensorrt 的 nvinfer 动态库，且必须有一条 ONNX 推理路径。
    try:
        import onnxruntime as ort
        info["ort_version"] = ort.__version__
        info["ort_providers"] = [p for p in ort.get_available_providers()]
        info["ort_trt_ep"] = "TensorrtExecutionProvider" in info["ort_providers"]
    except Exception:                                          # noqa: BLE001
        pass
    # 结论行：本项目的超分走 ncnn（realesrgan-ncnn-vulkan），补帧走 ncnn/torch，
    # 没有任何模型经过 ONNX Runtime，所以「TRT 引擎缓存」在本机是空转的。
    info["verdict"] = ("TensorRT 可用且已有引擎缓存" if (info["tensorrt"] and info["engine_cache"])
                       else ("TensorRT 运行时缺失；即便装上，超分/补帧都不走 ONNX，"
                             "本机没有可加速的推理入口" if not info["tensorrt"] else
                             "TensorRT 可用，但超分/补帧不经 ONNX，暂无引擎可缓存"))
    return info


# ---------------------------- 素材体检 ----------------------------
# 只报能对着画面核对的数，并按这些数给建议；不猜「这是动漫还是实拍」。
# 实测过四个真实片源（2D 动画 AMV / 两款 3D 游戏录屏 / 一段 CG）后，手工统计量
# （色数、平涂占比、色块覆盖率）在 2D 动画与 3D 渲染之间完全分不开：色数
# 1969 vs 1774、平涂 0.83 vs 0.85。既然分不开，就不做这个判断，只给数据和建议。


def material_report(src, ffmpeg, ffprobe, frames=24, width=480, sample_fps=2.0):
    """量一组画面统计量并给建议。所有建议都挂在具体数字上，便于人工复核。

    返回 metrics：
      res/fps/bitrate   容器层事实
      dup_ratio/hold_mode  重复帧占比与众数（一拍二=2）
      noise             平场高频残差（噪点代理，0-2 之间有意义）
      sharp             拉普拉斯方差/6.5（边缘锐度）
      edge/flat         强边缘与平涂像素占比
      flicker_pct       逐像素时间二阶差分（闪烁代理，见 flicker_score）
    """
    if _need_delegate():
        return _delegate("material_report", dict(
            src=str(src), ffmpeg=str(ffmpeg), ffprobe=str(ffprobe),
            frames=int(frames), width=int(width), sample_fps=float(sample_fps)))
    import numpy as np
    meta = probe(src, ffprobe)
    if not meta.get("w"):
        return {"ok": False, "error": "读不到素材信息"}
    w = min(int(width), int(meta["w"]))
    h = max(2, int(round(meta["h"] * w / meta["w"] / 2)) * 2)
    cmd = [str(ffmpeg), "-hide_banner", "-nostdin", "-loglevel", "error", "-i", str(src),
           "-vf", "fps=%g,scale=%d:%d" % (float(sample_fps), w, h),
           "-frames:v", str(int(frames)), "-f", "rawvideo", "-pix_fmt", "rgb24", "-"]
    try:
        out = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                             timeout=1800).stdout or b""
    except Exception as e:                                     # noqa: BLE001
        return {"ok": False, "error": str(e)[:200]}
    fs = w * h * 3
    n = len(out) // fs
    if n < 3:
        return {"ok": False, "error": "取样帧数不足（%d 帧）" % n}
    arr = np.frombuffer(out[: n * fs], dtype=np.uint8).reshape(n, h, w, 3).astype(np.float32)
    gray = arr @ np.array([0.299, 0.587, 0.114], dtype=np.float32)
    sharp, edge, flat, noise = [], [], [], []
    for g in gray:
        gx = np.abs(np.diff(g, axis=1))[:-1, :]
        gy = np.abs(np.diff(g, axis=0))[:, :-1]
        grad = np.maximum(gx, gy)
        lap = (np.roll(g, 1, 0) + np.roll(g, -1, 0) + np.roll(g, 1, 1) + np.roll(g, -1, 1) - 4 * g)
        sharp.append(float(lap.var() / 6.5))
        edge.append(float((grad >= 24).mean()))
        flat.append(float((grad < 6).mean()))
        m3 = (np.roll(g, 1, 0) + np.roll(g, -1, 0) + np.roll(g, 1, 1) + np.roll(g, -1, 1)) / 4.0
        resid = np.abs(g - m3)[:-1, :-1]
        mask = grad < 4
        noise.append(float(np.median(resid[mask])) if mask.any() else 0.0)

    met = {
        "w": meta.get("w"), "h": meta.get("h"), "fps": round(float(meta.get("fps") or 0), 3),
        "duration": round(float(meta.get("duration") or 0), 2), "nb_frames": meta.get("frames"),
        "mbps": (round(Path(src).stat().st_size * 8 / max(0.1, float(meta.get("duration") or 0)) / 1e6, 2)
                 if Path(src).is_file() else None),
        "sharp": round(float(np.mean(sharp)), 1),
        "edge": round(float(np.mean(edge)), 3),
        "flat": round(float(np.mean(flat)), 3),
        "noise": round(float(np.mean(noise)), 2),
        "sample_frames": int(n), "sample_fps": float(sample_fps),
    }
    try:
        hp = detect_holds(src, ffmpeg, ffprobe)
        if hp.get("frames"):
            met["dup_ratio"] = hp.get("dup_ratio")
            met["hold_mode"] = hp.get("mode")
            met["unique_frames"] = hp.get("unique")
    except Exception:                                          # noqa: BLE001
        pass
    # 闪烁：绝对值在不同素材间不可比（快剪 AMV 天然 100%+），所以这里不报绝对值，
    # 而是截 2 秒样片真的跑一遍时序一致，看指标降多少——降得动才建议开。
    flick = None
    try:
        dur = float(meta.get("duration") or 0)
        if dur > 2.5:
            import tempfile
            td = Path(tempfile.mkdtemp(prefix="flrep_"))
            smp = td / "s.mp4"
            subprocess.run([str(ffmpeg), "-hide_banner", "-nostdin", "-y", "-loglevel", "error",
                            "-ss", "%.2f" % max(0.0, dur / 2 - 1.0), "-t", "2",
                            "-i", str(src), "-an", "-c:v", "libx264", "-preset", "veryfast",
                            "-crf", "14", str(smp)], timeout=600,
                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            b = flicker_score(smp, ffmpeg, ffprobe, max_frames=120)
            dst = td / "s_t.mp4"
            r = temporal_post(smp, dst, ffmpeg, ffprobe, 0.5, 0.35, 16)
            a = flicker_score(dst, ffmpeg, ffprobe, max_frames=120) if r.get("ok") else {}
            if b.get("flicker_pct") is not None and a.get("flicker_pct") is not None:
                drop = (b["flicker_pct"] - a["flicker_pct"]) / max(1e-6, b["flicker_pct"]) * 100
                flick = {"before": b["flicker_pct"], "after": a["flicker_pct"],
                         "drop_pct": round(drop, 1)}
                met["flicker_test"] = flick
            shutil.rmtree(td, ignore_errors=True)
    except Exception:                                          # noqa: BLE001
        pass

    tips, sug = [], {}
    fps = float(met.get("fps") or 0)
    hh = int(met.get("h") or 0)
    mode = int(met.get("hold_mode") or 1)
    noise_v = float(met.get("noise") or 0)
    flick = met.get("flicker_pct")

    if fps:
        target = 60.0 if fps < 55 else 120.0
        m = max(1, min(4, int(round(target / fps))))
        sug["mult"] = m
        tips.append("帧率 %.1ffps：补到 %d 帧按 %d 倍（%s）"
                    % (fps, int(target), m, "已是 60fps，补 2 倍到 120" if fps >= 55 else "60 帧目标"))
    if mode >= 2:
        sug["anime_retime"] = True
        tips.append("重复帧 %.0f%%、众数 %d 帧：存在%s节奏，建议开「一拍二重映射」，否则会在相同画面间插空帧"
                    % ((met.get("dup_ratio") or 0) * 100, mode,
                       {2: "一拍二", 3: "一拍三"}.get(mode, "多帧保持")))
    if hh:
        if hh >= 1440:
            sug["sr_scale"] = 1
            tips.append("源高 %dp：已接近母版分辨率，超分主要吃时间，建议降到 1 倍或只补帧" % hh)
        elif hh <= 540:
            sug["sr_scale"] = 4
            tips.append("源高 %dp：偏低清，超分给到 4 倍收益最大" % hh)
        else:
            sug["sr_scale"] = 2
            tips.append("源高 %dp：超分 2 倍即可落到 1440/2160 档" % hh)
    if noise_v >= 0.8:
        sug["denoise"], sug["denoise_level"] = True, "medium"
        tips.append("噪点 %.2f：偏重，建议先中等降噪再超分，否则颗粒会被一起放大" % noise_v)
    elif noise_v >= 0.45:
        sug["denoise"], sug["denoise_level"] = True, "light"
        tips.append("噪点 %.2f：有可见颗粒，建议轻度降噪" % noise_v)
    else:
        sug["denoise"] = False
        tips.append("噪点 %.2f：干净片源，别开降噪（会磨掉细节）" % noise_v)
    ft = met.get("flicker_test") or {}
    if ft.get("drop_pct") is not None:
        if ft["drop_pct"] >= 40:
            sug["temporal"] = 0.6
            tips.append("样片试压（截中间 2 秒）：闪烁 %.1f%% → %.1f%%（降 %.0f%%），时序一致值得开 0.6"
                        % (ft["before"], ft["after"], ft["drop_pct"]))
        elif ft["drop_pct"] >= 20:
            sug["temporal"] = 0.4
            tips.append("样片试压（截中间 2 秒）：闪烁 %.1f%% → %.1f%%（降 %.0f%%），时序一致 0.4 够用"
                        % (ft["before"], ft["after"], ft["drop_pct"]))
        else:
            sug["temporal"] = 0.0
            tips.append("样片试压（截中间 2 秒）：闪烁 %.1f%% → %.1f%%（只降 %.0f%%），开了会掉细节，不建议"
                        % (ft["before"], ft["after"], ft["drop_pct"]))
    elif met.get("flicker_pct") is not None:
        tips.append("闪烁绝对值 %.1f%%（不同素材间不可比，仅存档）" % met["flicker_pct"])
    if met.get("edge", 0) and met["edge"] >= 0.05:
        tips.append("强边缘占比 %.1f%%：线条密集，超分建议用保线模型（realcugan 系），别用 general" % (met["edge"] * 100))
    if met.get("mbps") and met["mbps"] <= 3:
        tips.append("码率 %.2fMbps：压缩痕迹偏重，超分前建议开去压缩噪声（去噪 light）" % met["mbps"])

    return {"ok": True, "metrics": met, "suggest": sug, "tips": tips,
            "note": "以上都是量出来的数，建议按数给；没有「猜内容类型」这一步。"}


def segment_plan(holds, mult, fps=None):
    """逐段输出计划：一拍二/一拍三的每一段单独算该出多少帧。

    hold 段（长度 >= 2）在源片里本来就不动，正确输出是同一张图重复 hold*mult 帧；
    只有运动段（hold=1）才该交给引擎真插值。把这个账在跑之前算清楚，
    界面就能直接说「这一条里多少帧是复制的、多少帧是插出来的」。
    """
    mult = max(1, int(mult))
    f = float(fps or 0)
    plan = []
    k = 0
    t = 0.0
    for h in holds:
        h = max(1, int(h))
        out_n = h * mult
        plan.append({
            "src_start": k, "hold": h, "out_frames": out_n,
            "kind": "hold" if h >= 2 else "motion",
            "t0": round(t, 3) if f else None,
            "t1": round(t + h / f, 3) if f else None,
        })
        if f:
            t += h / f
        k += h
    hold_out = sum(x["out_frames"] for x in plan if x["kind"] == "hold")
    total = sum(x["out_frames"] for x in plan)
    return {
        "segments": plan, "total_out": total, "hold_out": hold_out,
        "motion_out": total - hold_out,
        "hold_ratio": round(hold_out / max(1, total), 3),
        "src_frames": k, "mult": mult,
    }


def hold_lock_frames(holds, in_dir, out_dir, factor, ext, min_run=2, max_ratio=1.0,
                     dry_run=False):
    """静止段锁定：把「同一个画面保持了 k 帧」的区间，在输出里写成同一张图。

    为什么需要：一拍二的静止段，引擎仍会在两张相同画面之间「插」一帧——理论上
    中间帧等于两端，实际因为光流有微小误差，会出现轻微的呼吸/抖动，二次超分
    后更明显。这里直接把该段输出帧全换成源帧（硬链接），保证帧间差为 0。

    min_run 默认 2：标准一拍二的保持长度就是 2，旧默认 3 等于把最该锁的段落
    全跳过了（只锁了定格/长静止）。max_ratio 是总预算，防止整条片子被完全
    静态化到不合理的地步；超出预算的段记进 dropped，不再静默吞掉。

    holds      detect_holds(..., with_map=True)["holds_map"]：每段的保持长度
    in_dir     补帧输入帧目录（与 holds 一一对应）
    out_dir    补帧输出帧目录：输入第 k 帧 → 输出第 k*factor 帧起
    dry_run    只算账不落盘
    返回 {"locked": 落锁帧数, "runs": 落锁段数, "dropped": 超预算跳过段数,
          "short": 长度不足跳过段数}
    """
    files = sorted(Path(in_dir).glob("*." + ext))
    outs = sorted(Path(out_dir).glob("*." + ext))
    n_out = len(outs)
    res = {"locked": 0, "runs": 0, "dropped": 0, "short": 0,
           "frames": n_out, "ratio": 0.0, "min_run": int(min_run),
           "dry_run": bool(dry_run)}
    if not files or not n_out:
        return res
    factor = max(1, int(factor))
    budget = int(n_out * float(max_ratio))
    locked = runs = dropped = short = 0
    k = 0
    for run in holds:
        run = int(run)
        if run < int(min_run):
            short += 1
            k += run
            continue
        if k >= len(files):
            break
        src_f = files[k]
        first = k * factor
        last = min(n_out, (k + run) * factor)
        if last - first < 2:
            short += 1
            k += run
            continue
        if locked + (last - first) > budget:
            dropped += 1
            k += run
            continue
        if dry_run:
            locked += last - first
            runs += 1
        else:
            ok = True
            for idx in range(first, last):
                dst = outs[idx]
                try:
                    if dst.exists():
                        dst.unlink()
                    try:
                        os.link(src_f, dst)
                    except OSError:
                        shutil.copy2(src_f, dst)
                except OSError:
                    ok = False
                    break
            if ok:
                locked += last - first
                runs += 1
            else:
                dropped += 1
        k += run
    res.update({"locked": locked, "runs": runs, "dropped": dropped, "short": short,
                "ratio": round(locked / max(1, n_out), 3)})
    return res
