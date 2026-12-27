#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""人声分离引擎（独立进程，由 ui_server.py 以子进程方式调用）

为什么要单独一个进程
--------------------
主程序 `ui_server.py` 打包成冻结版 exe 后，内置解释器只有标准库，装不下
torch / demucs。所以分离这一步交给工具自带的 `torch_interp/python`，主程序
只负责下发任务、读进度、收结果 —— 与补帧走 `interp_cli.py` 的方式一致。

模型
----
* `htdemucs`（默认）  : 混合 Transformer，4 轨（人声/鼓/贝斯/其他），质量/速度平衡
* `htdemucs_ft`        : 微调版，质量略高、速度约慢 4 倍（权重随包附带）

只允许上面这些「权重随包附带」的模型；mdx_extra / mdx_extra_q 权重未随包，
已从白名单移除，避免运行时联网下载整套权重把任务卡死。
权重放在 `<工具目录>/models/torch/hub/checkpoints/`（由主程序写 TORCH_HOME 指定），
随便携包一起走，不写用户系统目录。运行前先查权重文件，缺了直接报错，不联网。

输出
----
全部输出 16-bit 44.1kHz WAV，编码成 mp3/flac/m4a 由主程序用自带 ffmpeg 完成，
这样这个脚本只依赖 demucs，不重复实现编码分支。

协议（stdout 逐行 JSON，便于主程序实时解析）
-------------------------------------------
{"event":"stage","pct":0.05,"msg":"加载模型"}
{"event":"progress","pct":0.42,"msg":"分离中"}
{"event":"done","pct":1.0,"files":[{"stem":"vocals","path":"..."}]}
{"event":"error","msg":"..."}
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

# demucs 的 AudioFile 通过 PATH 调用 ffmpeg；便携包里的 ffmpeg 不在 PATH 上，
# 这里把同目录的 ffmpeg/ 前置进 PATH，避免 "WinError 2 找不到文件"。
_FF_DIR = Path(__file__).resolve().parent / "ffmpeg"
if _FF_DIR.is_dir():
    os.environ["PATH"] = str(_FF_DIR) + os.pathsep + os.environ.get("PATH", "")

# 权重随包放在 models/torch，demucs 4.x 的 get_model 仍会先尝试 HuggingFace Hub。
# 断网/被墙时这一步的 socket 连接没有超时，会永久卡在「加载模型」——2026-11-28 实测
# 复现。便携版按离线优先处理：默认关闭联网探测，直接走随包权重；确需联网下载可显式
# 设 HF_HUB_OFFLINE=0。
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")


def emit(**kw) -> None:
    kw.setdefault("t", round(time.time(), 3))
    print(json.dumps(kw, ensure_ascii=False), flush=True)


def pick_device(want: str) -> str:
    """选设备：显式指定优先；auto 时显存够才上 GPU（训练/补帧可能正在占用）。"""
    import torch
    if want in ("cpu", "cuda"):
        return want if (want == "cpu" or torch.cuda.is_available()) else "cpu"
    if not torch.cuda.is_available():
        return "cpu"
    try:
        free, total = torch.cuda.mem_get_info()
        if free / (1024 ** 3) >= 3.0:
            return "cuda"
        emit(event="stage", pct=0.02,
             msg=f"显存余量不足（{free / 1024 ** 3:.1f} GB），改用 CPU 分离")
    except Exception:
        pass
    return "cpu"


def main() -> int:
    ap = argparse.ArgumentParser(description="人声分离（htdemucs / htdemucs_ft）")
    ap.add_argument("--in", dest="inp", required=True, help="输入音频（wav/flac/mp3 均可，内部用 ffmpeg 解码过）")
    ap.add_argument("--out", required=True, help="输出目录")
    ap.add_argument("--model", default="htdemucs")
    ap.add_argument("--device", default="auto", choices=("auto", "cuda", "cpu"))
    ap.add_argument("--shifts", type=int, default=1, help="随机位移平均次数，越大越稳但越慢")
    ap.add_argument("--overlap", type=float, default=0.25)
    ap.add_argument("--stems", default="vocals,drums,bass,other",
                    help="要导出的轨，逗号分隔；只想人声/伴奏就写 vocals")
    ap.add_argument("--no-instrumental", action="store_true",
                    help="不额外合成「伴奏」（其他轨相加）")
    args = ap.parse_args()

    # 模型名走白名单。以前是原样丢给 demucs 的 get_model()：它会把任意名字
    # 当成 HF 仓库标识去联网取权重，而当前 demucs 的兜底路径是
    # torch.hub.load_state_dict_from_url(..., weights_only=False) —— 等于让一个
    # 字符串决定"下载并反序列化哪份 pickle"。
    # 权重文件名与 demucs 4.1.0 的 remote/files.txt 一致（去掉目录前缀）。
    EXPECTED_WEIGHTS = {
        "htdemucs": ("955717e8-8726e21a.th",),
        "htdemucs_ft": ("f7e0c4bc-ba3fe64a.th", "d12395a8-e57c48e6.th",
                        "92cfc3b6-ef3bcb9c.th", "04573f0d-f3cf25b2.th"),
    }
    ALLOWED_MODELS = tuple(EXPECTED_WEIGHTS)
    if args.model not in ALLOWED_MODELS:
        emit(event="error", msg=f"不支持的分离模型：{args.model}")
        return 2

    # 数值参数夹取（UI 已夹过，这里防的是直接命令行调用）
    args.shifts = max(1, min(10, int(args.shifts or 1)))
    args.overlap = max(0.0, min(0.9, float(args.overlap or 0.0)))

    src = Path(args.inp)
    out_dir = Path(args.out)
    # 输出目录必须落在本工具目录内。以前 --out 可以是任意绝对路径，
    # 会按需 mkdir 并写出 4 个 wav，等于一个"任意目录写文件"的原语。
    try:
        root = Path(__file__).resolve().parent
        out_dir = out_dir.resolve()
        if root not in out_dir.parents:
            emit(event="error", msg=f"输出目录必须位于工具目录内：{out_dir}")
            return 2
    except OSError as e:
        emit(event="error", msg=f"输出目录不合法：{e}")
        return 2
    out_dir.mkdir(parents=True, exist_ok=True)
    if not src.is_file():
        emit(event="error", msg=f"输入文件不存在：{src}")
        return 2

    try:
        import torch
        from demucs.apply import apply_model
        from demucs.audio import AudioFile, save_audio
        from demucs.pretrained import get_model
    except Exception as e:                      # 依赖缺失时给主程序可读的原因
        emit(event="error", code="NO_ENGINE",
             msg=f"分离引擎不可用（demucs 未安装或损坏）：{type(e).__name__}: {e}")
        return 9

    torch.set_grad_enabled(False)

    # 权重防呆：便携包是离线的，缺权重时 get_model 会去 dl.fbaipublicfiles.com
    # 拉整套（80 MB × 4 且限速），主程序 300 秒看门狗会强杀并留下 .partial。
    # 这里提前检查，缺文件 1 秒内给出可读原因。
    try:
        ckpt_dir = Path(torch.hub.get_dir()) / "checkpoints"
    except Exception:
        ckpt_dir = Path(os.environ.get("TORCH_HOME") or "") / "hub" / "checkpoints"
    missing = [f for f in EXPECTED_WEIGHTS[args.model]
               if not (ckpt_dir / f).is_file()
               or (ckpt_dir / f).stat().st_size < 1_000_000]
    if missing:
        emit(event="error", code="MISSING_WEIGHTS",
             msg=(f"缺少模型权重 {args.model}：{', '.join(missing)}"
                  f"（应放在 {ckpt_dir}）。请改用 htdemucs，或把对应权重文件补齐。"))
        return 8

    device = pick_device(args.device)

    emit(event="stage", pct=0.03, msg=f"加载模型 {args.model}（{device}）")
    t0 = time.time()
    try:
        model = get_model(args.model)
    except Exception as e:
        emit(event="error", code="NO_MODEL",
             msg=f"模型加载失败（权重缺失或下载被拦）：{type(e).__name__}: {e}")
        return 8
    model.eval()
    model.to(device)

    emit(event="stage", pct=0.08, msg="解码音频")
    try:
        wav = AudioFile(str(src)).read(
            streams=0, samplerate=model.samplerate, channels=model.audio_channels)
    except Exception as e:
        # 兜底：主程序送进来的本来就是 44.1kHz 立体声 WAV，直接用 sphn 读，
        # 不依赖外部 ffmpeg（有些机器上 ffmpeg 未进 PATH）。
        try:
            import numpy as np
            import sphn
            data, sr = sphn.read(str(src))
            import torch as _t
            wav = _t.from_numpy(np.asarray(data, dtype="float32"))
            if int(sr) != model.samplerate:
                raise RuntimeError(f"采样率 {sr} 与模型 {model.samplerate} 不一致")
            if wav.shape[0] < model.audio_channels:
                wav = wav.repeat(model.audio_channels, 1)
        except Exception as e2:
            emit(event="error", msg=f"音频解码失败：{type(e).__name__}: {e} / 兜底也失败：{e2}")
            return 3
    duration = wav.shape[-1] / model.samplerate
    emit(event="stage", pct=0.10, msg=f"音频 {duration:.1f}s，开始分离")

    # demucs 的进度回调：按分段上报，换算成 10%~90% 区间
    def cb(info: dict) -> None:
        try:
            off = float(info.get("segment_offset", 0))
            total = float(info.get("audio_length", 0)) or (duration * model.samplerate)
            pct = 0.10 + 0.80 * max(0.0, min(1.0, off / total))
            emit(event="progress", pct=round(pct, 4),
                 msg=f"分离中 {min(99.0, pct * 100):.0f}%")
        except Exception:
            pass

    try:
        ref = wav.mean(0)
        wav_n = (wav - ref.mean()) / (ref.std() + 1e-8)
        sources = apply_model(
            model, wav_n[None], device=device, shifts=max(1, args.shifts),
            split=True, overlap=args.overlap, progress=False, callback=cb)
        sources = sources * ref.std() + ref.mean()
        sources = sources[0]
    except Exception as e:
        msg = f"{type(e).__name__}: {e}"
        if "out of memory" in msg.lower():
            msg = "显存不足（GPU 被其它任务占用？）。请改用 CPU 分离，或先暂停补帧/训练。"
        emit(event="error", msg=f"分离失败：{msg}")
        return 4

    names = [s for s in model.sources]
    files: list[dict] = []
    want = [s.strip() for s in args.stems.split(",") if s.strip()]
    emit(event="stage", pct=0.9, msg="写出音轨")
    for i, name in enumerate(names):
        if want and name not in want:
            continue
        p = out_dir / f"{name}.wav"
        try:
            save_audio(sources[i].cpu(), str(p), model.samplerate, bits_per_sample=16,
                       clip="rescale")
            files.append({"stem": name, "path": str(p)})
        except Exception as e:
            emit(event="error", msg=f"写出 {name} 失败：{e}")
            return 5

    if not args.no_instrumental:
        idx = [i for i, n in enumerate(names) if n != "vocals"]
        if idx:
            try:
                inst = sum(sources[i] for i in idx)
                p = out_dir / "instrumental.wav"
                save_audio(inst.cpu(), str(p), model.samplerate, bits_per_sample=16,
                           clip="rescale")
                files.append({"stem": "instrumental", "path": str(p)})
            except Exception as e:
                emit(event="stage", pct=0.95, msg=f"伴奏合成跳过：{e}")

    emit(event="done", pct=1.0, files=files,
         msg=f"{len(files)} 轨完成，用时 {time.time() - t0:.1f}s，设备 {device}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
