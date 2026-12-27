#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""人声分离引擎 · 高质量分支（MelBand-RoFormer，独立进程）

与 media_sep.py 保持完全相同的 stdout JSON 协议（stage / progress / done / error），
由 ui_server.py 以子进程方式调用，UI 里对应「roformer（高质量）」模型。

模型
----
* MelBand-Roformer (Kimberley Jensen, vocals) —— UVR/MVSEP 第一梯队人声分离模型，
  MUSDB18-HQ 人声 SDR 约 11.5 dB（htdemucs 7.9 dB / htdemucs_ft 约 8.6 dB）。
* 运行器：python-audio-separator 0.49.2（已装进 torch_interp/python 的 site-packages）。
* 权重放在 `<工具目录>/models/roformer/`：
    vocals_mel_band_roformer.ckpt   主权重（约 913 MB）
    vocals_mel_band_roformer.yaml   模型结构配置
    download_checks.json            UVR 模型清单（audio-separator 启动时读取，离线避免联网）
  仅随整包 / 模型包分发（二进制大文件，不进在线增量清单）。

输出
----
只产出两轨：`vocals.wav`（人声）与 `instrumental.wav`（伴奏 = 其余成分），
均为 44.1kHz 16-bit WAV；再由主程序按用户选择的目标格式 / 采样率重采样编码。

离线防呆
--------
audio-separator 默认会去 GitHub 拉 download_checks.json、校验模型 SHA-256 并在不匹配时
重新下载。便携包是离线的：这里把下载函数替换成「文件不在就立刻报错」，
并跳过对本地权重的联网校验（HF 镜像上的文件与 UVR 发布的哈希不同，但结构一致）。
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import threading
import time
from pathlib import Path

_ROOT = Path(__file__).resolve().parent
_MODEL_DIR = _ROOT / "models" / "roformer"
_CKPT = "vocals_mel_band_roformer.ckpt"
_YAML = "vocals_mel_band_roformer.yaml"
_MIN_CKPT_BYTES = 500 * 1024 * 1024   # 913 MB 权重；半截文件按缺失处理
# 去混响二次模型（人声去混响，anvuew MelBand-Roformer De-Reverb SDR 19.17）
_DEREVERB_CKPT = "dereverb_mel_band_roformer_anvuew_sdr_19.1729.ckpt"
_DEREVERB_YAML = "dereverb_mel_band_roformer_anvuew.yaml"
_MIN_DEREVERB_BYTES = 500 * 1024 * 1024
_CHECKS = "download_checks.json"

_FF_DIR = _ROOT / "ffmpeg"
if _FF_DIR.is_dir():
    os.environ["PATH"] = str(_FF_DIR) + os.pathsep + os.environ.get("PATH", "")

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")


def emit(**kw) -> None:
    kw.setdefault("t", round(time.time(), 3))
    print(json.dumps(kw, ensure_ascii=False), flush=True)


def pick_device(want: str) -> str:
    """auto：显存余量 ≥ 4 GB 才上 GPU（Roformer fp32 约需 3~4 GB）。"""
    import torch
    if want == "cpu":
        return "cpu"
    if want == "cuda":
        return "cuda" if torch.cuda.is_available() else "cpu"
    if not torch.cuda.is_available():
        return "cpu"
    try:
        free, _total = torch.cuda.mem_get_info()
        if free / (1024 ** 3) >= 4.0:
            return "cuda"
        emit(event="stage", pct=0.02,
             msg=f"显存余量不足（{free / 1024 ** 3:.1f} GB），改用 CPU 分离（较慢）")
    except Exception:
        pass
    return "cpu"


def main() -> int:
    ap = argparse.ArgumentParser(description="人声分离 / 去混响 · MelBand-Roformer（高质量）")
    ap.add_argument("--task", default="separate", choices=("separate", "dereverb"),
                    help="separate=人声分离；dereverb=对输入人声做去混响二次处理")
    ap.add_argument("--in", dest="inp", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--model", default="roformer")
    ap.add_argument("--device", default="auto", choices=("auto", "cuda", "cpu"))
    ap.add_argument("--shifts", type=int, default=1, help="兼容参数（Roformer 不使用）")
    ap.add_argument("--overlap", type=float, default=0.25, help="兼容参数")
    ap.add_argument("--stems", default="vocals",
                    help="兼容参数；Roformer 固定产出 vocals + instrumental")
    ap.add_argument("--no-instrumental", action="store_true")
    args = ap.parse_args()

    src = Path(args.inp)
    out_dir = Path(args.out)
    try:
        root = _ROOT.resolve()
        out_dir = out_dir.resolve()
        if root not in out_dir.parents:
            emit(event="error", msg=f"输出目录必须位于工具目录内：{out_dir}")
            return 2
    except OSError as e:
        emit(event="error", msg=f"输出目录不合法：{e}")
        return 2
    if not src.is_file():
        emit(event="error", msg=f"输入文件不存在：{src}")
        return 2

    # 权重防呆：缺任何文件都在 1 秒内报清楚，不联网下载
    if args.task == "dereverb":
        ckpt = _MODEL_DIR / _DEREVERB_CKPT
        yaml = _MODEL_DIR / _DEREVERB_YAML
        min_bytes = _MIN_DEREVERB_BYTES
        task_label = "去混响"
    else:
        ckpt = _MODEL_DIR / _CKPT
        yaml = _MODEL_DIR / _YAML
        min_bytes = _MIN_CKPT_BYTES
        task_label = "人声分离"
    checks = _MODEL_DIR / _CHECKS
    missing = []
    if not (ckpt.is_file() and ckpt.stat().st_size >= min_bytes):
        missing.append(ckpt.name)
    if not yaml.is_file():
        missing.append(yaml.name)
    if not checks.is_file():
        missing.append(_CHECKS)
    if missing:
        emit(event="error", code="MISSING_WEIGHTS",
             msg=(f"缺少 {task_label} 模型文件：{', '.join(missing)}（应放在 {_MODEL_DIR}）。"
                  f"请改用 htdemucs / htdemucs_ft，或补齐后重试。"))
        return 8

    device = pick_device(args.device)
    if device == "cpu":
        # audio-separator 构造时自己探测 CUDA；在 import torch 之前屏蔽即可强制 CPU
        os.environ["CUDA_VISIBLE_DEVICES"] = ""

    emit(event="stage", pct=0.05, msg=f"加载模型 {task_label} MelBand-Roformer（{device}）")
    try:
        import logging
        from audio_separator.separator import Separator
        import audio_separator.separator.separator as sep_mod
    except Exception as e:
        emit(event="error", code="NO_ENGINE",
             msg=f"分离引擎不可用（audio-separator 未安装）：{type(e).__name__}: {e}")
        return 9

    # 离线补丁：文件已存在就跳过联网校验 / 下载；缺文件立刻抛错（不挂起）
    def _offline_download(self, url, output_path, verify_checksum=False):
        if os.path.isfile(output_path):
            return
        raise RuntimeError(f"离线模式：缺少模型文件 {os.path.basename(output_path)}")

    def _offline_verify(self, path, filename=None):
        return os.path.isfile(path)

    sep_mod.Separator.download_file_if_not_exists = _offline_download
    sep_mod.Separator.verify_model_file_checksum = _offline_verify

    out_dir.mkdir(parents=True, exist_ok=True)
    stem_dir = out_dir / "stems"
    stem_dir.mkdir(parents=True, exist_ok=True)

    try:
        separator = Separator(
            log_level=logging.WARNING,
            model_file_dir=str(_MODEL_DIR),
            output_dir=str(stem_dir),
            output_format="WAV",
            sample_rate=44100,
            use_soundfile=True,
        )
        separator.load_model(model_filename=ckpt.name)
    except Exception as e:
        emit(event="error", code="NO_MODEL",
             msg=f"{task_label}模型加载失败：{type(e).__name__}: {e}")
        return 8

    emit(event="stage", pct=0.15, msg=f"模型已加载，开始{task_label}（Roformer 逐段推理）")
    t0 = time.time()
    done = threading.Event()
    err: list[str] = []

    def _heartbeat() -> None:
        # Roformer 的推理是整段阻塞调用，没有逐段回调；每 8 秒发一条 stage 让主程序
        # 的 300 秒无输出看门狗保持存活，同时把进度从 20% 缓慢推到 80%。
        while not done.wait(8.0):
            k = min(1.0, (time.time() - t0) / 240.0)
            emit(event="stage", pct=round(0.2 + 0.6 * k, 3),
                 msg=f"Roformer 分离中 已用时 {int(time.time() - t0)}s")

    hb = threading.Thread(target=_heartbeat, daemon=True, name="roformer-heartbeat")
    hb.start()
    stems_np = None
    try:
        # return_numpy=True：直接拿 float32 波形自己写 WAV，避免 audio-separator 的
        # 文件命名/自定义输出名踩坑（它会把 secondary 写成含模型名的默认文件名）。
        stems_np = separator._separate_file(str(src), return_numpy=True)
    except Exception as e:
        msg = f"{type(e).__name__}: {e}"
        if "out of memory" in msg.lower():
            msg = ("显存不足（GPU 被其它任务占用？）。请改用 CPU 分离，"
                   "或先暂停补帧/训练。")
        err.append(msg)
    finally:
        done.set()
        hb.join(timeout=1.0)

    if err:
        emit(event="error", msg=f"Roformer 分离失败：{err[0]}")
        return 4

    files: list[dict] = []
    try:
        import numpy as np
        import soundfile as sf

        if isinstance(stems_np, dict):
            stems = stems_np
        else:
            stems = {"vocals": np.asarray(stems_np)}

        def _save(arr, path: Path) -> None:
            data = np.asarray(arr, dtype="float32")
            if data.ndim == 1:
                data = data[:, None]
            # (samples, channels) 是 soundfile 的要求；(channels, samples) 则转置
            if data.shape[0] <= 2 and data.shape[1] > 2:
                data = data.T
            np.clip(data, -1.0, 1.0, out=data)
            sf.write(str(path), data, 44100, subtype="PCM_16")

        if args.task == "dereverb":
            # 去混响 yaml：instruments = [noreverb, reverb], target_instrument = noreverb
            # 不同版本 output key 可能是 noreverb / dry / no_reverb，统一做宽松匹配。
            dry_key = None
            for k in stems.keys():
                kl = str(k).lower()
                if kl in ("noreverb", "no_reverb", "dry", "inv_dry") or "noreverb" in kl or "dry" in kl:
                    dry_key = k
                    break
            if dry_key is None:
                for k in stems.keys():
                    kl = str(k).lower()
                    if "reverb" not in kl and "wet" not in kl:
                        dry_key = k
                        break
            if dry_key is None and stems:
                dry_key = next(iter(stems.keys()))
            if dry_key is None:
                emit(event="error", msg="去混响未产出干声轨")
                return 5
            p = stem_dir / "vocals.wav"
            _save(stems[dry_key], p)
            files.append({"stem": "vocals", "path": str(p)})
        else:
            voc = None
            inst = None
            for k, v in stems.items():
                kl = str(k).lower()
                if "vocal" in kl and "no_vocal" not in kl and "inst" not in kl:
                    voc = v
                elif inst is None:
                    inst = v

            if voc is not None:
                p = stem_dir / "vocals.wav"
                _save(voc, p)
                files.append({"stem": "vocals", "path": str(p)})
            if inst is not None and not args.no_instrumental:
                p = stem_dir / "instrumental.wav"
                _save(inst, p)
                files.append({"stem": "instrumental", "path": str(p)})
    except Exception as e:
        emit(event="error", msg=f"写出音轨失败：{type(e).__name__}: {e}")
        return 5

    if not any(f["stem"] == "vocals" for f in files):
        emit(event="error", msg="Roformer 未产出人声轨")
        return 5

    emit(event="done", pct=1.0, files=files,
         msg=f"{len(files)} 轨完成，用时 {time.time() - t0:.1f}s，设备 {device}")
    return 0


if __name__ == "__main__":
    sys.exit(main())