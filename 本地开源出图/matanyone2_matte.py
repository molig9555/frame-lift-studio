# -*- coding: utf-8 -*-
"""MatAnyone2 video matting adapter for FrameLift's local matte service.

Design for 8 GB VRAM and self-use distribution:
- MatAnyone2 runs at 720p / balanced profile.
- Short clips run as one continuous track. Long clips are loaded and processed
  in disk-backed segments (`matanyone2_segment_frames`), so the whole RGB
  frame series is never resident in RAM. Each segment starts from a SAM/u2net
  mask around the previous segment's last alpha, then MatAnyone2 propagates
  the soft alpha inside the segment.
- The keyframe mask deliberately includes the character plus any large
  connected effect mass in that frame. In this source the black flame/blue
  slash physically covers the body; preserving that mass is the only way to
  avoid a "hole" in the foreground.
"""
from __future__ import annotations

import os
import sys
import time
import gc
from pathlib import Path

import numpy as np
import cv2
from PIL import Image


_MODEL = None
_MANAGER = None
_RUNTIME = None
_SAM = None
_SAM_PRED = None


def _free_gpu_cache():
    """把 torch 缓存显存还回去。

    Windows(WDDM) 下显存分配会计入进程私有提交，`empty_cache()` 不做就等于
    常驻：一次 90 帧任务结束后实测提交量停在 5.9GB 不回落（基线 1.4GB）。
    """
    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass


def unload_models():
    """长时间空闲时释放 MatAnyone2 / SAM，把常驻内存降回基线。"""
    global _MODEL, _MANAGER, _SAM, _SAM_PRED
    _MODEL = None
    _MANAGER = None
    _SAM = None
    _SAM_PRED = None
    gc.collect()
    _free_gpu_cache()


def _set_job_progress(job, done, total, percent=None):
    total = max(1, int(total or 0))
    done = max(0, min(total, int(done or 0)))
    if percent is None:
        percent = done * 100.0 / total
    # 推理回调和后处理循环都会报进度；只允许前进，避免 UI 从 100% 跳回 1%。
    job["done"] = max(int(job.get("done") or 0), done)
    job["percent"] = max(int(job.get("percent") or 0), min(100, int(round(percent))))


def _point_seed(job, w, h, log):
    """用户点选主体产出的首帧掩码（pt_xxx.png），转成整帧尺寸的二值种子。"""
    try:
        pm = job.get("point_mask")
    except AttributeError:
        pm = None
    if not pm:
        return None
    try:
        with Image.open(pm) as im:
            a = np.asarray(im.convert("L").resize((w, h), Image.NEAREST))
        m = (a > 25).astype(np.uint8)
        if m.sum() == 0:
            return None
        m = cv2.dilate(m, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)), iterations=2)
        log("[matanyone2] %s: point seed %d px (%.1f%%)"
            % (job.get("id"), int(m.sum()), m.mean() * 100))
        return m
    except Exception as e:
        log("[matanyone2] point seed failed:", str(e)[:200])
        return None


def _read_alpha(path):
    """Read the Alpha written by the previous segment for overlap seeding."""
    try:
        with Image.open(path) as im:
            return np.array(im.getchannel("A"))
    except Exception:
        return None


def _add_runtime(runtime_dir: str):
    global _RUNTIME
    if _RUNTIME == runtime_dir:
        return
    if runtime_dir not in sys.path:
        sys.path.insert(0, runtime_dir)
    _RUNTIME = runtime_dir


def _load_model(runtime_dir: str, weights: str, device: str, log):
    global _MODEL, _MANAGER
    if _MODEL is not None:
        return _MODEL
    _add_runtime(runtime_dir)
    from matanyone2.demo_core import RuntimeModelManager, configure_runtime

    configure_runtime(device)
    # cuDNN 自动调优（benchmark=True）会为卷积搜索临时申请巨大 workspace：
    # 实测同一段 720p 素材，开启时 torch 峰值分配 3814MB，关闭后只有 581MB，
    # 而裁剪分辨率固定、每帧尺寸一致，autotune 带来的加速抵不上这 3.2GB。
    torch = sys.modules.get("torch")
    if torch is not None:
        try:
            torch.backends.cudnn.benchmark = False
            torch.backends.cudnn.deterministic = False
        except Exception:
            pass
    _MANAGER = RuntimeModelManager(device, str(Path(weights).parent))
    _MODEL = _MANAGER.load_model("MatAnyone 2")
    log("[matanyone2] model ready:", weights)
    return _MODEL


def _load_sam(checkpoint: str, device: str, log):
    global _SAM, _SAM_PRED
    if _SAM_PRED is not None:
        return _SAM_PRED
    from segment_anything import sam_model_registry, SamPredictor

    _SAM = sam_model_registry["vit_b"](checkpoint=checkpoint).to(device).eval()
    _SAM_PRED = SamPredictor(_SAM)
    log("[sam] model ready:", checkpoint)
    return _SAM_PRED


def _expand_box(prev_mask, shape, ratio=0.40):
    ys, xs = np.where(prev_mask > 0)
    if len(xs) == 0:
        return None
    x0, x1 = int(xs.min()), int(xs.max())
    y0, y1 = int(ys.min()), int(ys.max())
    bw, bh = max(1, x1 - x0), max(1, y1 - y0)
    pad_x, pad_y = int(bw * ratio), int(bh * ratio)
    h, w = shape[:2]
    return np.array([
        max(0, x0 - pad_x), max(0, y0 - pad_y),
        min(w - 1, x1 + pad_x), min(h - 1, y1 + pad_y),
    ], dtype=np.float32)


def _sam_box_mask(rgb, prev_mask, sam_pred, prefer_score=False, prefer_large=False):
    """Segment the character/effect inside a box around the previous mask."""
    box = _expand_box(prev_mask, rgb.shape, 0.15)
    if box is None:
        return None
    sam_pred.set_image(rgb)
    masks, scores, _ = sam_pred.predict(box=box, multimask_output=True)
    prev_bin = prev_mask > 25
    prev_area = int(prev_bin.sum())
    best = None
    for m, sc in zip(masks, scores):
        area = int(m.sum())
        if area < max(24, int(rgb.shape[0] * rgb.shape[1] * 0.004)):
            continue
        if area > int(rgb.shape[0] * rgb.shape[1] * 0.55):
            continue
        if prefer_large:
            cost = -area
        elif prefer_score:
            cost = -float(sc)
        else:
            # 关键帧重锚定必须跟上一帧是同一个主体。此前按 prev_area*1.8
            # 追“更大”的候选，遇到浅色背景会直接选成背景，MatAnyone2 随后
            # 整段跟踪背景，Alpha 从该帧起反向。这里改为优先最大重叠。
            inter = int((m & prev_bin).sum())
            union = int((m | prev_bin).sum())
            iou = inter / max(1, union)
            ratio = abs(np.log(max(area, 1) / max(prev_area, 1)))
            cost = -iou * 2.0 + ratio * 0.6 - float(sc) * 0.05
        if best is None or cost < best[0]:
            best = (cost, m)
    if best is None:
        return None
    m = best[1].astype(np.uint8)
    # SAM can return a fragmented blast. Close small gaps and keep the main
    # connected mass; feeding a fragmented mask to MatAnyone2 makes the alpha
    # flicker into dust.
    k = max(9, int(min(rgb.shape[:2]) * 0.035) // 2 * 2 + 1)
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
    n, labels, stats, _ = cv2.connectedComponentsWithStats(m, 8)
    if n <= 1:
        return None
    max_area = int(stats[1:, cv2.CC_STAT_AREA].max())
    min_keep = max(24, int(max_area * 0.12))
    keep = np.zeros_like(m)
    for i in range(1, n):
        if int(stats[i, cv2.CC_STAT_AREA]) >= min_keep:
            keep[labels == i] = 1
    if keep.sum() == 0:
        keep = m
    keep = cv2.dilate(keep, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)), iterations=1)
    return keep


def _mask_from_frame(rgb: np.ndarray, session, prev_mask, sam_pred, log):
    """Keyframe mask: SAM box for all anchors, u2net to seed the first box."""
    from rembg import remove

    if prev_mask is not None and prev_mask.sum() > 0 and sam_pred is not None:
        m = _sam_box_mask(rgb, prev_mask, sam_pred)
        if m is not None and m.sum() > 0:
            prev_bin = prev_mask > 25
            inter = int(((m > 0) & prev_bin).sum())
            union = int(((m > 0) | prev_bin).sum())
            iou = inter / max(1, union)
            if iou >= 0.25:
                return cv2.dilate(m, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)), iterations=1)
            log("[matanyone2] SAM keyframe low IoU %.3f, fallback to u2net" % iou)

    # SAM failure / no SAM: u2net, constrained by the previous region.
    alpha = np.array(remove(Image.fromarray(rgb), session=session, only_mask=True))
    m = (alpha > 25).astype(np.uint8)
    if m.sum() == 0:
        return m
    n, labels, stats, cents = cv2.connectedComponentsWithStats(m, 8)
    min_area = max(24, int(m.shape[0] * m.shape[1] * 0.0004))
    keep = np.zeros_like(m)

    prev_region = None
    if prev_mask is not None and prev_mask.sum() > 0:
        prev_region = cv2.dilate(
            (prev_mask > 0).astype(np.uint8),
            cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (31, 31)),
            iterations=1,
        )

    for i in range(1, n):
        area = int(stats[i, cv2.CC_STAT_AREA])
        if area < min_area:
            continue
        comp = labels == i
        if prev_region is None:
            keep[comp] = 1
        elif (prev_region[comp] > 0).any():
            keep[comp] = 1

    if keep.sum() == 0:
        largest = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
        bx, by, bw, bh = (int(stats[largest, cv2.CC_STAT_LEFT]), int(stats[largest, cv2.CC_STAT_TOP]),
                          int(stats[largest, cv2.CC_STAT_WIDTH]), int(stats[largest, cv2.CC_STAT_HEIGHT]))
        pad_x, pad_y = int(bw * 0.35), int(bh * 0.35)
        for i in range(1, n):
            if int(stats[i, cv2.CC_STAT_AREA]) < min_area:
                continue
            cx, cy = cents[i]
            if (bx - pad_x) <= cx <= (bx + bw + pad_x) and (by - pad_y) <= cy <= (by + bh + pad_y):
                keep[labels == i] = 1

    if keep.sum() == 0:
        keep = m
    if prev_region is None:
        # The opening slash can split head/torso/legs into separate blobs.
        # Bridge those gaps so the tracker sees one continuous subject.
        keep = cv2.morphologyEx(
            keep, cv2.MORPH_CLOSE,
            cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (41, 41)),
        )
    keep = cv2.dilate(keep, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)), iterations=1)
    return keep


def matte_video_matanyone2(frames, job, cfg, get_session, log):
    """Overwrite each PNG frame with RGBA, using MatAnyone2 soft alpha."""
    runtime_dir = str(cfg.get("matanyone2_runtime_dir") or "")
    weights = str(cfg.get("matanyone2_weights") or "")
    if not runtime_dir or not Path(runtime_dir).is_dir():
        raise RuntimeError("MatAnyone2 runtime 目录不存在: %s" % runtime_dir)
    if not weights or not Path(weights).is_file():
        raise RuntimeError("MatAnyone2 权重不存在: %s" % weights)

    device = "cuda" if cfg.get("use_gpu") else "cpu"
    keyframe_cfg = int(cfg.get("matanyone2_keyframe") or 0)
    profile = str(cfg.get("matanyone2_profile") or "balanced")
    model = _load_model(runtime_dir, weights, device, log)

    # Import here so a missing runtime only fails this backend, not the service.
    _add_runtime(runtime_dir)
    from matanyone2.demo_core import run_matting

    # The service has already extracted the exact frame series. Load only the
    # current segment from disk; keeping every RGB frame in `frames_state` is
    # what made multi-minute 1080p clips hit the RAM ceiling.
    total = len(frames)
    if total == 0:
        raise RuntimeError("MatAnyone2 没有可处理的帧")
    with Image.open(frames[0]) as im0:
        w, h = im0.size

    # 0 / 负数 = 整段一次跟踪（短镜头最稳，避免每段重锚定的面积跳变）；
    # 正数 = 每 N 帧重锚定一次，长镜头内存紧张时用。
    keyframe = total if keyframe_cfg <= 0 else max(1, min(total, keyframe_cfg))
    # 显式分块长度优先；为兼容旧配置，仍受 keyframe 上限约束。
    seg_cfg = int(cfg.get("matanyone2_segment_frames") or 0)
    segment_len = keyframe
    if seg_cfg > 0:
        segment_len = max(1, min(seg_cfg, keyframe))
    # 段内帧数上限：关掉 cuDNN autotune 后，单次连续跟踪的显存峰值与帧数
    # 无关（实测 30 / 90 / 180 帧都是 580MB 左右），所以段长可以放宽到
    # 120 帧——多数 3–10 秒素材一次跑完，只有长片才出现第二个重锚点。
    SEGMENT_HARD_MAX = 120
    segment_len = max(1, min(segment_len, SEGMENT_HARD_MAX))
    # 分块边界重叠：新段从边界前 N 帧起跑，先把 MatAnyone2 的时序记忆热起来，
    # 再写边界后的帧；否则每段首帧会缩掉约 8–10% 的面积。
    overlap_cfg = int(cfg.get("matanyone2_segment_overlap") or 0)
    overlap = max(0, min(overlap_cfg, max(0, segment_len - 1)))
    # 均衡切段：先按上限求最少段数，再把帧数平均分配，避免出现几帧的
    # 收尾段——实测短尾段重锚定后 Alpha 面积会从 1.5% 暴涨到 10%。
    n_seg = max(1, (total + segment_len - 1) // segment_len)
    base_len, extra = divmod(total, n_seg)
    plan, cur = [], 0
    for i in range(n_seg):
        ln = base_len + (1 if i < extra else 0)
        plan.append((cur, cur + ln))
        cur += ln

    alpha_gamma = float(cfg.get("matanyone2_alpha_gamma") or 1.0)
    job["total"] = total
    job["stage"] = "load"
    _set_job_progress(job, 0, total)
    log("[matanyone2] %s: %d frames, segment=%d, overlap=%d, profile=%s"
        % (job["id"], total, segment_len, overlap, profile))

    sess = get_session()
    job["stage"] = "seed"
    log("[matanyone2] model session ready")
    sam_checkpoint = str(cfg.get("sam_checkpoint") or "")
    # 分块续接已改为直接沿用上一帧 Alpha，不再需要 SAM 重新分割；
    # 首段仍用 u2net 种子。保留变量是为兼容 _mask_from_frame 的签名。
    sam_pred = None
    if segment_len >= total:
        log("[matanyone2] whole-clip mode, skip SAM loader")

    prev_mask = None
    last_alpha = None
    for start, end in plan:
        # start 是本段需要“产出”的第一帧；seg_start 可能提前 overlap 帧，
        # 那些帧上一段已经写过，只用于给 MatAnyone2 做时序预热。
        seg_start = 0 if start == 0 else max(0, start - overlap)
        output_start = start
        seg_frames = []
        for p in frames[seg_start:end]:
            with Image.open(p) as im:
                seg_frames.append(np.asarray(im.convert("RGB")))
        if not seg_frames:
            break
        h0, w0 = seg_frames[0].shape[:2]

        # 每个分段只保留自己的帧和 Alpha；painted_images 不再复制一份，
        # masks 也不再预分配整段，避免无谓的 RAM 翻倍。
        state = {
            "origin_images": seg_frames,
            "painted_images": seg_frames,
            "masks": None,
            "logits": None,
            "select_frame_number": 0,
            "track_end_number": len(seg_frames),
            "fps": float(cfg.get("video_fps") or 24),
            "source_fps": float(cfg.get("video_fps") or 24),
            "frame_stride": 1,
            "source_size": (h0, w0),
            "working_size": (h0, w0),
            "performance_profile": profile,
        }

        rgb0 = seg_frames[0]
        if seg_start > 0:
            seed = _read_alpha(frames[seg_start - 1])
            if seed is not None:
                prev_mask = seed
        if prev_mask is not None:
            # 分块续接直接用上一帧的真实 Alpha 做种子，不再跑 SAM/u2net
            # 重新分割。重新分割会在边界把主体缩掉 8–13%，且每段都要重载
            # SAM；上一帧 Alpha 本身就是最可靠的主体掩码。
            m = cv2.dilate(
                (np.asarray(prev_mask) > 25).astype(np.uint8),
                cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)),
                iterations=1,
            )
        else:
            m = _point_seed(job, w0, h0, log)
            if m is None:
                m = _mask_from_frame(rgb0, sess, None, sam_pred, log)
        job["stage"] = "matte"
        if m.sum() == 0:
            if prev_mask is not None and np.asarray(prev_mask).sum() > 0:
                m = (np.asarray(prev_mask) > 25).astype(np.uint8)
            else:
                m = _mask_from_frame(rgb0, sess, None, sam_pred, log)
            if m.sum() == 0:
                # Never hand an all-zero mask to the tracker.
                m[max(0, m.shape[0] // 4):max(1, m.shape[0] * 3 // 4),
                  max(0, m.shape[1] // 4):max(1, m.shape[1] * 3 // 4)] = 1

        try:
            _fg, alpha_list, _ = run_matting(
                model, state, m, profile, device,
                start_frame=0, end_frame=len(seg_frames), refine_iter=0,
                progress_cb=lambda d, _t: _set_job_progress(
                    job, seg_start + d, total,
                    percent=(seg_start + d) * 90.0 / total,
                ),
                return_frames=False,
            )
        except Exception as e:
            log("[matanyone2] segment %d-%d failed: %s" % (start, end, str(e)[:300]))
            raise

        # 段内方向自检：MatAnyone2 在个别关键帧会把背景当成跟踪目标，
        # 输出的 Alpha 与输入的 seed mask 正好互补。若首帧 Alpha 与 mask
        # 的互补重叠明显高于正向重叠，就整段翻转，避免一帧反向带崩后续。
        seg_flip = False
        if len(alpha_list) > 0:
            first = np.asarray(alpha_list[0])
            if first.ndim == 3:
                first = first[:, :, 0]
            fg = first > 127
            m_bin = m > 0
            iou_fg = float((fg & m_bin).sum()) / max(1.0, float((fg | m_bin).sum()))
            iou_bg = float(((~fg) & m_bin).sum()) / max(1.0, float(((~fg) | m_bin).sum()))
            if iou_bg > iou_fg * 1.15:
                seg_flip = True
                log("[matanyone2] segment %d-%d alpha reversed (fg=%.3f bg=%.3f), corrected"
                    % (start, end, iou_fg, iou_bg))

        last_alpha = None
        for j, a in enumerate(alpha_list):
            gi = seg_start + j
            if gi >= end or j >= len(seg_frames):
                break
            aa = np.asarray(a)
            if aa.ndim == 3:
                aa = aa[:, :, 0]
            if seg_flip:
                aa = 255 - aa
            if alpha_gamma != 1.0:
                # MatAnyone2 的软 Alpha 在发丝/轮廓外侧会留一层很薄的
                # 半透明带。0.65 的 Gamma 把边缘压得更实，减少绿幕下发紫、
                # 发灰的“雾边”，同时保留发丝尖端的层次。
                aa = np.clip((aa.astype(np.float32) / 255.0) ** alpha_gamma * 255.0, 0, 255).astype(np.uint8)
            last_alpha = aa
            if gi < output_start:
                # 重叠预热帧：上一段已经写过，不再覆盖，也不重复计进度。
                continue
            rgba = np.dstack([seg_frames[j], aa])
            # 中间 PNG 只给 ffmpeg 读，压缩等级 1 足够；默认 6 会在 720p
            # RGBA 上多花约 2 秒，纯属浪费。
            Image.fromarray(rgba, "RGBA").save(frames[gi], compress_level=1)
            _set_job_progress(
                job, gi + 1, total,
                percent=90.0 * (gi + 1) / total,
            )
            # 写完立刻扔掉这一帧的 alpha：整段 alpha_list 一起留着会让
            # 720p 长片多压几百 MB，和帧数组叠加正好顶到换页阈值。
            alpha_list[j] = None
            del rgba, aa
        # 下一段用本段最后一帧的真实 Alpha 做种子，比复用段首 mask 更连续。
        prev_mask = last_alpha if last_alpha is not None else m
        log("[matanyone2] %s: segment %d-%d, output %d-%d, %d/%d"
            % (job["id"], seg_start, end, output_start, end, min(end, total), total))

        del seg_frames, alpha_list, state
        gc.collect()
        # 每段结束就把显存缓存还掉：不还的话下一段会在 8GB 卡上撞到碎片化，
        # 进而回落 CPU 或直接 CUDA OOM。
        _free_gpu_cache()

    gc.collect()
    _free_gpu_cache()
    return total
