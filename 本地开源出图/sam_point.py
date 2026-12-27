"""点选主体：用 SAM 按用户的落点生成首帧掩码。

被 matte_server 的 /sam-point 以子进程方式调用，跑完退出——SAM 的显存不会
常驻，避免和 MatAnyone2 抢 8GB 显存。

用法：
  python sam_point.py --src <视频或图片> --points "0.235,0.63;0.25,0.5" \
      --out <mask.png> --preview <preview.jpg> --size 720 \
      --ckpt <sam_vit_b.pth> --ffmpeg <ffmpeg.exe>

points 为归一化坐标，前缀 - 表示反选（"0.1,0.2;-0.5,0.6"）。
输出最后一行 JSON：{"ok":true,"area":0.019,...}
"""
import argparse
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

MAX_AREA = 0.45      # 单个落点允许的最大占比，挡掉「整块背景」
MIN_AREA = 0.0015


def extract_frame(src: Path, size: int, ffmpeg: Path) -> np.ndarray:
    tmp = Path(tempfile.mkdtemp(prefix="sampoint_")) / "f0.png"
    cmd = [str(ffmpeg), "-y", "-hide_banner", "-loglevel", "error",
           "-i", str(src), "-frames:v", "1",
           "-vf", "scale=%d:-2:flags=lanczos" % size, str(tmp)]
    r = subprocess.run(cmd, capture_output=True, text=True, timeout=120)
    if r.returncode != 0 or not tmp.is_file():
        raise RuntimeError("抽帧失败：" + (r.stderr or "")[-300:])
    with Image.open(tmp) as im:
        return np.asarray(im.convert("RGB"))


def parse_points(raw: str):
    pts, labels = [], []
    for seg in raw.replace(" ", "").split(";"):
        if not seg:
            continue
        neg = seg.startswith("-")
        if neg:
            seg = seg[1:]
        x, y = seg.split(",")[:2]
        pts.append([float(x), float(y)])
        labels.append(0 if neg else 1)
    if not pts:
        raise ValueError("没有有效落点")
    return np.array(pts, dtype=np.float32), np.array(labels, dtype=np.int32)


def point_box(pts, labels, w, h):
    """按落点画一个「人形」外扩框：左右 +0.10w，上下 +0.17h。"""
    pos = pts[labels == 1] if (labels == 1).any() else pts
    xs = pos[:, 0] * w
    ys = pos[:, 1] * h
    pad_x, pad_y = 0.10 * w, 0.17 * h
    return np.array([max(0, xs.min() - pad_x), max(0, ys.min() - pad_y),
                     min(w - 1, xs.max() + pad_x), min(h - 1, ys.max() + pad_y)],
                    dtype=np.float32)


def collect(pred, pts, labels, w, h):
    """跑两遍：纯点 / 点+框，把 6 个候选汇总成统一列表。"""
    out = []
    for kw in ({}, {"box": point_box(pts, labels, w, h)}):
        masks, scores, _ = pred.predict(
            point_coords=pts * np.array([w, h], dtype=np.float32),
            point_labels=labels,
            multimask_output=True, **kw)
        for m, sc in zip(masks, scores):
            out.append((m.astype(np.uint8), float(sc)))
    return out


def pick(cands, pts, labels, w, h):
    """只保留「盖住所有正选点、面积合理」的候选，再按分数取最优。"""
    pos = pts[labels == 1] if (labels == 1).any() else pts
    neg = pts[labels == 0]
    probe_pos = [np.zeros((h, w), np.uint8) for _ in pos]
    for i, (qx, qy) in enumerate(pos):
        cv2.circle(probe_pos[i], (int(qx * w), int(qy * h)), 6, 1, -1)
    probe_neg = [np.zeros((h, w), np.uint8) for _ in neg]
    for i, (qx, qy) in enumerate(neg):
        cv2.circle(probe_neg[i], (int(qx * w), int(qy * h)), 6, 1, -1)

    best = None
    for m, sc in cands:
        area = float(m.sum()) / float(w * h)
        if area < MIN_AREA or area > MAX_AREA:
            continue
        hit = sum(1 for p in probe_pos if (m & p).any())
        if hit < len(probe_pos):
            continue
        if any((m & p).sum() > 0.02 * m.sum() for p in probe_neg):
            continue
        # 全部落点命中优先，其次分数，最后偏小的（更贴合点选主体）
        key = (hit, round(sc, 3), -area)
        if best is None or key > best[0]:
            best = (key, m, sc, area)
    return best


def clean_mask(mask: np.ndarray, pts, labels, shape):
    """只保留包含落点的那块连通区域，补小洞、轻微外扩。"""
    h, w = shape
    k = max(3, int(min(h, w) * 0.012) // 2 * 2 + 1)
    m = cv2.morphologyEx(mask, cv2.MORPH_CLOSE,
                         cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
    n, lab, stats, _ = cv2.connectedComponentsWithStats(m, 8)
    if n <= 1:
        return m
    pos = pts[labels == 1] if (labels == 1).any() else pts
    seeds = set()
    for qx, qy in pos:
        yy = int(min(h - 1, max(0, qy * h)))
        xx = int(min(w - 1, max(0, qx * w)))
        s = int(lab[yy, xx])
        if s > 0:
            seeds.add(s)
    if not seeds:
        seeds = {1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))}
    keep = np.isin(lab, list(seeds)).astype(np.uint8)
    keep = cv2.dilate(keep, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)), iterations=1)
    return keep


def run_sam(rgb, pts, labels, ckpt: Path, device: str):
    """在指定设备上跑一遍 SAM，返回候选掩码列表。

    显存/内存要点：SAM vit_b 在本机峰值提交约 1.86GB，其中大头是 1024×1024 的
    image embedding 和 cuDNN 自动调优的临时 workspace。这里关掉 autotune
    （分辨率固定、用不上）、整个推理放进 inference_mode（不建图，不留中间
    activation），并把显存上限压在 4GB 出头，避免和 MatAnyone2 抢 8GB 卡。
    """
    import torch
    from segment_anything import sam_model_registry, SamPredictor

    try:
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = False
    except Exception:
        pass
    if device == "cuda":
        try:
            torch.cuda.set_per_process_memory_fraction(0.55)
        except Exception:
            pass

    h, w = rgb.shape[:2]
    with torch.inference_mode():
        sam = sam_model_registry["vit_b"](checkpoint=str(ckpt)).to(device).eval()
        pred = SamPredictor(sam)
        pred.set_image(rgb)
        cands = collect(pred, pts, labels, w, h)
    del pred, sam
    if device == "cuda":
        try:
            torch.cuda.empty_cache()
        except Exception:
            pass
    return cands


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--points", default="")
    ap.add_argument("--x", type=float, default=-1)
    ap.add_argument("--y", type=float, default=-1)
    ap.add_argument("--out", required=True)
    ap.add_argument("--preview", required=True)
    ap.add_argument("--size", type=int, default=720)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--ffmpeg", required=True)
    ap.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu"])
    a = ap.parse_args()

    src, ckpt = Path(a.src), Path(a.ckpt)
    if not src.is_file():
        raise SystemExit(json.dumps({"ok": False, "error": "源文件不存在"}, ensure_ascii=False))
    if not ckpt.is_file():
        raise SystemExit(json.dumps({"ok": False, "error": "SAM 权重不存在"}, ensure_ascii=False))

    raw = a.points or ("%s,%s" % (a.x, a.y))
    pts, labels = parse_points(raw)

    rgb = extract_frame(src, a.size, Path(a.ffmpeg))
    h, w = rgb.shape[:2]

    import os
    import torch
    if a.device in ("cuda", "cpu"):
        device = a.device
    else:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cpu":
        # CPU 版不初始化 CUDA，省掉整套 cuDNN/cuBLAS 的提交内存。
        # 线程数刻意压到 2–4：16 核上开满反而更慢（线程 arena 抢内存），
        # 实测 2 线程 25.7s / 4352MB，8 线程 34.5s / 4811MB。
        n = 2
        os.environ.setdefault("OMP_NUM_THREADS", str(n))
        os.environ.setdefault("MKL_NUM_THREADS", str(n))
        try:
            torch.set_num_threads(n)
        except Exception:
            pass
    try:
        cands = run_sam(rgb, pts, labels, ckpt, device)
    except Exception as e:  # noqa: BLE001
        # 显存被 MatAnyone2/ComfyUI 占满时退 CPU：720p 单点约 4–6 秒，
        # 换来的是「点选一定能出结果」，比让用户看到 10054 断连好。
        if device == "cuda" and "out of memory" in str(e).lower():
            print(json.dumps({"ok": False, "warn": "cuda oom, retry cpu"}, ensure_ascii=False))
            try:
                torch.cuda.empty_cache()
            except Exception:
                pass
            device = "cpu"
            cands = run_sam(rgb, pts, labels, ckpt, device)
        else:
            raise

    best = pick(cands, pts, labels, w, h)
    if best is None:
        m = np.zeros((h, w), np.uint8)
        for qx, qy in pts[labels == 1]:
            cv2.circle(m, (int(qx * w), int(qy * h)), max(8, int(min(h, w) * 0.03)), 1, -1)
        score = 0.0
    else:
        _, m, score, _ = best
    m = clean_mask(m, pts, labels, (h, w))

    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray((m * 255).astype(np.uint8), mode="L").save(out)

    # 预览：原帧 + 红色蒙版 + 落点标记
    vis = rgb.copy()
    tint = np.zeros_like(vis)
    tint[:, :, 0] = 255
    sel = m.astype(bool)
    vis[sel] = (vis[sel] * 0.55 + tint[sel] * 0.45).astype(np.uint8)
    for qx, qy, lb in zip(pts[:, 0], pts[:, 1], labels):
        p = (int(qx * w), int(qy * h))
        col = (90, 230, 160) if lb == 1 else (255, 120, 120)
        cv2.drawMarker(vis, p, (255, 255, 255), cv2.MARKER_CROSS, 20, 1, cv2.LINE_AA)
        cv2.circle(vis, p, 10, col, 2, cv2.LINE_AA)
    Image.fromarray(vis).save(Path(a.preview), quality=86, subsampling=1)

    print(json.dumps({"ok": True,
                      "area": round(float(m.sum()) / float(h * w), 4),
                      "score": round(float(score), 3),
                      "points": int(len(pts)),
                      "device": device,
                      "w": w, "h": h}, ensure_ascii=False))


if __name__ == "__main__":
    try:
        main()
    except SystemExit:
        raise
    except Exception as e:  # noqa: BLE001
        print(json.dumps({"ok": False, "error": str(e)[:400]}, ensure_ascii=False))
        sys.exit(1)
