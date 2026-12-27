# -*- coding: utf-8 -*-
"""示例插件：帧序列锐化。

放在 plugins/nodes/ 下即被 fl_dag 自动加载，注册为节点类型 "sharpen"。
用途是跑通第三方节点链路，同时真能用：对上游帧做 UnsharpMask，逐帧输出。

    NODE  dict   节点元信息（type / label / params / needs_up）
    run() 函数   真正执行：入参 (node, up, ctx)，返回 artifact

约定：
    up[0]  上游产物 {"kind": "frames", "dir": Path, "ext": "png"}
    ctx    {"out_dir": Path}，输出必须写到这里
    返回   {"kind": "frames", "dir": Path, "ext": str, "count": int}
"""
from __future__ import annotations

import shutil
from pathlib import Path

NODE = {
    "type": "sharpen",
    "label": "锐化（示例插件）",
    "needs_up": 1,
    "params": {
        "amount": {"type": "float", "default": 1.0, "min": 0.0, "max": 3.0,
                   "label": "强度"},
    },
}


def run(node, up, ctx):
    src = Path(up[0]["dir"])
    ext = str(up[0].get("ext") or "png")
    out = Path(ctx["out_dir"])
    out.mkdir(parents=True, exist_ok=True)
    p = float((node.get("params") or {}).get("amount") or 1.0)
    p = max(0.0, min(3.0, p))
    files = sorted(src.glob("*." + ext))
    if not files:
        raise RuntimeError("上游没有 %s 帧：%s" % (ext, src))

    mode = "unsharp"
    try:
        from PIL import Image, ImageFilter
        for f in files:
            with Image.open(f) as im:
                im = im.convert("RGB")
                im = im.filter(ImageFilter.UnsharpMask(
                    radius=1.5, percent=int(80 * p), threshold=3))
                im.save(out / f.name)
    except Exception:
        # 没有 Pillow 时退化为直通复制：插件仍可跑通，不把整张图卡死
        mode = "passthrough"
        for f in files:
            shutil.copy2(f, out / f.name)

    return {"kind": "frames", "dir": out, "ext": ext,
            "count": len(list(out.glob("*." + ext))), "mode": mode}
