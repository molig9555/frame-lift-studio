# -*- coding: utf-8 -*-
"""fl_pro_np —— 带 numpy 的转包执行器。

7860 的本地服务主进程只带标准库，可能没有 numpy。fl_pro 会把「体检 / 重复帧 /
时序一致」这三件事转包到这里：

    参数走 stdin（JSON: {"fn": 函数名, "kw": 参数字典}）
    结果走 stdout（JSON: 函数原本的返回 dict）

本脚本用随包的 torch_interp\\python\\python.exe 跑（3.13 + numpy 都在），
所以进来之后走的是 fl_pro 的真实计算路径；FL_PRO_NP_CHILD=1 保证不会再转包回自己。
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

os.environ["FL_PRO_NP_CHILD"] = "1"

_ROOT = Path(__file__).resolve().parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import fl_pro  # noqa: E402


def _default(o):
    if isinstance(o, Path):
        return str(o)
    try:
        return float(o)
    except Exception:
        return str(o)


def main() -> int:
    try:
        raw = sys.stdin.buffer.read().decode("utf-8", "replace")
        job = json.loads(raw or "{}")
    except Exception as e:                                     # noqa: BLE001
        print(json.dumps({"ok": False, "error": "参数解析失败：%r" % (e,)},
                         ensure_ascii=False))
        return 2

    fn = str(job.get("fn") or "")
    kw = job.get("kw") or {}
    func = getattr(fl_pro, fn, None)
    if not callable(func):
        print(json.dumps({"ok": False, "error": "fl_pro 里没有这个函数：" + fn},
                         ensure_ascii=False))
        return 2

    try:
        res = func(**kw)
    except Exception as e:                                     # noqa: BLE001
        print(json.dumps({"ok": False,
                          "error": "%s: %s" % (type(e).__name__, str(e)[:300])},
                         ensure_ascii=False))
        return 1

    print(json.dumps(res, ensure_ascii=False, default=_default))
    return 0


if __name__ == "__main__":
    sys.exit(main())
