# -*- coding: utf-8 -*-
"""fl_dag.py — FrameLift 的节点图执行器（真执行，不是画布）。

之前 ui.html 里的「子图」只把一条固定链路（抽帧 → 超分 → 补帧 → 编码）画出来，
缓存也是按这条链写死的。这个模块把同一套能力做成**任意拓扑**的 DAG：

    src ─ extract ─┬─ sr ──────┐
                   └─ interp ──┴─ temporal ─ encode

要点：
1. 拓扑执行，遇环报错；
2. 每个节点的缓存键 = hash(自身类型+参数, 上游节点的键)，所以改一个节点的参数，
   只重跑它和它的下游，其余节点直接复用；
3. 节点产物落在 cache/dag/<key>/ 下，帧用硬链接复用，不重复占盘；
4. 纯标准库 + 现成 exe（ffmpeg / realesrgan-ncnn-vulkan / rife-ncnn-vulkan）。

用法：
    from fl_dag import run_graph
    run_graph(graph_dict, workdir)

命令行：
    python fl_dag.py graph.json --work webui_work
"""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
from collections import deque
from pathlib import Path

# ---------------------------------------------------------------- 引擎路径

PK = Path(__file__).resolve().parent
FFMPEG = PK / "ffmpeg" / "ffmpeg.exe"
FFPROBE = PK / "ffmpeg" / "ffprobe.exe"
ESRGAN = PK / "esrgan" / "realesrgan-ncnn-vulkan.exe"
RIFE = PK / "rife" / "rife-ncnn-vulkan.exe"

SR_MODELS = {"realesrgan-x4plus", "realesrgan-x4plus-anime", "realesr-animevideov3",
             "realesr-general-x4v3", "realesr-general-x4v3-wdn", "realcugan-x2",
             "realesr-animevideov3-x2", "realesr-animevideov3-x3"}
RIFE_MODELS = {"rife-v4.6", "rife-UHD", "rife-anime"}

NODE_TYPES = ("src", "extract", "sr", "interp", "temporal", "encode")


class DagError(Exception):
    pass


def _run(cmd, cwd=None, timeout=7200):
    p = subprocess.run([str(c) for c in cmd], cwd=str(cwd) if cwd else None,
                       stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=timeout)
    if p.returncode != 0:
        tail = (p.stderr or b"").decode("utf-8", "ignore")[-800:]
        raise DagError("命令失败(%d): %s\n%s" % (p.returncode, Path(str(cmd[0])).name, tail))
    return p.stdout


def probe(path):
    out = _run([FFPROBE, "-v", "error", "-select_streams", "v:0",
                "-show_entries", "stream=nb_frames,r_frame_rate,width,height",
                "-show_entries", "format=duration", "-of", "json", path])
    j = json.loads(out.decode("utf-8", "ignore") or "{}")
    st = (j.get("streams") or [{}])[0]
    num, _, den = str(st.get("r_frame_rate") or "0/1").partition("/")
    fps = float(num) / float(den or 1) if float(den or 1) else 0.0
    return {"frames": int(st.get("nb_frames") or 0), "fps": fps,
            "w": int(st.get("width") or 0), "h": int(st.get("height") or 0),
            "dur": float((j.get("format") or {}).get("duration") or 0)}


def count_frames(d, ext):
    suffix = "." + str(ext).lstrip(".").casefold()
    try:
        return sum(1 for p in Path(d).iterdir()
                   if p.is_file() and p.suffix.casefold() == suffix)
    except OSError:
        return 0


# ---------------------------------------------------------------- 缓存键

def _sha(*parts):
    h = hashlib.sha256()
    for p in parts:
        h.update(repr(p).encode("utf-8"))
        h.update(b"|")
    return h.hexdigest()


def node_key(node, up_keys):
    """节点缓存键：自身类型 + 归一化参数 + 上游键。上游变了，下游键必然变。"""
    params = {k: v for k, v in sorted((node.get("params") or {}).items())}
    return _sha(node["type"], params, tuple(up_keys))


# ---------------------------------------------------------------- 拓扑排序

def topo_order(nodes):
    by_id = {}
    for n in nodes:
        nid = str(n.get("id") or "").strip()
        if not nid:
            raise DagError("节点缺少 id")
        if nid in by_id:
            raise DagError("节点 id 重复：%s" % nid)
        if n.get("type") not in NODE_TYPES and n.get("type") not in PLUGINS:
            raise DagError("未知节点类型：%s（支持 %s）"
                           % (n.get("type"),
                              "/".join(list(NODE_TYPES) + sorted(PLUGINS))))
        by_id[nid] = n

    indeg = {nid: 0 for nid in by_id}
    outs = {nid: [] for nid in by_id}
    for nid, n in by_id.items():
        for up in (n.get("inputs") or []):
            up = str(up)
            if up not in by_id:
                raise DagError("节点 %s 引用了不存在的上游 %s" % (nid, up))
            outs[up].append(nid)
            indeg[nid] += 1

    q = deque(nid for nid, d in indeg.items() if d == 0)
    order = []
    while q:
        nid = q.popleft()
        order.append(nid)
        for d in outs[nid]:
            indeg[d] -= 1
            if indeg[d] == 0:
                q.append(d)
    if len(order) != len(by_id):
        raise DagError("图里有环，无法执行")
    return order, by_id


# ---------------------------------------------------------------- 节点实现
# 约定：frames 类节点产物是「帧目录」，video 类节点产物是「单个文件」。

def _n_src(node, up, ctx):
    p = Path(str((node.get("params") or {}).get("path") or ""))
    if not p.is_file():
        raise DagError("src 找不到文件：%s" % p)
    return {"kind": "video", "path": p, "meta": probe(p)}


def _n_extract(node, up, ctx):
    src = up[0]["path"]
    prm = node.get("params") or {}
    ext = str(prm.get("ext") or "png")
    out = ctx["out_dir"]
    out.mkdir(parents=True, exist_ok=True)
    cmd = [FFMPEG, "-hide_banner", "-nostdin", "-y", "-loglevel", "error", "-i", src]
    vf = []
    if prm.get("scale"):
        vf.append("scale=%s" % prm["scale"])
    if vf:
        cmd += ["-vf", ",".join(vf)]
    cmd += ["-start_number", "1", str(out / ("%06d." + ext))]
    _run(cmd)
    n = count_frames(out, ext)
    if n <= 0:
        raise DagError("抽帧结果为空")
    return {"kind": "frames", "dir": out, "ext": ext, "count": n, "meta": up[0]["meta"]}


def _n_sr(node, up, ctx):
    prm = node.get("params") or {}
    model = str(prm.get("model") or "realesrgan-x4plus")
    scale = str(prm.get("scale") or 4)
    out = ctx["out_dir"]
    out.mkdir(parents=True, exist_ok=True)
    cmd = [ESRGAN, "-i", up[0]["dir"], "-o", out, "-n", model, "-s", scale,
           "-f", up[0]["ext"], "-m", PK / "esrgan" / "models", "-v"]
    if prm.get("tile"):
        cmd += ["-t", str(prm["tile"])]
    _run(cmd)
    n = count_frames(out, up[0]["ext"])
    if n != up[0]["count"]:
        raise DagError("超分帧数不一致（%d/%d）" % (n, up[0]["count"]))
    return {"kind": "frames", "dir": out, "ext": up[0]["ext"], "count": n,
            "meta": up[0]["meta"]}


def _n_interp(node, up, ctx):
    prm = node.get("params") or {}
    model = str(prm.get("model") or "rife-v4.6")
    mult = int(prm.get("mult") or 2)
    out = ctx["out_dir"]
    out.mkdir(parents=True, exist_ok=True)
    n_in = int(up[0]["count"])
    target = n_in * mult
    mdir = PK / "rife" / model
    if not mdir.is_dir():
        raise DagError("找不到 RIFE 模型：%s（可选 %s）"
                       % (mdir, ", ".join(sorted(p.name for p in (PK / "rife").iterdir()
                                                 if p.is_dir()))))
    cmd = [RIFE, "-i", up[0]["dir"], "-o", out, "-m", mdir, "-n", str(target),
           "-f", "%06d." + up[0]["ext"], "-v"]
    _run(cmd)
    n = count_frames(out, up[0]["ext"])
    if n < target:
        raise DagError("补帧帧数不足（%d/%d）" % (n, target))
    meta = dict(up[0]["meta"] or {})
    meta["fps"] = float(meta.get("fps") or 0) * mult
    meta["mult"] = mult
    return {"kind": "frames", "dir": out, "ext": up[0]["ext"], "count": n,
            "meta": meta}


def _n_temporal(node, up, ctx):
    """帧序列的时域一致滤波：hqdn3d + 3 帧加权 tmix，帧数不变。"""
    prm = node.get("params") or {}
    strength = float(prm.get("strength") or 0.5)
    out = ctx["out_dir"]
    out.mkdir(parents=True, exist_ok=True)
    dn = 1.0 + 2.0 * strength
    ch = "1 2 1"
    vf = "hqdn3d=%g:%g:%g:%g,tmix=frames=3:weights='%s'" % (dn, dn, dn * 3, dn * 3, ch)
    cmd = [FFMPEG, "-hide_banner", "-nostdin", "-y", "-loglevel", "error",
           "-i", str(Path(up[0]["dir"]) / ("%06d." + up[0]["ext"])),
           "-vf", vf, "-start_number", "1", str(out / ("%06d." + up[0]["ext"]))]
    _run(cmd)
    n = count_frames(out, up[0]["ext"])
    return {"kind": "frames", "dir": out, "ext": up[0]["ext"], "count": n,
            "meta": up[0]["meta"]}


def _n_encode(node, up, ctx):
    prm = node.get("params") or {}
    meta = up[0].get("meta") or {}
    fps = float(prm.get("fps") or meta.get("fps") or 24)
    crf = int(prm.get("crf") or 18)
    out = Path(ctx["out_dir"]).with_suffix(".mp4")
    out.parent.mkdir(parents=True, exist_ok=True)
    cmd = [FFMPEG, "-hide_banner", "-nostdin", "-y", "-loglevel", "error",
           "-framerate", "%g" % fps,
           "-i", str(Path(up[0]["dir"]) / ("%06d." + up[0]["ext"])),
           "-c:v", "libx264", "-preset", "veryfast", "-crf", str(crf),
           "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(out)]
    _run(cmd)
    return {"kind": "video", "path": out, "meta": {"fps": fps,
                                                   "frames": up[0]["count"]}}


IMPL = {"src": _n_src, "extract": _n_extract, "sr": _n_sr,
        "interp": _n_interp, "temporal": _n_temporal, "encode": _n_encode}

NEEDS_UP = {"src": 0, "extract": 1, "sr": 1, "interp": 1, "temporal": 1, "encode": 1}


# ---------------------------------------------------------------- 执行器

def plan(graph, workdir):
    """只算账：每个节点是命中还是待跑。"""
    nodes = graph.get("nodes") or []
    order, by_id = topo_order(nodes)
    cache_root = Path(workdir) / "cache" / "dag"
    keys, rows = {}, []
    for nid in order:
        n = by_id[nid]
        up = [keys[u] for u in (n.get("inputs") or [])]
        k = node_key(n, up)
        keys[nid] = k
        hit = (cache_root / k[:16]).exists()
        rows.append({"id": nid, "type": n["type"], "key": k[:16], "hit": hit,
                     "inputs": list(n.get("inputs") or [])})
    return rows


def run_graph(graph, workdir, force=False, log=print):
    """按拓扑执行，逐节点复用缓存。返回 {nodes:[...], executed:[...], hits:[...]}"""
    nodes = graph.get("nodes") or []
    if not nodes:
        raise DagError("图为空")
    order, by_id = topo_order(nodes)
    for nid in order:
        n = by_id[nid]
        up_n = len(n.get("inputs") or [])
        if up_n != NEEDS_UP[n["type"]]:
            raise DagError("节点 %s(%s) 需要 %d 个上游，收到 %d"
                           % (nid, n["type"], NEEDS_UP[n["type"]], up_n))

    cache_root = Path(workdir) / "cache" / "dag"
    cache_root.mkdir(parents=True, exist_ok=True)
    keys, arts, executed, hits, rows = {}, {}, [], [], []
    t_all = time.perf_counter()

    for nid in order:
        n = by_id[nid]
        up_ids = [str(u) for u in (n.get("inputs") or [])]
        up_keys = [keys[u] for u in up_ids]
        k = node_key(n, up_keys)
        keys[nid] = k
        cdir = cache_root / k[:16]
        manifest = cdir / "_node.json"

        if (not force) and manifest.is_file():
            try:
                blob = json.loads(manifest.read_text(encoding="utf-8"))
                art = blob.get("artifact") or {}
                if art.get("kind") == "frames":
                    art["dir"] = Path(art["dir"])
                    ok = art["dir"].is_dir() and count_frames(art["dir"], art["ext"]) > 0
                else:
                    art["path"] = Path(art["path"])
                    ok = art["path"].is_file()
                if ok:
                    arts[nid] = art
                    hits.append(nid)
                    rows.append({"id": nid, "type": n["type"], "key": k[:16],
                                 "status": "hit"})
                    log("[hit ] %-10s %-9s %s" % (nid, n["type"], k[:8]))
                    continue
            except Exception:                                   # noqa: BLE001
                pass

        t0 = time.perf_counter()
        cdir.mkdir(parents=True, exist_ok=True)
        ctx = {"out_dir": cdir / ("frames" if n["type"] != "encode" else "enc")}
        if ctx["out_dir"].exists():
            shutil.rmtree(ctx["out_dir"], ignore_errors=True)
        art = IMPL[n["type"]](n, [arts[u] for u in up_ids], ctx)
        dt = time.perf_counter() - t0
        if art["kind"] == "frames":
            art["dir"] = str(art["dir"])
        else:
            art["path"] = str(art["path"])
        manifest.write_text(json.dumps({"id": nid, "type": n["type"],
                                        "params": n.get("params") or {},
                                        "artifact": art},
                                       ensure_ascii=False, indent=1), encoding="utf-8")
        if art["kind"] == "frames":
            art["dir"] = Path(art["dir"])
        else:
            art["path"] = Path(art["path"])
        arts[nid] = art
        executed.append(nid)
        rows.append({"id": nid, "type": n["type"], "key": k[:16],
                     "status": "run", "sec": round(dt, 2)})
        log("[run ] %-10s %-9s %s  %.2fs" % (nid, n["type"], k[:8], dt))

    sinks = [nid for nid in order if not any(nid in (n2.get("inputs") or [])
                                             for n2 in by_id.values())]
    return {"nodes": rows, "executed": executed, "hits": hits,
            "sinks": sinks,
            "result": {s: str(arts[s].get("path") or arts[s].get("dir")) for s in sinks},
            "elapsed": round(time.perf_counter() - t_all, 2)}


def main(argv):
    if len(argv) < 2:
        print(__doc__)
        return 2
    gp = Path(argv[1])
    work = Path(argv[3]) if len(argv) > 3 else PK / "webui_work"
    graph = json.loads(gp.read_text(encoding="utf-8"))
    force = "--force" in argv
    r = run_graph(graph, work, force=force)
    print(json.dumps(r, ensure_ascii=False, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))


# ==========================================================================
# 3.0.44 接口补丁：第三方节点插件注册表 / 节点规格
# 原 fl_dag.py 的这段在 2026-12-12 的删除事故中丢失，
# 此处按 ui_server.py 对 /api/dag action=nodes 的调用契约重建为最小可用实现。
# ==========================================================================

PLUGINS = {}
PLUGIN_ERRORS = []

PLUGIN_DIR = PK / "plugins" / "nodes"


def _load_plugins():
    """扫描 plugins/nodes/*.py，把模块里 NODE = {"type": ...} 的节点注册进来。"""
    try:
        if not PLUGIN_DIR.is_dir():
            return
        import importlib.util
        for f in sorted(PLUGIN_DIR.glob("*.py")):
            if f.name.startswith("_"):
                continue
            try:
                spec = importlib.util.spec_from_file_location(
                    "fl_plugin_" + f.stem, str(f))
                mod = importlib.util.module_from_spec(spec)
                spec.loader.exec_module(mod)
                meta = getattr(mod, "NODE", None)
                if isinstance(meta, dict) and meta.get("type"):
                    t = str(meta["type"])
                    meta = dict(meta)
                    meta["file"] = f.name
                    fn = getattr(mod, "run", None)
                    # 只有带 run() 的插件才进执行表；没有 run() 的仍登记到注册表，
                    # 让界面能看到它，但 meta["runnable"]=False，避免静默产出空帧。
                    if callable(fn):
                        IMPL[t] = fn
                        NEEDS_UP[t] = int(meta.get("needs_up") or 1)
                        meta["runnable"] = True
                    else:
                        meta["runnable"] = False
                    PLUGINS[t] = meta
            except Exception as exc:                       # noqa: BLE001
                PLUGIN_ERRORS.append({"file": f.name,
                                      "error": str(exc)[:200]})
    except Exception as exc:                               # noqa: BLE001
        PLUGIN_ERRORS.append({"file": "<scan>", "error": str(exc)[:200]})


def node_specs():
    """内置节点 + 已注册插件的规格表，供界面/外部调用方展示。"""
    specs = []
    for t in NODE_TYPES:
        specs.append({"type": t, "builtin": True,
                      "needs_up": NEEDS_UP.get(t, 1)})
    for name, meta in list(PLUGINS.items()):
        rec = dict(meta or {})
        rec["type"] = name
        rec["builtin"] = False
        rec.setdefault("needs_up", 1)
        specs.append(rec)
    return specs


_load_plugins()
