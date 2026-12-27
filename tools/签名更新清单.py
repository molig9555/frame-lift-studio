#!/usr/bin/env python3
# -*- coding: utf-8 -*-
r"""FrameLift Studio 更新清单签名工具（作者侧；不参与客户端运行）。

为什么需要它
------------
`update_sync.py` 从更新源拉 `update_manifest.json`，而清单里的 `sha256` 与文件
列表同出一源 —— 那只是「防传输损坏」，不是「防伪造」。任何人只要能写这个仓库
（或拿到仓库账号），就可以给全部客户端推送任意代码。

给清单加 Ed25519 签名后，客户端内置公钥，验签不过就拒绝更新。

三步走
------
1) 生成密钥对（只做一次。私钥离线保存，**不要**放进发布目录或仓库）：

       python tools\签名更新清单.py --gen-key --out D:\FrameLift_secret\update_signing.key

   输出里有 64 位十六进制的**公钥**，把它填进 `update_sync.py` 的
   `UPDATE_PUBKEY_HEX = ""` 并重新发包 —— 从那一刻起客户端强制验签。

2) 每次发版给清单签名。可以单独跑：

       python tools\签名更新清单.py --sign --key D:\FrameLift_secret\update_signing.key

   也可以让发布脚本一步完成：

       python 发布更新.py --version 3.0.32 --sign-key D:\FrameLift_secret\update_signing.key

3) 本机自检：

       python tools\签名更新清单.py --verify

签的是什么
----------
签名覆盖「清单 JSON 去掉 signature 字段后的规范化字节」：

    json.dumps(body, ensure_ascii=False, sort_keys=True, separators=(",", ":"))

的 UTF-8 编码。客户端 `update_sync` 用完全相同的方式重建再验签，所以任何字段
被改、被增、被删都会验签失败。JSON 的缩进/换行不影响签名，方便人工查看。
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent      # 发布包根目录
DEFAULT_MANIFEST = ROOT / "update_manifest.json"

# --------------------------------------------------------------------------- #
# Ed25519（RFC 8032 参考实现的精简版，仅标准库）
# 客户端 update_sync.py 里有一份「只验签」的等价实现；两边用 RFC 8032 官方向量
# 与「签名 -> 验签」互操作测试对齐。
# --------------------------------------------------------------------------- #
_P = 2 ** 255 - 19
_L = 2 ** 252 + 27742317777372353535851937790883648493
_D = (-121665 * pow(121666, _P - 2, _P)) % _P
_I = pow(2, (_P - 1) // 4, _P)


def _recover_x(y, sign_bit):
    if y >= _P:
        return None
    x2 = (y * y - 1) * pow(_D * y * y + 1, _P - 2, _P) % _P
    x = pow(x2, (_P + 3) // 8, _P)
    if (x * x - x2) % _P:
        x = (x * _I) % _P
    if (x * x - x2) % _P:
        return None
    if (x & 1) != sign_bit:
        x = _P - x
    return x


_BY = (4 * pow(5, _P - 2, _P)) % _P
_BX = _recover_x(_BY, 0)
_B = (_BX % _P, _BY % _P, 1, (_BX * _BY) % _P)


def _add(P, Q):
    a = (P[1] - P[0]) * (Q[1] - Q[0]) % _P
    b = (P[1] + P[0]) * (Q[1] + Q[0]) % _P
    c = 2 * P[3] * Q[3] * _D % _P
    d = 2 * P[2] * Q[2] % _P
    e, f, g, h = b - a, d - c, d + c, b + a
    return (e * f % _P, g * h % _P, f * g % _P, e * h % _P)


def _mul(s, P):
    Q = (0, 1, 1, 0)
    while s > 0:
        if s & 1:
            Q = _add(Q, P)
        P = _add(P, P)
        s >>= 1
    return Q


def _encode(P):
    zi = pow(P[2], _P - 2, _P)
    x = P[0] * zi % _P
    y = P[1] * zi % _P
    return (y | ((x & 1) << 255)).to_bytes(32, "little")


def _expand(seed):
    h = hashlib.sha512(seed).digest()
    a = int.from_bytes(h[:32], "little")
    a &= (1 << 254) - 8
    a |= 1 << 254
    return a, h[32:]


def public_key(seed: bytes) -> bytes:
    a, _ = _expand(seed)
    return _encode(_mul(a, _B))


def sign(seed: bytes, msg: bytes) -> bytes:
    a, prefix = _expand(seed)
    A = _encode(_mul(a, _B))
    r = int.from_bytes(hashlib.sha512(prefix + msg).digest(), "little") % _L
    R = _encode(_mul(r, _B))
    k = int.from_bytes(hashlib.sha512(R + A + msg).digest(), "little") % _L
    S = (r + k * a) % _L
    return R + S.to_bytes(32, "little")


# --------------------------------------------------------------------------- #
# 规范化 / 签名 / 验签
# --------------------------------------------------------------------------- #
def canonical_bytes(manifest: dict) -> bytes:
    """清单的规范字节串（去掉 signature 字段）。客户端用同一算法重建。"""
    body = {k: v for k, v in manifest.items() if k != "signature"}
    return json.dumps(body, ensure_ascii=False, sort_keys=True,
                      separators=(",", ":")).encode("utf-8")


def sign_manifest(manifest: dict, seed: bytes) -> dict:
    """返回带 signature 字段的新清单（不修改入参）。"""
    out = dict(manifest)
    out["signature"] = sign(seed, canonical_bytes(out)).hex()
    return out


def verify_manifest(manifest: dict, pubkey: bytes) -> tuple[bool, str]:
    sig_hex = manifest.get("signature")
    if not isinstance(sig_hex, str) or not sig_hex.strip():
        return False, "清单没有 signature 字段"
    try:
        sig = bytes.fromhex(sig_hex.strip())
    except ValueError:
        return False, "signature 不是合法的十六进制"
    if len(sig) != 64:
        return False, "signature 长度不是 64 字节"
    ok = _verify_bytes(pubkey, canonical_bytes(manifest), sig)
    return (True, "签名有效") if ok else (False, "签名无效（清单被改过，或不是这个公钥签发的）")


def _verify_bytes(pubkey: bytes, msg: bytes, sig: bytes) -> bool:
    """Ed25519 验签（自检用；客户端有独立实现，两边必须一致）。"""
    if len(pubkey) != 32 or len(sig) != 64:
        return False
    A = _decode(pubkey)
    R = _decode(sig[:32])
    if A is None or R is None:
        return False
    S = int.from_bytes(sig[32:], "little")
    if S >= _L:
        return False
    h = int.from_bytes(hashlib.sha512(sig[:32] + pubkey + msg).digest(), "little") % _L
    lhs = _mul(S, _B)
    rhs = _add(R, _mul(h, A))
    return ((lhs[0] * rhs[2] - rhs[0] * lhs[2]) % _P == 0
            and (lhs[1] * rhs[2] - rhs[1] * lhs[2]) % _P == 0)


def _decode(s):
    if len(s) != 32:
        return None
    y = int.from_bytes(s, "little") & ((1 << 255) - 1)
    x = _recover_x(y, (s[31] >> 7) & 1)
    if x is None:
        return None
    return (x, y, 1, x * y % _P)


# --------------------------------------------------------------------------- #
# 私钥文件
# --------------------------------------------------------------------------- #
KEY_HEADER = (
    "# FrameLift Studio 更新清单签名私钥（Ed25519 seed，64 位十六进制）\n"
    "# 泄露 = 任何人都能给全部客户端推送任意更新。请离线保存，\n"
    "# 不要放进发布目录、不要提交到仓库、不要发到聊天工具里。\n"
    "# 对应公钥（填进 update_sync.py 的 UPDATE_PUBKEY_HEX）：\n"
    "#   {pub}\n"
)


def read_key(path: Path) -> bytes:
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        s = line.strip()
        if len(s) == 64 and all(c in "0123456789abcdefABCDEF" for c in s):
            return bytes.fromhex(s)
    raise SystemExit("私钥文件格式不对：需要一行 64 位十六进制。\n  %s" % path)


def _inside_release(path: Path) -> bool:
    try:
        path.resolve().relative_to(ROOT)
        return True
    except ValueError:
        return False


# --------------------------------------------------------------------------- #
# 自检
# --------------------------------------------------------------------------- #
def _selftest() -> int:
    """RFC 8032 官方测试向量 + 签名/验签互操作自检。"""
    # RFC 8032 §7.1 TEST 1
    seed = bytes.fromhex("9d61b19deffd5a60ba844af492ec2cc4"
                         "4449c5697b326919703bac031cae7f60")
    want_pub = ("d75a980182b10ab7d54bfed3c964073a0ee172f3daa62325"
                "af021a68f707511a")
    want_sig = ("e5564300c360ac729086e2cc806e828a84877f1eb8e5d974"
                "d873e065224901555fb8821590a33bacc61e39701cf9b46bd2"
                "5bf5f0595bbe24655141438e7a100b")
    fails = 0
    pub = public_key(seed)
    ok = pub.hex() == want_pub
    print("  公钥推导 :", "OK" if ok else "失败 " + pub.hex())
    fails += 0 if ok else 1
    sig = sign(seed, b"")
    ok = sig.hex() == want_sig
    print("  空消息签名:", "OK" if ok else "失败 " + sig.hex())
    fails += 0 if ok else 1
    ok = _verify_bytes(pub, b"", sig)
    print("  验签      :", "OK" if ok else "失败")
    fails += 0 if ok else 1
    ok = not _verify_bytes(pub, b"tampered", sig)
    print("  篡改被拒  :", "OK" if ok else "失败")
    fails += 0 if ok else 1
    # 清单签名往返
    m = {"version": "9.9.9", "channel": "stable", "files": [], "中文": "✓"}
    signed = sign_manifest(m, seed)
    ok = "signature" in signed and verify_manifest(signed, pub)[0]
    print("  清单往返  :", "OK" if ok else "失败")
    fails += 0 if ok else 1
    bad = dict(signed, version="9.9.10")
    ok = not verify_manifest(bad, pub)[0]
    print("  改字段被拒:", "OK" if ok else "失败")
    fails += 0 if ok else 1
    print("\n结果:", "全部通过" if not fails else "存在失败")
    return 0 if not fails else 1


# --------------------------------------------------------------------------- #
def main() -> int:
    ap = argparse.ArgumentParser(
        description="FrameLift Studio 更新清单签名工具",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="生成密钥：--gen-key --out <私钥文件>\n"
               "给清单签名：--sign --key <私钥文件> [--manifest <清单>]\n"
               "自检：--selftest")
    ap.add_argument("--gen-key", action="store_true", help="生成一对新密钥")
    ap.add_argument("--out", default="", help="--gen-key 的私钥输出路径")
    ap.add_argument("--sign", action="store_true", help="给清单加签名")
    ap.add_argument("--verify", action="store_true", help="用私钥对应的公钥验签")
    ap.add_argument("--selftest", action="store_true", help="跑 RFC 8032 向量与往返自检")
    ap.add_argument("--key", default="", help="私钥文件（64 位十六进制）")
    ap.add_argument("--manifest", default=str(DEFAULT_MANIFEST),
                    help="清单路径，默认 <发布目录>/update_manifest.json")
    ap.add_argument("--pubkey", default="",
                    help="--verify 时直接给公钥十六进制（不给则从 --key 推导）")
    args = ap.parse_args()

    if args.selftest:
        return _selftest()

    if args.gen_key:
        if not args.out:
            raise SystemExit("--gen-key 需要 --out <私钥保存路径>")
        out = Path(args.out).expanduser()
        if _inside_release(out):
            raise SystemExit(
                "拒绝把私钥写进发布目录（它会被打包/上传）：%s\n换个目录，例如 D:\\FrameLift_secret\\" % out)
        if out.exists():
            raise SystemExit("目标已存在，拒绝覆盖（防止把旧密钥冲掉）：%s" % out)
        seed = os.urandom(32)
        pub = public_key(seed)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(KEY_HEADER.format(pub=pub.hex()) + seed.hex() + "\n",
                       encoding="utf-8")
        try:
            out.chmod(0o600)
        except OSError:
            pass
        print("=" * 66)
        print("已生成更新签名密钥对")
        print("  私钥文件：%s" % out)
        print("  公钥(hex)：%s" % pub.hex())
        print("=" * 66)
        print("下一步：把上面的公钥填进 update_sync.py 的")
        print('  UPDATE_PUBKEY_HEX = "%s"' % pub.hex())
        print("重新发一次包（整包或至少更新 update_sync.py）后，客户端开始强制验签。")
        print("※ 私钥一定要离线备份；丢了就再也签不出能被客户端接受的清单。")
        return 0

    if args.sign:
        if not args.key:
            raise SystemExit("--sign 需要 --key <私钥文件>")
        key_path = Path(args.key).expanduser()
        if not key_path.is_file():
            raise SystemExit("私钥文件不存在：%s" % key_path)
        if _inside_release(key_path):
            raise SystemExit("私钥不能放在发布目录里：%s" % key_path)
        mpath = Path(args.manifest).expanduser()
        if not mpath.is_file():
            raise SystemExit("清单不存在：%s" % mpath)
        manifest = json.loads(mpath.read_text(encoding="utf-8-sig"))
        if not isinstance(manifest, dict):
            raise SystemExit("清单根节点必须是对象")
        seed = read_key(key_path)
        signed = sign_manifest(manifest, seed)
        ok, msg = verify_manifest(signed, public_key(seed))
        if not ok:
            raise SystemExit("签完自检失败（不该发生）：%s" % msg)
        mpath.write_text(json.dumps(signed, ensure_ascii=False, indent=2) + "\n",
                         encoding="utf-8")
        print("已签名：%s" % mpath)
        print("  版本：%s   文件：%d 个" % (signed.get("version"),
                                            len(signed.get("files") or [])))
        print("※ 客户端 UPDATE_PUBKEY_HEX 必须与对应公钥一致，否则全部客户端会拒绝更新。")
        return 0

    if args.verify:
        mpath = Path(args.manifest).expanduser()
        if not mpath.is_file():
            raise SystemExit("清单不存在：%s" % mpath)
        manifest = json.loads(mpath.read_text(encoding="utf-8-sig"))
        if args.pubkey:
            pub = bytes.fromhex(args.pubkey.strip())
        elif args.key:
            pub = public_key(read_key(Path(args.key).expanduser()))
        else:
            sys.path.insert(0, str(ROOT))
            try:
                import update_sync                      # noqa: WPS433
            finally:
                sys.path.pop(0)
            if not getattr(update_sync, "UPDATE_PUBKEY_HEX", ""):
                raise SystemExit("客户端还没启用验签（update_sync.UPDATE_PUBKEY_HEX 为空）；"
                                 "用 --pubkey 或 --key 指定公钥再验")
            pub = bytes.fromhex(update_sync.UPDATE_PUBKEY_HEX)
        ok, msg = verify_manifest(manifest, pub)
        print(("OK  " if ok else "FAIL") + "  " + msg)
        return 0 if ok else 1

    ap.print_help()
    return 2


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        print("\n已取消")
        raise SystemExit(130)
