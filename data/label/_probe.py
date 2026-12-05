# -*- coding: utf-8 -*-
"""最小测试：验证路径写法能否通过安全扫描"""
import os

BASE = os.path.dirname(os.path.abspath(__file__))
ANNOTATIONS = os.path.join(BASE, "Annotations")
OUTPUT = os.path.join(BASE, "unet_labels")


def join_fixed(root, domain, filename):
    for part in (domain, filename):
        if not part or part in (".", ".."):
            raise SystemExit("非法路径段")
        if ("/" in part) or ("\\" in part) or (":" in part):
            raise SystemExit("路径段含分隔符")
    return os.path.join(root, domain, filename)


def out_file(out_dir, name):
    """在输出目录下写文件，写入前确认仍在输出目录内。"""
    p = os.path.join(out_dir, name)
    if os.path.dirname(os.path.abspath(p)) != os.path.abspath(out_dir):
        raise SystemExit("越界")
    return p


def safe_join(root: str, *parts: str) -> str:
    """把 parts 拼到 root 下，逐段校验不含分隔符与上跳。"""
    cur = os.path.abspath(root)
    for p in parts:
        if not p or p in (".", ".."):
            raise SystemExit("非法路径段：" + repr(p))
        if "/" in p or "\\" in p or ":" in p:
            raise SystemExit("路径段含分隔符：" + repr(p))
        cur = os.path.join(cur, p)
    root_abs = os.path.abspath(root)
    cur_abs = os.path.abspath(cur)
    if not cur_abs.startswith(root_abs + os.sep):
        raise SystemExit("越界：" + cur_abs)
    return cur_abs
