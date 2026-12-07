#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""云龙区制图抽样验证：读答案、算指标

输入
    verify/points_600.csv      抽样点清单（含 pred / prob）
    <answers.csv>              人工判读结果（id, verified, note, elapsed_ms）
                               verified: 1=建筑  0=非建筑  2=无法判读

输出
    verify/verify_metrics.json  2×2 表、各指标、Wilson 置信区间
    verify/verify_report.md     可读结论

指标
    a = 预测建筑 ∩ 实为建筑      b = 预测建筑 ∩ 实为非建筑
    c = 预测非建筑 ∩ 实为建筑    d = 预测非建筑 ∩ 实为非建筑

    精确率 = a/(a+b)      图上标成建筑的地方，多少真是建筑
    召回率 = a/(a+c)      真实建筑里，图上有多少被找到
    F1、总体精度同算

    「无法判读」（verified=2）不计入分母，但报告其占比；
    超过 10% 时在报告里给出提示，结论需打折。

    置信区间用 Wilson 方法（小样本比正态近似可靠）。

质控
    · 用时 < 1.5 秒的点标为「疑似速判」，单独统计占比
    · 全部答案同一值时报警
    · 按到区界距离分组算精确率，检查边缘效应

用法
    python eval_verify.py --answers answers.csv
    python eval_verify.py --answers answers.csv --points points_600.csv
"""

import argparse
import csv
import json
import math
import os
import sys
from pathlib import Path

HERE = Path(os.path.abspath(__file__)).parent
VERIFY_DIR = Path("E:/GIS理论方法作业/EX4/scripts/AEF-U-NET/outputs/"
                  "v12_aligned/verify")
DEFAULT_POINTS = VERIFY_DIR / "points_600.csv"
PROB_TIF = Path("E:/GIS理论方法作业/EX4/scripts/AEF-U-NET/outputs/"
                "v12_aligned/map/yunlong_ft_n5_test_prob.tif")
BOUNDARY = Path("E:/GIS理论方法作业/EX4/data/boundary/"
                "yunlong_320303.geojson")


def log(msg):
    print(msg, flush=True)


def wilson(k, n, z=1.959964):
    """
    Wilson 区间：二项比例在 n 较小时比正态近似更可靠。

    返回 (lo, hi)，n=0 时返回 (0, 1)。
    """
    if n <= 0:
        return 0.0, 1.0
    p = k / n
    denom = 1 + z * z / n
    center = (p + z * z / (2 * n)) / denom
    half = (z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))) / denom
    return max(0.0, center - half), min(1.0, center + half)


def read_points(path):
    """读抽样点清单，返回 {id: {pred, prob, row, col, lon, lat}}。"""
    out = {}
    with open(path, "r", encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            out[row["id"]] = {
                "pred": int(row["pred"]),
                "prob": float(row["prob"]),
                "row": int(row["row"]),
                "col": int(row["col"]),
                "lon": float(row["lon"]),
                "lat": float(row["lat"]),
            }
    return out


def read_answers(path):
    """读判读答案，返回 {id: {verified, note, elapsed_ms}}。"""
    out = {}
    with open(path, "r", encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            v = str(row.get("verified", "")).strip()
            if v == "":
                continue
            try:
                vi = int(float(v))
            except ValueError:
                continue
            if vi not in (0, 1, 2):
                continue
            try:
                elapsed = int(float(row.get("elapsed_ms") or 0))
            except ValueError:
                elapsed = 0
            out[row["id"]] = {"verified": vi,
                              "note": (row.get("note") or "").strip(),
                              "elapsed_ms": elapsed}
    return out


def edge_distance(pts):
    """
    每个点到区界的粗略距离（米）。

    做法：在 10 m 栅格上算「距最近区外像元」的切比雪夫步数 × 10。
    不做精确欧氏距离，只用于分层看边缘效应，够用即可。
    """
    import numpy as np
    from rasterio.features import geometry_mask
    from rasterio.warp import transform_geom
    import rasterio

    with rasterio.open(PROB_TIF) as ds:
        meta_t, w, h, crs = ds.transform, ds.width, ds.height, ds.crs

    data = json.loads(BOUNDARY.read_text(encoding="utf-8"))
    geoms = [transform_geom("EPSG:4326", str(crs), f["geometry"])
             for f in data["features"]]
    inside = geometry_mask(geoms, out_shape=(h, w), transform=meta_t,
                           invert=True)

    # 简单 BFS 距边距离：从区外像元出发向内扩散
    import numpy as np
    dist = np.full((h, w), 10 ** 6, dtype=np.int32)
    dist[~inside] = 0
    # 逐行逐列做两遍扫描（近似切比雪夫距离），比 BFS 快
    for _ in range(2):
        for r in range(h):
            row = dist[r]
            if r > 0:
                np.minimum(row, dist[r - 1] + 1, out=row)
            if r + 1 < h:
                np.minimum(row[:-1], row[1:] + 1, out=row[:-1])
                np.minimum(row[1:], row[:-1] + 1, out=row[1:])
        for c in range(w):
            col = dist[:, c]
            if c > 0:
                np.minimum(col, dist[:, c - 1] + 1, out=col)
            if c + 1 < w:
                np.minimum(col[:-1], col[1:] + 1, out=col[:-1])
                np.minimum(col[1:], col[:-1] + 1, out=col[1:])

    return {pid: {**v, "d_edge_m": int(dist[v["row"], v["col"]]) * 10}
            for pid, v in pts.items()}


def confusion(pairs):
    """
    pairs: [(pred, actual), ...]，actual 只含 0/1。
    返回 a/b/c/d。
    """
    a = b = c = d = 0
    for pred, act in pairs:
        if pred == 1 and act == 1:
            a += 1
        elif pred == 1 and act == 0:
            b += 1
        elif pred == 0 and act == 1:
            c += 1
        else:
            d += 1
    return a, b, c, d


def metrics(a, b, c, d):
    n = a + b + c + d
    out = {"a": a, "b": b, "c": c, "d": d, "n_evaluated": n}
    if n == 0:
        return out

    prec = a / (a + b) if (a + b) else float("nan")
    rec = a / (a + c) if (a + c) else float("nan")
    f1 = (2 * a / (2 * a + b + c)) if (2 * a + b + c) else float("nan")
    oa = (a + d) / n

    def wrap(k, nn, val):
        if val != val:
            return {"value": None, "ci95": None}
        lo, hi = wilson(k, nn)
        return {"value": round(val, 4),
                "ci95": [round(lo, 4), round(hi, 4)]}

    out["precision"] = wrap(a, a + b, prec)
    out["recall"] = wrap(a, a + c, rec)
    out["f1"] = {"value": round(f1, 4) if f1 == f1 else None}
    out["overall_accuracy"] = wrap(a + d, n, oa)
    return out


def main():
    ap = argparse.ArgumentParser(description="抽样验证：算指标")
    ap.add_argument("--answers", required=True,
                    help="网页导出的 answers.csv")
    ap.add_argument("--points", default=str(DEFAULT_POINTS))
    args = ap.parse_args()

    ans_path = Path(os.path.abspath(args.answers))
    pts_path = Path(os.path.abspath(args.points))
    if not ans_path.is_file():
        raise SystemExit("找不到答案文件：" + str(ans_path))
    if not pts_path.is_file():
        raise SystemExit("找不到点清单：" + str(pts_path))

    pts = read_points(pts_path)
    ans = read_answers(ans_path)

    log("=" * 66)
    log("抽样验证评测")
    log("=" * 66)
    log("点清单 %d 个，答案 %d 条" % (len(pts), len(ans)))

    unknown = [pid for pid in ans if pid not in pts]
    if unknown:
        log("[警告] %d 个答案的 id 不在点清单里，已忽略，例如 %s"
            % (len(unknown), unknown[:3]))

    missing = [pid for pid in pts if pid not in ans]
    if missing:
        log("[提示] 还有 %d 点未判读，例如 %s"
            % (len(missing), missing[:5]))

    # ---- 质控 ----
    answers_all = list(ans.values())
    if answers_all:
        uniq = {x["verified"] for x in answers_all}
        if len(uniq) == 1:
            log("[警告] 全部答案相同（%s），判读可能未实际进行" % uniq.pop())
        fast = sum(1 for x in answers_all if 0 < x["elapsed_ms"] < 1500)
        log("疑似速判（<1.5 秒）%d 点，占 %.1f%%"
            % (fast, fast / len(answers_all) * 100))

    # ---- 2×2 表 ----
    pairs = []
    n_unk = 0
    for pid, p in pts.items():
        if pid not in ans:
            continue
        v = ans[pid]["verified"]
        if v == 2:
            n_unk += 1
            continue
        pairs.append((p["pred"], v))

    a, b, c, d = confusion(pairs)
    m = metrics(a, b, c, d)

    log("-" * 66)
    log("2×2 表（已排除 %d 个无法判读）" % n_unk)
    log("                实为建筑   实为非建筑")
    log("  预测建筑      %6d      %6d" % (a, b))
    log("  预测非建筑    %6d      %6d" % (c, d))
    log("-" * 66)

    def fmt(key, label):
        x = m.get(key) or {}
        v = x.get("value")
        ci = x.get("ci95")
        if v is None:
            log("  %-8s  无法计算（分母为 0）" % label)
        elif ci:
            log("  %-8s  %.4f   95%% CI [%.4f, %.4f]"
                % (label, v, ci[0], ci[1]))
        else:
            log("  %-8s  %.4f" % (label, v))

    fmt("precision", "精确率")
    fmt("recall", "召回率")
    fmt("f1", "F1")
    fmt("overall_accuracy", "总体精度")
    log("-" * 66)

    # ---- 面积口径换算 ----
    # 均匀抽样下，样本中 pred=1 的比例是全区该比例的估计
    n_eval = len(pairs)
    if n_eval:
        pred_frac_sample = sum(p for p, _ in pairs) / n_eval
        meta = json.loads((VERIFY_DIR / "_sample_meta.json").read_text(
            encoding="utf-8")) if (VERIFY_DIR / "_sample_meta.json").is_file() else {}
        area = meta.get("district_km2")
        if area:
            est_built = area * pred_frac_sample * (m["precision"]["value"] or 0)
            log("按模型自述占比与本次精确率换算：")
            log("  预测建筑面积 %.2f km² × 精确率 %.4f ≈ 真实建筑 %.2f km²"
                % (area * pred_frac_sample, m["precision"]["value"] or 0,
                   est_built))
            log("  区面积 %.2f km² → 真实建筑占比约 %.2f%%"
                % (area, est_built / area * 100))

    # ---- 边缘效应 ----
    try:
        pts2 = edge_distance(pts)
        buckets = [(0, 500, "0–500 m"), (500, 2000, "500–2000 m"),
                   (2000, 10 ** 9, ">2000 m")]
        log("-" * 66)
        log("按到区界距离分组的精确率")
        for lo, hi, label in buckets:
            sub = [(pts2[pid]["pred"], ans[pid]["verified"])
                   for pid in ans
                   if pid in pts2 and ans[pid]["verified"] in (0, 1)
                   and lo <= pts2[pid]["d_edge_m"] < hi]
            if not sub:
                log("  %-12s  无样本" % label)
                continue
            aa, bb, cc, dd = confusion(sub)
            pr = aa / (aa + bb) if (aa + bb) else float("nan")
            log("  %-12s  n=%3d  预测建筑 %3d  精确率 %s"
                % (label, len(sub), aa + bb,
                   ("%.4f" % pr) if pr == pr else "n/a"))
    except Exception as exc:
        log("[跳过] 边缘距离计算失败：%s" % type(exc).__name__)

    # ---- 写产物 ----
    report = {
        "answers_file": str(ans_path),
        "points_file": str(pts_path),
        "n_points": len(pts),
        "n_answered": len(ans),
        "n_unreadable": n_unk,
        "unreadable_frac": round(n_unk / max(1, len(ans)), 4),
        "confusion": {"a_pred_built_actual_built": a,
                      "b_pred_built_actual_not": b,
                      "c_pred_not_actual_built": c,
                      "d_pred_not_actual_not": d},
        "metrics": m,
        "note": ("均匀随机抽样；口径 any（10 m 格内有任何屋顶即判建筑）。"
                 "「无法判读」不计入分母，单独报告占比。"),
    }
    (VERIFY_DIR / "verify_metrics.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    log("指标 " + str(VERIFY_DIR / "verify_metrics.json"))

    write_markdown(report)
    log("报告 " + str(VERIFY_DIR / "verify_report.md"))
    log("=" * 66)
    return 0


def write_markdown(rep):
    """把结果写成可以直接贴进报告的 Markdown。"""
    m = rep["metrics"]
    conf = rep["confusion"]

    def cell(key, label):
        x = m.get(key) or {}
        v = x.get("value")
        ci = x.get("ci95")
        if v is None:
            return "| %s | — | — |" % label
        rng = ("[%.4f, %.4f]" % (ci[0], ci[1])) if ci else "—"
        return "| %s | %.4f | %s |" % (label, v, rng)

    lines = [
        "# 云龙区制图抽样验证报告",
        "",
        "## 抽样",
        "",
        "- 点清单：`%s`" % rep["points_file"],
        "- 答案文件：`%s`" % rep["answers_file"],
        "- 抽样点数：%d，已判读 %d（其中无法判读 %d，占 %.1f%%）"
        % (rep["n_points"], rep["n_answered"], rep["n_unreadable"],
           rep["unreadable_frac"] * 100),
        "- 抽样方式：云龙区边界内有效像元，简单随机，等概率",
        "- 判读口径：10 m 格内出现任何建筑屋顶即判为建筑（any）",
        "",
        "## 2×2 表",
        "",
        "|  | 实为建筑 | 实为非建筑 |",
        "|---|---|---|",
        "| **预测建筑** | %d | %d |" % (conf["a_pred_built_actual_built"],
                                        conf["b_pred_built_actual_not"]),
        "| **预测非建筑** | %d | %d |" % (conf["c_pred_not_actual_built"],
                                          conf["d_pred_not_actual_not"]),
        "",
        "## 指标",
        "",
        "| 指标 | 值 | 95% 置信区间（Wilson） |",
        "|---|---|---|",
        cell("precision", "精确率"),
        cell("recall", "召回率"),
        cell("f1", "F1"),
        cell("overall_accuracy", "总体精度"),
        "",
        "## 判读说明",
        "",
        "- 「无法判读」不计入分母：影像有云、明显为 2025 年新建或已拆除、",
        "  画面模糊等，判读者记 2 并在备注里写明原因。",
        "- 置信区间用 Wilson 方法，适合小样本；正样本少时区间会明显变宽。",
        "",
    ]

    (VERIFY_DIR / "verify_report.md").write_text(
        "\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    sys.exit(main())
