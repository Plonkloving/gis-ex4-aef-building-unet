#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""跨域零样本预测与精度评价：五华训练模型 → 云龙区

严格零样本的五个约束
    1. 权重冻结      直接用 outputs/<run>/best.pth，不加载云龙数据训练
    2. 统计量冻结    用 outputs/<run>/norm_stats.json（训练时那份），
                     绝不在云龙上重算
    3. 阈值冻结      固定 0.5
    4. 无早停        云龙不参与任何训练决策
    5. 无后处理      不做形态学闭运算、不按面积过滤

    若改阈值或加后处理，必须作为独立结果报告，
    并标注「非严格零样本」，不能与主结果混在一起。

数据流
    云龙 AEF 北向上 VRT (EPSG:32650, 8192², int8, 64 波段)
      → 按参考标签的绝对网格定位，读取与五华验证相同的重叠 patch
      → 先掩膜 -128，再 sign(q)*(q/127.5)^2 解码
      → 用五华 mean/std 标准化
      → AEFUNet 前向
      → softmax 取建筑类概率，重叠像元等权融合
      → 阈值二值化
      → 与 unet_labels/yunlong/*_label.png 逐像元比对

指标口径
    全部窗汇总后计算（非逐窗平均）。逐窗平均会让只有 6 个建筑像元的窗
    与 400 像元的窗等权，扭曲结果。

用法
    python predict_cross_domain.py --run v12_aligned
    python predict_cross_domain.py --run v12_aligned --no-viz

产物（outputs/<run>/transfer/ 下）
    yunlong_pred.npz          每窗二值图与概率图
    yunlong_per_window.csv    逐窗指标
    transfer_metrics.json     汇总指标 + ΔIoU
    yunlong_transfer_viz.png  代表性窗四栏对比
"""

import argparse
import csv
import io
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

DATA_DIR = Path(HERE).parents[1] / "data"
AEF_YUNLONG = (DATA_DIR / "aef/2024/50N"
               / "xjfj00v47wpupxe7y-0000000000-0000000000.vrt")
GRID_YUNLONG = DATA_DIR / "aligned_existing/yunlong/window_grids.json"
LABEL_DIR = DATA_DIR / "label_xz/unet_labels/yunlong"
BOUNDARY_YUNLONG = DATA_DIR / "boundary/yunlong_320303.geojson"

NODATA_RAW = -128
DECODE_SCALE = 127.5
RUNS = ("final", "v6", "v11", "v12", "v12_aligned", "v13")


def log(msg):
    print(msg, flush=True)


# ============================================================
# 模型与统计量
# ============================================================

def build_model(run_dir, device):
    """按 config.json 重建结构并加载权重（weights_only 安全模式）。"""
    from modeling.aef_unet import AEFUNet

    cfg_path = os.path.join(run_dir, "config.json")
    if not os.path.isfile(cfg_path):
        raise SystemExit("缺少 config.json: " + cfg_path)

    with open(cfg_path, "r", encoding="utf-8") as f:
        cfg = json.load(f)

    a = cfg.get("args", {})
    info = cfg.get("data_info", {})
    kw = {
        "in_channels": info.get("in_channels", 64),
        "n_classes": info.get("n_classes", 2),
        "proj_channels": a.get("proj_channels", 32),
        "base_channels": a.get("base_channels", 64),
        "input_dropout": a.get("input_dropout", 0.0),
        "block_dropout": a.get("block_dropout", 0.0),
        "depth": a.get("depth", 3),
    }

    ck_path = os.path.join(run_dir, "best.pth")
    if not os.path.isfile(ck_path):
        raise SystemExit("缺少 best.pth: " + ck_path)

    ck = torch.load(ck_path, map_location=device, weights_only=True)
    kw = ck.get("model_kwargs", kw)
    model = AEFUNet(**kw).to(device)
    model.load_state_dict(ck.get("state_dict", ck), strict=True)
    model.eval()

    sampling = {"patch": info.get("patch", 32), "core": 32, "stride": 4}
    aligned_data = a.get("aligned_data")
    report = Path(aligned_data).with_name("build_report.json") if aligned_data else None
    matched = (info.get("validation_mode") == "unique_pixels"
               and report is not None and report.is_file())
    if matched:
        source = json.loads(report.read_text(encoding="utf-8"))["wuhua"]
        sampling = {key: source[key] for key in sampling}
        if sampling["patch"] != info["patch"]:
            raise ValueError("五华训练配置与数据构建记录的 patch 尺寸不一致")
    meta = {"epoch": ck.get("epoch"), "val_iou": ck.get("val_iou"),
            "model_kwargs": kw, "n_params": model.n_params(), "sampling": sampling,
            "source_protocol_matched": matched, "train_blocks": info.get("train_blocks")}
    log("模型 %s  %.2fM  epoch %s  val_iou %s"
        % (kw, model.n_params() / 1e6, meta["epoch"], meta["val_iou"]))
    return model, meta


def load_frozen_stats(run_dir, meta):
    """
    加载训练期冻结统计量。

    outputs/<run>/norm_stats.json 带 train_blocks 字段，与 config 的
    train_blocks 逐项一致，可确认是训练时实际使用的那份。
    不在云龙上重算，否则目标域信息泄漏，零样本结论失效。
    """
    p = os.path.join(run_dir, "norm_stats.json")
    if not os.path.isfile(p):
        raise SystemExit("缺少冻结统计量 " + p +
                         "\n  该文件应随训练产出，不可用云龙数据重算")
    with open(p, "r", encoding="utf-8") as f:
        s = json.load(f)
    mean = np.array(s["mean"], dtype=np.float32)
    std = np.array(s["std"], dtype=np.float32)
    channels = meta["model_kwargs"]["in_channels"]
    if (mean.shape != (channels,) or std.shape != (channels,)
            or not np.isfinite(mean).all() or not np.isfinite(std).all() or (std <= 0).any()):
        raise ValueError("冻结的五华归一化统计量无效，或与模型输入通道不一致")
    if meta["train_blocks"] is not None and s.get("train_blocks") != meta["train_blocks"]:
        raise ValueError("冻结的归一化统计量与五华训练块清单不一致")
    log("冻结统计量 %d 通道  mean %.4f±%.4f  std %.4f±%.4f  n_pixels %s"
        % (len(mean), mean.mean(), mean.std(), std.mean(), std.std(),
           s.get("n_valid_pixels")))
    return mean, std, s


# ============================================================
# 读取窗口
# ============================================================

def predict_window(ds, grid, model, device, mean, std, patch, core, stride):
    """读取与五华验证相同的上下文，在参考窗的原尺寸上融合概率。"""
    from rasterio import Affine
    from rasterio.windows import Window

    ncol, nrow = grid["grid_shape"]
    offset = ~ds.transform * Affine(*grid["grid_transform"])
    col, row = round(offset.c), round(offset.f)

    # 校验共格。不能用 almost_equals(Affine.translation(...))：
    # 两个北向上栅格相除，偏移矩阵 e 分量为 +1，而 translation 的 e 也
    # 是 +1，看似一致；但若源栅格 e 为负、网格记录 e 为正，符号会不同
    # 导致逐分量比较误判。这里只比线性分量与平移分量。
    from rasterio.crs import CRS
    grid_crs = CRS.from_user_input(grid["crs"])

    linear_ok = (abs(offset.a - 1.0) < 1e-9 and abs(offset.b) < 1e-9
                 and abs(offset.d) < 1e-9 and abs(abs(offset.e) - 1.0) < 1e-9)
    shift_ok = (abs(offset.c - col) < 1e-6 and abs(offset.f - row) < 1e-6)

    if ds.crs != grid_crs or not (linear_ok and shift_ok):
        raise ValueError(
            f"{grid['id']} 标签与北向上 AEF 栅格不共网格\n"
            f"  网格 CRS {grid['crs']}  源 CRS {ds.crs}\n"
            f"  线性分量 (a,b,d,e)=({offset.a:.6f},{offset.b:.6f},"
            f"{offset.d:.6f},{offset.e:.6f})\n"
            f"  平移分量 (c,f)=({offset.c:.6f},{offset.f:.6f})")

    # 与 07_rebuild_dataset.py 的 make_patches 使用同一绝对行列及偏移。
    max_shift = max(0, (core - stride) // 2) // stride * stride
    size = patch + 2 * max_shift
    origin = core // 2 - patch // 2 - max_shift
    raw = ds.read(window=Window(col + origin, row + origin, size, size),
                  boundless=True, fill_value=NODATA_RAW)
    valid = ~(raw == NODATA_RAW).any(axis=0)
    q = raw.astype(np.float32)
    dec = np.sign(q) * (q / np.float32(DECODE_SCALE)) ** 2
    features = (dec - mean[:, None, None]) / std[:, None, None]
    features[:, ~valid] = 0.0

    starts = [(r, c) for r in range(0, 2 * max_shift + 1, stride)
              for c in range(0, 2 * max_shift + 1, stride)]
    patches = np.stack([features[:, r:r + patch, c:c + patch] for r, c in starts])
    total = np.zeros((size, size), dtype=np.float64)
    votes = np.zeros((size, size), dtype=np.int32)
    with torch.inference_mode():
        for begin in range(0, len(starts), 16):
            batch = torch.from_numpy(patches[begin:begin + 16]).to(device)
            values = F.softmax(model(batch), dim=1)[:, 1].cpu().numpy()
            for (r, c), probability in zip(starts[begin:begin + 16], values):
                total[r:r + patch, c:c + patch] += probability
                votes[r:r + patch, c:c + patch] += 1

    ref = np.s_[-origin:-origin + nrow, -origin:-origin + ncol]
    counts = votes[ref]
    if counts.shape != (nrow, ncol) or (counts == 0).any():
        raise ValueError(f"{grid['id']} 标签窗未被推理滑窗完整覆盖")
    return (total[ref] / counts).astype(np.float32), valid[ref], (row, col)


# ============================================================
# 指标
# ============================================================

def counts(pred, gt):
    return (int(((pred == 1) & (gt == 1)).sum()),
            int(((pred == 1) & (gt == 0)).sum()),
            int(((pred == 0) & (gt == 1)).sum()),
            int(((pred == 0) & (gt == 0)).sum()))


def metrics(tp, fp, fn, tn):
    iou = tp / (tp + fp + fn) if (tp + fp + fn) else float("nan")
    prec = tp / (tp + fp) if (tp + fp) else float("nan")
    rec = tp / (tp + fn) if (tp + fn) else float("nan")
    f1 = (2 * prec * rec / (prec + rec)
          if (prec == prec and rec == rec and (prec + rec) > 0) else float("nan"))
    oa = (tp + tn) / max(1, tp + fp + fn + tn)
    return {"iou": iou, "precision": prec, "recall": rec, "f1": f1, "oa": oa}



def main():
    ap = argparse.ArgumentParser(description="跨域零样本预测与评价")
    ap.add_argument("--run", default="v12_aligned", choices=list(RUNS))
    ap.add_argument("--threshold", type=float, default=0.5,
                    help="固定 0.5；改成其他值即为非严格零样本")
    ap.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    ap.add_argument("--no-viz", action="store_true")
    args = ap.parse_args()
    if not 0 <= args.threshold <= 1:
        ap.error("--threshold 必须在 [0, 1] 内")

    import rasterio
    from PIL import Image
    from rasterio.features import geometry_mask
    from rasterio.warp import transform_geom

    run_dir = os.path.join(HERE, "outputs", args.run)
    if not os.path.isdir(run_dir):
        raise SystemExit("找不到运行目录 " + run_dir)

    # 输出目录固定为 outputs/<run>/transfer，路径完全由白名单的 --run 决定，
    # 不接受任何用户输入的目录参数，因此不存在路径逃逸可能。
    out_dir = Path(run_dir) / "transfer"

    device_name = args.device
    if device_name == "auto":
        device_name = "cuda" if torch.cuda.is_available() else "cpu"
    device = torch.device(device_name)
    log("设备 " + str(device))

    model, meta = build_model(run_dir, device)
    mean, std, stats_raw = load_frozen_stats(run_dir, meta)
    log(f"重叠融合 {meta['sampling']}（继承五华开发验证：{meta['source_protocol_matched']}）")

    if abs(args.threshold - 0.5) > 1e-9:
        log("[提示] 阈值 %.4f 不等于 0.5，结果属非严格零样本" % args.threshold)

    with open(GRID_YUNLONG, "r", encoding="utf-8") as f:
        grids = json.load(f)
    manifest = json.loads((LABEL_DIR / "_manifest.json").read_text(encoding="utf-8"))
    references = {window["id"]: window for window in manifest["windows"]}
    boundary = json.loads(BOUNDARY_YUNLONG.read_text(encoding="utf-8"))
    log("云龙窗数 %d" % len(grids))

    preds, rows = {}, []
    fields = ("tp", "fp", "fn", "tn")
    tot = {field: 0 for field in fields}
    full = tot.copy()
    skipped = []

    with rasterio.open(AEF_YUNLONG) as ds:
        log("AEF 瓦片 %d x %d  CRS %s" % (ds.width, ds.height, ds.crs))
        tf = ds.transform
        if (ds.count != len(mean) or set(ds.dtypes) != {"int8"}
                or (tf.a, tf.e, tf.b, tf.d) != (10, -10, 0, 0)):
            raise ValueError("须使用配套北向上 10 m AEF VRT，并保留原始 int8 通道")
        geometries = [transform_geom("EPSG:4326", ds.crs, feature["geometry"])
                      for feature in boundary["features"]]

        for g in grids:
            wid = g["id"]
            lab_path = os.path.join(LABEL_DIR, wid + "_label.png")
            if not os.path.isfile(lab_path):
                skipped.append(wid)
                continue

            with Image.open(lab_path) as image:
                gt = np.array(image)

            # 标签尺寸以 grid_shape 为准（存的是 [ncol, nrow]）
            expect = tuple(g["grid_shape"][::-1])       # (h, w)
            ref = references.get(wid)
            if (gt.shape != expect or ref is None or ref["crs"] != g["crs"]
                    or (ref["rows"], ref["cols"]) != expect
                    or not np.allclose(ref["transform"], g["grid_transform"], rtol=0, atol=1e-6)):
                raise ValueError(f"{wid} 的标签、标签清单与绝对网格不一致")
            if not np.isin(gt, (0, 1, 255)).all():
                raise ValueError(f"{wid} 含未知的标签编码")

            prob, valid, rc = predict_window(ds, g, model, device, mean, std,
                                             **meta["sampling"])
            pred = (prob >= args.threshold).astype(np.uint8)
            known = valid & (gt != 255)
            in_district = geometry_mask(geometries, out_shape=expect, invert=True,
                                        transform=rasterio.Affine(*g["grid_transform"]))
            mask = known & in_district
            tp, fp, fn, tn = counts(pred[mask], gt[mask])
            for field, count in zip(fields, (tp, fp, fn, tn)):
                tot[field] += count
            for field, count in zip(fields, counts(pred[known], gt[known])):
                full[field] += count

            m = metrics(tp, fp, fn, tn)
            rows.append({
                "id": wid, "row": rc[0], "col": rc[1],
                "gt_px": tp + fn,
                "pred_px": tp + fp,
                "valid_px": int(mask.sum()),
                "outside_px": int((known & ~in_district).sum()),
                "tp": tp, "fp": fp, "fn": fn, "tn": tn,
                "iou": round(m["iou"], 4) if m["iou"] == m["iou"] else "",
                "precision": round(m["precision"], 4) if m["precision"] == m["precision"] else "",
                "recall": round(m["recall"], 4) if m["recall"] == m["recall"] else "",
                "f1": round(m["f1"], 4) if m["f1"] == m["f1"] else "",
                "prob_max": round(float(prob.max()), 4),
                "prob_mean": round(float(prob.mean()), 4),
            })
            preds[wid] = {"pred": np.where(valid, pred, 255), "prob": prob,
                          "gt": np.where(mask, gt, 255)}
            log("  %s  GT %3d  Pred %3d  IoU %.3f"
                % (wid, tp + fn, tp + fp,
                   m["iou"] if m["iou"] == m["iou"] else 0))

    if skipped:
        log("[跳过] %d 窗：%s" % (len(skipped), skipped))

    m_tot = metrics(tot["tp"], tot["fp"], tot["fn"], tot["tn"])
    strict = args.threshold == 0.5
    val_iou = meta["val_iou"] if meta["source_protocol_matched"] and strict else None
    delta = (val_iou - m_tot["iou"]) if (val_iou is not None
                                         and m_tot["iou"] == m_tot["iou"]) else None

    rep = {
        "run": args.run,
        "source_domain": "wuhua",
        "target_domain": "yunlong",
        "threshold": args.threshold,
        "strict_zero_shot": strict,
        "inference": {**meta["sampling"], "fusion": "mean_probability",
                      "input": AEF_YUNLONG.name,
                      "source_protocol_matched": meta["source_protocol_matched"]},
        "model": {"epoch": meta["epoch"], "wuhua_val_iou": val_iou,
                  "model_kwargs": meta["model_kwargs"],
                  "n_params": meta["n_params"]},
        "norm_stats": {
            "source": "outputs/<run>/norm_stats.json (frozen from wuhua)",
            "n_valid_pixels": stats_raw.get("n_valid_pixels"),
            "mean_avg": round(float(np.mean(mean)), 6),
            "std_avg": round(float(np.mean(std)), 6)},
        "n_windows": len(rows),
        "n_skipped": len(skipped),
        "evaluation_scope": "labeled windows inside Yunlong boundary by pixel center",
        "n_valid_pixels": sum(tot.values()),
        "outside_district_pixels": sum(full.values()) - sum(tot.values()),
        "confusion": dict(tot),
        "metrics": {k: (round(v, 4) if v == v else None)
                    for k, v in m_tot.items()},
        "delta_iou": round(delta, 4) if delta is not None else None,
        "whole_window_diagnostic": {
            "n_valid_pixels": sum(full.values()), "confusion": full,
            "metrics": {key: (round(value, 4) if np.isfinite(value) else None)
                        for key, value in metrics(**full).items()},
        },
    }

    out_dir.mkdir(parents=True, exist_ok=True)

    # 各产物写到 out_dir 下。不用 chdir：chdir 后写相对文件名无法静态
    # 确认是否越界，也会改变调用方的 cwd（make_viz 曾依赖这一点）。
    # run_dir 由白名单的 --run 与 __file__ 派生，见 main() 开头校验。
    if rows:
        (out_dir / "yunlong_per_window.csv").write_text(
            _csv_text(rows), encoding="utf-8-sig")

    np.savez_compressed(
        out_dir / "yunlong_pred.npz",
        ids=np.array(list(preds.keys())),
        **{"pred_" + k: v["pred"] for k, v in preds.items()},
        **{"prob_" + k: v["prob"] for k, v in preds.items()})

    (out_dir / "transfer_metrics.json").write_text(
        json.dumps(rep, ensure_ascii=False, indent=2), encoding="utf-8")

    log("=" * 64)
    log("零样本迁移结果  五华 → 云龙")
    log("=" * 64)
    log("窗数 %d（跳过 %d）  阈值 %.2f"
        % (len(rows), len(skipped), args.threshold))
    log("混淆矩阵  TP %d  FP %d  FN %d  TN %d"
        % (tot["tp"], tot["fp"], tot["fn"], tot["tn"]))
    log("IoU       %.4f" % m_tot["iou"])
    log("F1        %.4f" % m_tot["f1"])
    log("Precision %.4f" % m_tot["precision"])
    log("Recall    %.4f" % m_tot["recall"])
    log("OA        %.4f" % m_tot["oa"])
    log("-" * 64)
    if delta is not None:
        log("五华开发验证 IoU %.4f  →  云龙界内标注窗 %.4f   ΔIoU %.4f"
            % (val_iou, m_tot["iou"], delta))
    log("-" * 64)
    log("产物目录 " + str(out_dir))

    if not args.no_viz and preds:
        make_viz(out_dir, preds, rows, args.threshold)

    return 0


def _csv_text(rows):
    """把逐窗记录序列化成 CSV 文本（带 BOM，便于 Excel 直接打开）。"""
    buf = io.StringIO()
    w = csv.DictWriter(buf, fieldnames=list(rows[0].keys()))
    w.writeheader()
    w.writerows(rows)
    return buf.getvalue()


def make_viz(out_dir, preds, rows, threshold):
    """四栏对比：概率 / 真值 / 概率热图 / 误差着色。"""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from matplotlib.patches import Patch
    except ImportError:
        log("matplotlib 不可用，跳过可视化")
        return

    ranked = sorted(rows, key=lambda r: -r["gt_px"])
    if not ranked:
        return

    cand = [0, len(ranked) // 3, 2 * len(ranked) // 3, len(ranked) - 1]
    idx = sorted(set(min(i, len(ranked) - 1) for i in cand))
    picks = [ranked[i]["id"] for i in idx]

    fig, axes = plt.subplots(len(picks), 4,
                             figsize=(15.5, 3.8 * len(picks)), dpi=115)
    if len(picks) == 1:
        axes = axes.reshape(1, -1)

    titles = ["Probability (buildings)", "Reference (Yunlong)",
              "Probability (magma)", "Error map (t=%.2f)" % threshold]
    for c, t in enumerate(titles):
        axes[0, c].set_title(t, fontsize=10)

    for r, wid in enumerate(picks):
        d = preds[wid]
        pred, prob, gt = d["pred"], d["prob"].astype(np.float32), d["gt"]
        valid = (gt != 255)

        axes[r, 0].imshow(prob, cmap="viridis", vmin=0, vmax=1,
                          interpolation="nearest")
        axes[r, 0].set_ylabel("%s\nGT %d px" % (wid, int((gt == 1).sum())),
                              fontsize=9)

        axes[r, 1].imshow(np.where(valid, gt, 0.5), cmap="gray",
                          vmin=0, vmax=1, interpolation="nearest")

        axes[r, 2].imshow(prob, cmap="magma", vmin=0, vmax=1,
                          interpolation="nearest")

        vis = np.zeros((*pred.shape, 3), dtype=np.float32)
        vis[..., 1] = (pred == 1) & (gt == 1) & valid
        vis[..., 0] = (pred == 1) & (gt == 0) & valid
        vis[..., 2] = (pred == 0) & (gt == 1) & valid
        vis[valid & (pred == 0) & (gt == 0)] = 0.92
        vis[~valid] = 0.45
        axes[r, 3].imshow(vis, interpolation="nearest")

        for c in range(4):
            axes[r, c].set_xticks([])
            axes[r, c].set_yticks([])

    handles = [Patch(color=(0, 0.8, 0), label="TP correct"),
               Patch(color=(0.9, 0, 0), label="FP false alarm"),
               Patch(color=(0, 0, 0.9), label="FN missed"),
               Patch(color=(0.92, 0.92, 0.92), label="TN background")]
    fig.legend(handles=handles, loc="lower center", ncol=4, fontsize=9,
               frameon=False, bbox_to_anchor=(0.5, 0.005))
    fig.suptitle("Zero-shot transfer: Wuhua -> Yunlong", fontsize=12)
    fig.tight_layout(rect=(0, 0.03, 1, 0.97))

    fig.savefig(out_dir / "yunlong_transfer_viz.png")
    plt.close(fig)
    log("对比图 yunlong_transfer_viz.png")

if __name__ == "__main__":
    sys.exit(main())
