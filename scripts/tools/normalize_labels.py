"""把 labelme 标注文件里的标签统一为 buildings。

为什么需要
    labelme 的标签可手输，容易出现 building / Building / BUILDINGS 等变体。
    训练脚本按字符串取标签，一旦不一致就静默丢掉样本。本脚本统一为 buildings，
    并输出统计，便于核对。

用法
    python scripts/tools/normalize_labels.py --dry-run     # 只看不改
    python scripts/tools/normalize_labels.py               # 实际修改

只改 json 里的 label 字段，不动 points、imageData 等任何几何或图像数据。
"""

from __future__ import annotations

import argparse
import collections
import json
import sys
from pathlib import Path

ROOT = Path(r"E:\GIS理论方法作业\EX4\data\esri\2025")
TARGET = "buildings"

# 视作 buildings 的别名（全部小写比较）
ALIASES = {
    "building", "buildings", "building_footprint", "building footprint",
    "roof", "rooftop", "房屋", "建筑", "建筑物", "楼房",
}


def iter_jsons():
    for key in ("wuhua", "yunlong"):
        d = ROOT / key / "images"
        if d.is_dir():
            yield from sorted(d.glob("*.json"))


def main() -> int:
    ap = argparse.ArgumentParser(description="统一 labelme 标签名为 buildings")
    ap.add_argument("--dry-run", action="store_true", help="只报告，不写文件")
    ap.add_argument("--target", default=TARGET)
    args = ap.parse_args()

    files = list(iter_jsons())
    if not files:
        print("未找到任何 *.json 标注文件")
        return 0

    print(f"扫描 {len(files)} 个 json")
    seen = collections.Counter()
    changed_files = 0
    changed_shapes = 0
    skipped = collections.Counter()

    for p in files:
        try:
            raw = p.read_text(encoding="utf-8")
            d = json.loads(raw)
        except Exception as exc:
            print(f"  [跳过] {p.name}: {exc}")
            continue

        shapes = d.get("shapes") or []
        hit = False
        for s in shapes:
            lab = s.get("label")
            seen[lab] += 1
            if lab == args.target:
                continue
            if isinstance(lab, str) and lab.strip().lower() in ALIASES:
                s["label"] = args.target
                hit = True
                changed_shapes += 1
            else:
                skipped[lab] += 1

        if hit:
            changed_files += 1
            if not args.dry_run:
                p.write_text(json.dumps(d, ensure_ascii=False, indent=2),
                             encoding="utf-8")

    print("-" * 50)
    print("原始标签分布：")
    for lab, n in seen.most_common():
        print(f"  {lab!r}: {n}")
    if skipped:
        print("未识别（保持原样）：")
        for lab, n in skipped.most_common():
            print(f"  {lab!r}: {n}")
    print("-" * 50)
    mode = "（dry-run，未写入）" if args.dry_run else ""
    print(f"涉及文件 {changed_files}，多边形 {changed_shapes} → {args.target!r}{mode}")

    if args.dry_run and changed_files:
        print("\n去掉 --dry-run 即可实际写入")
    return 0


if __name__ == "__main__":
    sys.exit(main())
