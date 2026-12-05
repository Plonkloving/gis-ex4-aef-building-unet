"""Evaluate AEF checkpoints on the same aligned Wuhua pixels.

Reuse each checkpoint's own normalization. Average building probabilities for
each labeled, valid pixel across overlapping patches, then score it once.
"""

import argparse
import json
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
DATA = HERE.parents[1] / "data" / "dataset"
VAL_BLOCKS = (4, 30, 34)


def score_unique(prob, label, valid, row, col, threshold=0.5):
    """Compute confusion counts and loss after equal-weight geographic fusion."""
    eligible = valid & (label != 255)
    patch, dy, dx = np.nonzero(eligible)
    if not patch.size:
        raise ValueError("No labeled, valid pixels in this split")

    width = int(col.max()) + label.shape[2]
    pixel = (row[patch].astype(np.int64) + dy) * width + col[patch] + dx
    _, first, group = np.unique(pixel, return_index=True, return_inverse=True)
    targets = label[eligible]
    truth = targets[first]
    if not np.array_equal(truth[group], targets):
        raise ValueError("Overlapping patches disagree on reference labels")

    p = np.bincount(group, weights=prob[eligible]) / np.bincount(group)
    predicted = p >= threshold
    building = truth == 1
    tp = int(np.count_nonzero(predicted & building))
    fp = int(np.count_nonzero(predicted & ~building))
    fn = int(np.count_nonzero(~predicted & building))
    tn = int(len(p) - tp - fp - fn)
    eps = 1e-6
    dice_loss = float(1 - (2 * np.dot(p, truth) + eps) / (p.sum() + truth.sum() + eps))
    bce = float(-np.log(np.clip(np.where(building, p, 1 - p), eps, 1 - eps)).mean())

    return {
        "n_pixels": len(p), "tp": tp, "fp": fp, "fn": fn, "tn": tn,
        "iou": tp / max(1, tp + fp + fn),
        "precision": tp / max(1, tp + fp),
        "recall": tp / max(1, tp + fn),
        "f1": 2 * tp / max(1, 2 * tp + fp + fn),
        "oa": (tp + tn) / len(p),
        "loss": 0.8 * dice_loss + 0.2 * bce,
        "dice_loss": dice_loss, "bce": bce,
    }


def main():
    import torch
    from modeling.aef_unet import AEFUNet

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", nargs="+", help="Run names in outputs/, e.g. v12")
    parser.add_argument("--dataset", type=Path, default=DATA / "aef_v12_aligned/wuhua_patches.npz")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--batch-size", type=int, default=32)
    args = parser.parse_args()
    device = args.device
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    with np.load(args.dataset, allow_pickle=False) as data:
        feat, label, valid, block, row, col = (data[key] for key in (
            "feat", "label", "valid", "block", "row", "col",
        ))
    val = np.isin(block, VAL_BLOCKS)
    if set(block[val].tolist()) != set(VAL_BLOCKS):
        raise ValueError(f"Dataset is missing validation blocks: {VAL_BLOCKS}")

    results = {}
    for run in args.runs:
        run_dir = HERE / "outputs" / run
        stats_path = DATA / "aef/norm_stats.json" if run == "v12" else run_dir / "norm_stats.json"
        stats = json.loads(stats_path.read_text(encoding="utf-8-sig"))
        mean = np.array(stats["mean"], dtype=np.float32)
        std = np.array(stats["std"], dtype=np.float32)
        checkpoint = torch.load(run_dir / "best.pth", map_location="cpu", weights_only=True)
        if tuple(checkpoint["info"]["val_blocks"]) != VAL_BLOCKS:
            raise ValueError(f"{run} was trained with a different validation split")
        model = AEFUNet(**checkpoint["model_kwargs"])
        model.load_state_dict(checkpoint["state_dict"])
        model.to(device).eval()

        probabilities = np.empty(label.shape, dtype=np.float32)
        with torch.inference_mode():
            for start in range(0, len(feat), args.batch_size):
                batch = slice(start, start + args.batch_size)
                x = (feat[batch] - mean) / std
                x[~valid[batch]] = 0
                tensor = torch.from_numpy(x.transpose(0, 3, 1, 2)).to(device)
                probabilities[batch] = model(tensor).softmax(dim=1)[:, 1].cpu().numpy()

        results[run] = {"epoch": checkpoint["epoch"], "norm_stats": str(stats_path),
                        "model_kwargs": checkpoint["model_kwargs"],
                        "n_params": model.n_params()}
        for split, subset in (("train", ~val), ("val", val)):
            results[run][split] = score_unique(
                probabilities[subset], label[subset], valid[subset], row[subset], col[subset]
            )

    print(json.dumps({
        "dataset": str(args.dataset), "device": device, "threshold": 0.5,
        "loss": "0.8 * dice_loss + 0.2 * bce on unique labeled pixels",
        "val_blocks": VAL_BLOCKS, "runs": results,
    }, indent=2))


if __name__ == "__main__":
    main()
