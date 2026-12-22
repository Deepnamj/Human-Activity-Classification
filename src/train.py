"""Train and evaluate. Usage: python src/train.py --data data"""
import argparse
import csv
import json
from pathlib import Path

import cv2
import matplotlib
import numpy as np
import torch

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import ConfusionMatrixDisplay, classification_report, confusion_matrix

from model import CLASSES, fit, predict
from pose import features, largest_person, load_pose_model

ROOT = Path(__file__).resolve().parents[1]


def extract(data_dir, detector):
    out = {}
    for split in ["train", "validation", "test"]:
        X, y, names = [], [], []
        for label, cls in enumerate(CLASSES):
            for path in sorted((data_dir / split / cls).glob("*.jpg")):
                found = largest_person(detector, cv2.imread(str(path)))
                if found is None:
                    print("No person detected, skipped:", path.name)
                    continue
                box, kp = found
                X.append(features(kp, box))
                y.append(label)
                names.append(path.name)
        out[split] = (np.stack(X), np.array(y), names)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, default=ROOT / "data")
    args = ap.parse_args()
    torch.use_deterministic_algorithms(True)

    data = extract(args.data, load_pose_model())
    (Xtr, ytr, _), (Xva, yva, _), (Xte, yte, _) = (data[s] for s in ["train", "validation", "test"])
    net = fit(Xtr, ytr, Xva, yva)
    torch.save(net.state_dict(), ROOT / "models" / "pose_classifier.pt")

    pred = (predict(net, Xte) > 0.5).astype(int)
    results = {
        "test_images": int(len(yte)),
        "test_accuracy": float((pred == yte).mean()),
        "confusion_matrix": confusion_matrix(yte, pred).tolist(),
        "report": classification_report(yte, pred, target_names=CLASSES, output_dict=True),
    }

    # Leave one clothing group out: score on people the classifier has not seen
    with open(ROOT / "subject_groups.csv") as f:
        group_of = {r["file"]: r["group"] for r in csv.DictReader(f)}
    X = np.concatenate([data[s][0] for s in data])
    y = np.concatenate([data[s][1] for s in data])
    groups = np.array([group_of[n] for s in data for n in data[s][2]])
    held = {}
    for g in sorted(set(groups)):
        tr, te = groups != g, groups == g
        m = fit(X[tr], y[tr], epochs=60)
        held[g] = {"images": int(te.sum()),
                   "accuracy": float(((predict(m, X[te]) > 0.5) == y[te]).mean())}
    results["unseen_person"] = held

    out = ROOT / "results"
    out.mkdir(exist_ok=True)
    (out / "metrics.json").write_text(json.dumps(results, indent=2))
    ConfusionMatrixDisplay(np.array(results["confusion_matrix"]), display_labels=CLASSES).plot(cmap="Blues")
    plt.title("Test set")
    plt.tight_layout()
    plt.savefig(out / "confusion_matrix.png", dpi=150)
    print(json.dumps({k: v for k, v in results.items() if k != "report"}, indent=2))


if __name__ == "__main__":
    main()
