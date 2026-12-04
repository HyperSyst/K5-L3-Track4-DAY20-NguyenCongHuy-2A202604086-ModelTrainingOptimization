"""Train and evaluate the Day 20 MLP on UCI Optical Recognition of Handwritten Digits."""
from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone, timedelta
from hashlib import sha256
from pathlib import Path
import re
import sys
from time import perf_counter
from urllib.request import urlopen
from zipfile import ZipFile

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import sklearn
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split
import torch
from torch import nn
from torch.nn import functional as F

from common import LAB, RUNS, file_digest, read_json, write_json


URL = "https://archive.ics.uci.edu/static/public/80/optical+recognition+of+handwritten+digits.zip"
ARCHIVE_SHA256 = "0d7b054fea010270e9b3f06411c654c5e59547732ad626381980baffe0a23fb0"
SPLIT_SEED = 2020
EPOCHS = 16
BATCH = 64
SETTINGS = {
    "base": {},
    "lr": {"lr": 0.03},
    "cosine": {"schedule": "cosine"},
    "shift": {"shift_probability": 0.25},
}


def load_member(archive: Path, member: str) -> tuple[np.ndarray, np.ndarray]:
    with ZipFile(archive) as data, data.open(member) as stream:
        matrix = np.loadtxt(stream, delimiter=",", dtype=np.uint8)
    return matrix[:, :64].copy(), matrix[:, 64].astype(np.int64)


def dataset_archive() -> Path:
    path = LAB / "data" / "optdigits.zip"
    if not path.exists():
        with urlopen(URL, timeout=30) as response:
            content = response.read()
        if sha256(content).hexdigest() != ARCHIVE_SHA256:
            raise ValueError("Downloaded UCI archive does not match the recorded SHA-256.")
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(content)
    if file_digest(path) != ARCHIVE_SHA256:
        raise ValueError(f"Invalid SHA-256 for {path}")
    return path


def development(archive: Path):
    raw_x, raw_y = load_member(archive, "optdigits.tra")
    _, first = np.unique(raw_x, axis=0, return_index=True)
    rows = np.sort(first)
    train, val = train_test_split(rows, test_size=0.20, random_state=SPLIT_SEED, stratify=raw_y[rows])
    return raw_x, raw_y, train, val


def images(raw: np.ndarray) -> torch.Tensor:
    return torch.as_tensor(raw, dtype=torch.float32) / 16


def model() -> nn.Sequential:
    return nn.Sequential(nn.Linear(64, 64), nn.ReLU(), nn.Linear(64, 10))


def shift_images(x: torch.Tensor, probability: float, rng: torch.Generator) -> torch.Tensor:
    move = torch.rand(len(x), generator=rng) < probability
    direction = torch.randint(4, (len(x),), generator=rng)
    image = x.reshape(-1, 8, 8)
    padded = F.pad(image, (1, 1, 1, 1))
    result = image.clone()
    for i, (row, col) in enumerate(((0, 1), (2, 1), (1, 0), (1, 2))):
        mask = move & (direction == i)
        result[mask] = padded[mask, row:row + 8, col:col + 8]
    return result.flatten(1)


@torch.inference_mode()
def score(net, x, y):
    logits = net(x)
    conf, pred = logits.softmax(dim=1).max(dim=1)
    metrics = {
        "acc": accuracy_score(y, pred),
        "macro_f1": f1_score(y, pred, labels=list(range(10)), average="macro", zero_division=0),
        "loss": F.cross_entropy(logits, y).item(),
        "n": len(y),
        "correct": int((pred == y).sum()),
    }
    return metrics, pred.numpy(), conf.numpy()


def baseline_figures(history, raw_x, errors, run):
    epochs = [row["epoch"] for row in history]
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.4), layout="constrained")
    for axis, ylabel, key in zip(axes[:2], ["Cross-entropy", "Accuracy (%)"], ["loss", "acc"]):
        for split, color in [("train", "#235789"), ("val", "#c45126")]:
            scale = 100 if key == "acc" else 1
            axis.plot(epochs, [scale * row[f"{split}_{key}"] for row in history], label=split, color=color)
        axis.set_ylabel(ylabel)
        axis.legend()
    axes[2].plot(epochs, [row["lr"] for row in history], color="#235789")
    axes[2].set_ylabel("Learning rate")
    for axis in axes:
        axis.set_xlabel("Epoch")
        axis.set_xticks([1, 4, 8, 12, 16])
        axis.grid(alpha=0.2)
    fig.suptitle("Optdigits baseline · seed 0")
    fig.savefig(run / "n20_curves.png", dpi=160)
    plt.close(fig)

    if errors:
        fig, axes = plt.subplots(1, len(errors), figsize=(7.2, 3), layout="constrained", squeeze=False)
        for axis, error in zip(axes[0], errors):
            row, true, pred, conf = (error[field] for field in ("row", "true", "pred", "confidence"))
            axis.imshow(raw_x[row - 1].reshape(8, 8), cmap="gray", vmin=0, vmax=16, interpolation="nearest")
            axis.set_title(f"Row {row} | {true} → {pred}\nSoftmax {conf:.1%}", fontsize=10)
            axis.axis("off")
        fig.suptitle("Baseline validation errors · true → predicted")
        output = LAB / "figures" / "optdigits_val_errors.png"
        output.parent.mkdir(exist_ok=True)
        fig.savefig(output, dpi=160)
        plt.close(fig)


def train(archive, data, name, config, seed):
    raw_x, raw_y, train_rows, val_rows = data
    run = RUNS / name
    run.mkdir(parents=True, exist_ok=False)
    torch.manual_seed(seed)
    order = torch.Generator().manual_seed(seed)
    transforms = torch.Generator().manual_seed(seed)
    x_train, x_val = images(raw_x[train_rows]), images(raw_x[val_rows])
    y_train, y_val = torch.from_numpy(raw_y[train_rows]), torch.from_numpy(raw_y[val_rows])
    settings = {"lr": 0.01, "schedule": "constant", "shift_probability": 0.0, **SETTINGS[config]}
    net = model()
    optimizer = torch.optim.SGD(net.parameters(), lr=settings["lr"], momentum=0.9)
    scheduler = None
    if settings["schedule"] == "cosine":
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=EPOCHS - 1, eta_min=0.001
        )

    started = perf_counter()
    history = []
    with (run / "results.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(
            stream, ["epoch", "lr", "train_loss", "val_loss", "train_acc", "val_acc", "val_macro_f1"]
        )
        writer.writeheader()
        for epoch in range(1, EPOCHS + 1):
            current_lr = optimizer.param_groups[0]["lr"]
            for idx in torch.randperm(len(y_train), generator=order).split(BATCH):
                batch = x_train[idx]
                if settings["shift_probability"]:
                    batch = shift_images(batch, settings["shift_probability"], transforms)
                optimizer.zero_grad(set_to_none=True)
                F.cross_entropy(net(batch), y_train[idx]).backward()
                optimizer.step()
            train_metrics, _, _ = score(net, x_train, y_train)
            val_metrics, val_pred, confidence = score(net, x_val, y_val)
            row = {
                "epoch": epoch, "lr": current_lr,
                "train_loss": train_metrics["loss"], "val_loss": val_metrics["loss"],
                "train_acc": train_metrics["acc"], "val_acc": val_metrics["acc"],
                "val_macro_f1": val_metrics["macro_f1"],
            }
            history.append(row)
            writer.writerow(row)
            if scheduler is not None and epoch < EPOCHS:
                scheduler.step()

    elapsed = perf_counter() - started
    weights = run / "weights" / "last.pt"
    weights.parent.mkdir()
    torch.save(net.state_dict(), weights)
    write_json({
        "args": {"seed": seed, "epochs": EPOCHS, "batch": BATCH, "device": "cpu",
                 "optimizer": "SGD", "momentum": 0.9, **settings},
        "dataset": {"archive_sha256": file_digest(archive), "split_seed": SPLIT_SEED,
                    "development": len(raw_x), "train": len(train_rows), "val": len(val_rows),
                    "development_duplicates_removed": len(raw_x) - len(train_rows) - len(val_rows)},
        "env": {"python": sys.version.split()[0], "torch": torch.__version__,
                "numpy": np.__version__, "sklearn": sklearn.__version__,
                "matplotlib": matplotlib.__version__, "torch_threads": torch.get_num_threads()},
        "weights_sha256": file_digest(weights), "seconds": elapsed,
    }, run / "run.json")
    val_metrics.update(run=name, epoch=EPOCHS, split="val")
    if name == "base_s0":
        wrong = np.flatnonzero(val_pred != y_val.numpy())
        ranked = wrong[np.argsort(-confidence[wrong], kind="stable")[:3]]
        errors = [{"row": int(val_rows[i] + 1), "true": int(y_val[i]),
                   "pred": int(val_pred[i]), "confidence": float(confidence[i])} for i in ranked]
        val_metrics["error_examples"] = errors
        baseline_figures(history, raw_x, errors, run)
    write_json(val_metrics, run / "eval_val.json")
    print(f"{name}: val acc={val_metrics['acc']:.4%}, macro F1={val_metrics['macro_f1']:.4%}, {elapsed:.2f}s")


def final_test(archive, name):
    run = RUNS / name
    metadata = read_json(run / "run.json")
    weights = run / "weights" / "last.pt"
    if not (run / "eval_val.json").is_file() or file_digest(weights) != metadata["weights_sha256"]:
        raise ValueError("Final test requires the same checkpoint used for validation.")
    net = model()
    net.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True))
    log = RUNS / "TEST_LOG.txt"
    with log.open("x", encoding="utf-8") as stream:
        now = datetime.now(timezone(timedelta(hours=7)))
        stream.write(f"{now:%Y-%m-%d %H:%M:%S}  {name}\n")
    development_x, _ = load_member(archive, "optdigits.tra")
    x, y = load_member(archive, "optdigits.tes")
    development_images = {row.tobytes() for row in development_x}
    keep = np.array([row.tobytes() not in development_images for row in x])
    metrics, _, _ = score(net, images(x[keep]), torch.from_numpy(y[keep]))
    metrics.update(run=name, split="test", epoch=metadata["args"]["epochs"], decision="argmax",
                   duplicates_with_development_removed=int((~keep).sum()))
    write_json(metrics, run / "eval_test.json")
    print(f"{name}: test acc={metrics['acc']:.4%}, macro F1={metrics['macro_f1']:.4%}")


def run_name(name):
    match = re.fullmatch(r"([a-z]+)_s([0-9]+)", name)
    if match is None or match[1] not in SETTINGS:
        raise argparse.ArgumentTypeError(f"Expected a run name like base_s0 with config in {', '.join(SETTINGS)}")
    return name, match[1], int(match[2])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("train").add_argument("runs", nargs="+", type=run_name)
    commands.add_parser("test").add_argument("run", type=run_name)
    args = parser.parse_args()
    torch.set_num_threads(1)
    archive = dataset_archive()
    if args.command == "train":
        data = development(archive)
        for run in args.runs:
            train(archive, data, *run)
    else:
        final_test(archive, args.run[0])


if __name__ == "__main__":
    main()
