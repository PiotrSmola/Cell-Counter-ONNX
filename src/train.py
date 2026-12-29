# python src/train.py --name frozen --strategy frozen --lr 1e-3
# python src/train.py --name finetune --strategy finetune --lr 1e-4
import argparse
import csv
import random
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

from dataset import CellDataset
from metrics import mae, rmse
from model import build_model, get_device, predict, set_training_mode
from preprocessing import INPUT_HEIGHT, INPUT_WIDTH

RUNS_CSV = Path("experiments/runs.csv")
HISTORY_DIR = Path("experiments/history")
CHECKPOINT_DIR = Path("runs")


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--name", required=True)
    parser.add_argument("--strategy", required=True, choices=["frozen", "finetune"])
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--loss", default="mse", choices=["mse", "l1"])
    parser.add_argument("--height", type=int, default=INPUT_HEIGHT)
    parser.add_argument("--width", type=int, default=INPUT_WIDTH)
    parser.add_argument("--brightness", type=float, default=0.0, help="0.3 = jasność losowo od -30%% do +30%%")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--workers", type=int, default=4)
    return parser.parse_args()


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def make_loader(dataset, args, shuffle):
    return DataLoader(dataset, batch_size=args.batch_size, shuffle=shuffle,
                      num_workers=args.workers, persistent_workers=args.workers > 0)


def train_one_epoch(model, loader, loss_fn, optimizer, args, device):
    set_training_mode(model, args.strategy)
    total = 0.0
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        optimizer.zero_grad()
        loss = loss_fn(model(x).squeeze(1), y)
        loss.backward()
        optimizer.step()
        total += loss.item() * len(y)
    return total / len(loader.dataset)


def train(args):
    set_seed(args.seed)
    device = get_device()
    train_set = CellDataset("train", args.height, args.width, training=True, brightness=args.brightness)
    val_set = CellDataset("val", args.height, args.width)
    train_loader = make_loader(train_set, args, shuffle=True)
    val_loader = make_loader(val_set, args, shuffle=False)

    model = build_model(args.strategy).to(device)
    trainable = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.Adam(trainable, lr=args.lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    loss_fn = nn.MSELoss() if args.loss == "mse" else nn.L1Loss()

    checkpoint_path = CHECKPOINT_DIR / args.name / "best.pt"
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    history = []
    best = {"best_epoch": 0, "val_mae": float("inf"), "val_rmse": float("inf")}

    for epoch in range(1, args.epochs + 1):
        train_loss = train_one_epoch(model, train_loader, loss_fn, optimizer, args, device)
        scheduler.step()
        y_true, y_pred = predict(model, val_loader, device)
        val_mae, val_rmse = mae(y_true, y_pred), rmse(y_true, y_pred)
        history.append([epoch, round(train_loss, 6), round(val_mae, 4), round(val_rmse, 4)])
        print(f"epoka {epoch:2d}  loss {train_loss:.5f}  val MAE {val_mae:.3f}  val RMSE {val_rmse:.3f}", flush=True)

        if val_mae < best["val_mae"]:
            best = {"best_epoch": epoch, "val_mae": val_mae, "val_rmse": val_rmse}
            torch.save({"state_dict": model.state_dict(), "args": vars(args), **best}, checkpoint_path)

    save_history(args.name, history)
    return best


def save_history(name, history):
    HISTORY_DIR.mkdir(parents=True, exist_ok=True)
    with open(HISTORY_DIR / f"{name}.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["epoch", "train_loss", "val_mae", "val_rmse"])
        writer.writerows(history)


def log_run(args, status, seconds, best):
    row = {"date": datetime.now().strftime("%Y-%m-%d %H:%M"), **vars(args),
           "device": str(get_device()), "status": status, "seconds": round(seconds),
           "best_epoch": "", "val_mae": "", "val_rmse": ""}
    if best:
        row.update(best_epoch=best["best_epoch"], val_mae=round(best["val_mae"], 3),
                   val_rmse=round(best["val_rmse"], 3))
    RUNS_CSV.parent.mkdir(exist_ok=True)
    is_new = not RUNS_CSV.exists()
    with open(RUNS_CSV, "a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(row))
        if is_new:
            writer.writeheader()
        writer.writerow(row)


def main():
    args = parse_args()
    start = time.time()
    try:
        best = train(args)
    except BaseException as error:  # łapie też Ctrl+C, żeby przerwany trening trafił do logu
        log_run(args, type(error).__name__, time.time() - start, None)
        raise
    log_run(args, "ok", time.time() - start, best)
    print(f"najlepsza epoka {best['best_epoch']}: val MAE {best['val_mae']:.3f}, val RMSE {best['val_rmse']:.3f}")


if __name__ == "__main__":
    main()
