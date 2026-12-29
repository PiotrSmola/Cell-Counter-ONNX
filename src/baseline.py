# python src/baseline.py --split val
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

from dataset import IMAGES_DIR, load_split
from metrics import mae, rmse


def mean_intensity(files):
    values = []
    for name in files:
        with Image.open(IMAGES_DIR / name) as image:
            values.append(np.asarray(image, dtype=np.float32).mean())
    return np.array(values)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", default="val", choices=["val", "test"])
    args = parser.parse_args()

    train = load_split("train")
    evaluated = load_split(args.split)
    y_true = evaluated["count"].to_numpy()

    pred_mean = np.full(len(evaluated), train["count"].mean())

    slope, intercept = np.polyfit(mean_intensity(train["file"]), train["count"], deg=1)
    pred_linear = slope * mean_intensity(evaluated["file"]) + intercept

    results = pd.DataFrame([
        {"baseline": "mean_of_train", "mae": mae(y_true, pred_mean), "rmse": rmse(y_true, pred_mean)},
        {"baseline": "linear_on_brightness", "mae": mae(y_true, pred_linear), "rmse": rmse(y_true, pred_linear)},
    ]).round(3)
    print(f"count = {slope:.3f} * jasność + ({intercept:.3f})")
    print(results.to_string(index=False))

    out_path = Path("experiments") / f"baselines_{args.split}.csv"
    out_path.parent.mkdir(exist_ok=True)
    results.to_csv(out_path, index=False)


if __name__ == "__main__":
    main()
