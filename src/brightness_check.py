# MAE na val po sztucznej zmianie jasności obrazów
# python src/brightness_check.py --runs finetune_mse finetune_brightness
import argparse

import numpy as np
import pandas as pd
import torch
from PIL import Image

from baseline import mean_intensity
from dataset import IMAGES_DIR, load_split
from metrics import mae
from model import get_device, load_model
from preprocessing import denormalize_target, resize_gray, to_model_input

FACTORS = [0.7, 0.85, 1.0, 1.15, 1.3]
BATCH_SIZE = 32


def load_images(files, height, width):
    images = []
    for name in files:
        with Image.open(IMAGES_DIR / name) as image:
            images.append(resize_gray(image, height, width))
    return images


def change_brightness(images, factor):
    return [np.clip(gray * factor, 0, 255) for gray in images]


@torch.inference_mode()
def predict_images(model, images, device):
    outputs = []
    for i in range(0, len(images), BATCH_SIZE):
        batch = np.stack([to_model_input(gray) for gray in images[i:i + BATCH_SIZE]])
        outputs.append(model(torch.from_numpy(batch).to(device)).squeeze(1).cpu().numpy())
    return denormalize_target(np.concatenate(outputs))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs", nargs="+", required=True)
    args = parser.parse_args()

    device = get_device()
    train, val = load_split("train"), load_split("val")
    y_true = val["count"].to_numpy()
    rows = []

    slope, intercept = np.polyfit(mean_intensity(train["file"]), train["count"], deg=1)
    originals = load_images(val["file"], 520, 696)
    row = {"model": "linear_on_brightness"}
    for factor in FACTORS:
        means = np.array([gray.mean() for gray in change_brightness(originals, factor)])
        row[f"x{factor}"] = mae(y_true, slope * means + intercept)
    rows.append(row)

    for name in args.runs:
        model, run_args = load_model(f"runs/{name}/best.pt", device)
        images = load_images(val["file"], run_args["height"], run_args["width"])
        row = {"model": name}
        for factor in FACTORS:
            row[f"x{factor}"] = mae(y_true, predict_images(model, change_brightness(images, factor), device))
        rows.append(row)

    results = pd.DataFrame(rows).round(2)
    print(results.to_string(index=False))
    results.to_csv("experiments/brightness_check.csv", index=False)


if __name__ == "__main__":
    main()
