# Używane w treningu i w API, dlatego bez PyTorcha.
import numpy as np
from PIL import Image

INPUT_HEIGHT = 384
INPUT_WIDTH = 512

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)

TARGET_SCALE = 100.0  # maksymalna liczba komórek w zbiorze


def resize_gray(image, height=INPUT_HEIGHT, width=INPUT_WIDTH):
    # PIL przyjmuje (szerokość, wysokość)
    resized = image.convert("L").resize((width, height), Image.BILINEAR)
    return np.asarray(resized)


def to_model_input(gray):
    scaled = gray.astype(np.float32) / 255.0
    channels = np.stack([scaled, scaled, scaled])
    return (channels - IMAGENET_MEAN[:, None, None]) / IMAGENET_STD[:, None, None]


def preprocess(image, height=INPUT_HEIGHT, width=INPUT_WIDTH):
    return to_model_input(resize_gray(image, height, width))


def normalize_target(count):
    return count / TARGET_SCALE


def denormalize_target(value):
    return value * TARGET_SCALE
