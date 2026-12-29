import numpy as np
import torch
from torch import nn
from torchvision.models import ResNet18_Weights, resnet18

from preprocessing import denormalize_target


def get_device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def build_model(strategy):
    model = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1)
    if strategy == "frozen":
        for parameter in model.parameters():
            parameter.requires_grad = False
    model.fc = nn.Linear(model.fc.in_features, 1)
    return model


def set_training_mode(model, strategy):
    model.train()
    if strategy == "frozen":
        # w train() BatchNorm zmieniałby statystyki mimo zamrożonych wag
        model.eval()


@torch.inference_mode()
def predict(model, loader, device):
    model.eval()
    targets, outputs = [], []
    for x, y in loader:
        targets.append(y.numpy())
        outputs.append(model(x.to(device)).squeeze(1).cpu().numpy())
    y_true = denormalize_target(np.concatenate(targets))
    y_pred = denormalize_target(np.concatenate(outputs))
    return y_true, y_pred


def load_model(path, device):
    checkpoint = torch.load(path, map_location=device)
    model = resnet18()
    model.fc = nn.Linear(model.fc.in_features, 1)
    model.load_state_dict(checkpoint["state_dict"])
    return model.to(device).eval(), checkpoint["args"]
