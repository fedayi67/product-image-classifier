"""Sort product photos into categories, and hand unclear ones to a person."""
import gzip
from pathlib import Path

import numpy as np
import torch
from torch import nn

ROOT = Path(__file__).resolve().parent
MODEL = ROOT / "models" / "classifier.pt"
CLASSES = ["T-shirt", "Trousers", "Pullover", "Dress", "Coat", "Sandal", "Shirt", "Trainer", "Bag", "Ankle boot"]


def load_split(name):
    """name is 'train' or 't10k'. Returns uint8 images (n, 28, 28) and labels."""
    with gzip.open(ROOT / "data" / f"{name}-images-idx3-ubyte.gz") as f:
        images = np.frombuffer(f.read(), np.uint8, offset=16).reshape(-1, 28, 28)
    with gzip.open(ROOT / "data" / f"{name}-labels-idx1-ubyte.gz") as f:
        labels = np.frombuffer(f.read(), np.uint8, offset=8)
    return images, labels


def to_tensor(images):
    return (torch.from_numpy(np.array(images, dtype=np.float32)).unsqueeze(1) / 255 - 0.286) / 0.353


def build_model():
    def block(a, b):
        return [nn.Conv2d(a, b, 3, padding=1, bias=False), nn.BatchNorm2d(b), nn.ReLU(), nn.MaxPool2d(2)]

    return nn.Sequential(*block(1, 32), *block(32, 64), *block(64, 128), nn.Flatten(),
                         nn.Dropout(0.3), nn.Linear(128 * 9, 10))


def load_model(path=MODEL):
    model = build_model()
    model.load_state_dict(torch.load(path, weights_only=True))
    return model.eval()


@torch.no_grad()
def predict(model, images, batch=1000):
    """Category probabilities, shape (n, 10)."""
    model.eval()
    x = to_tensor(images)
    return torch.cat([model(x[i:i + batch]).softmax(1) for i in range(0, len(x), batch)]).numpy()


def pick_threshold(probabilities, labels, target=0.98):
    """Lowest confidence at which the automatically sorted photos reach the target accuracy."""
    confidence = probabilities.max(1)
    correct = probabilities.argmax(1) == labels
    order = np.argsort(-confidence)
    accuracy = np.cumsum(correct[order]) / np.arange(1, len(order) + 1)
    # only cut between different confidence values, so ties stay together
    last_of_tie = np.append(confidence[order][1:] != confidence[order][:-1], True)
    good = np.flatnonzero((accuracy >= target) & last_of_tie)
    return float(confidence[order][good[-1]]) if len(good) else 1.01


def route(probabilities, threshold):
    """Category number for clear photos, -1 for photos a person should check."""
    return np.where(probabilities.max(1) >= threshold, probabilities.argmax(1), -1)
