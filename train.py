"""Train, choose the confidence cut-off on validation photos, then score the test photos once."""
import json

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from torch import nn

from catalog import CLASSES, MODEL, ROOT, build_model, load_split, pick_threshold, predict, route, to_tensor

EPOCHS, BATCH, TARGET = 8, 256, 0.98


def main():
    torch.manual_seed(0)
    images, labels = load_split("train")
    order = np.random.default_rng(0).permutation(len(images))
    val, train = order[:10_000], order[10_000:]
    x, y = to_tensor(images[train]), torch.from_numpy(labels[train].astype(np.int64))

    model = build_model()
    optimizer = torch.optim.AdamW(model.parameters(), weight_decay=0.01)
    steps = EPOCHS * (len(x) // BATCH + 1)
    schedule = torch.optim.lr_scheduler.OneCycleLR(optimizer, max_lr=0.004, total_steps=steps)
    for epoch in range(EPOCHS):
        model.train()
        for batch in torch.randperm(len(x)).split(BATCH):
            photos = x[batch]
            flip = torch.rand(len(photos)) < 0.5
            photos[flip] = photos[flip].flip(-1)
            loss = nn.functional.cross_entropy(model(photos), y[batch])
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            schedule.step()
        accuracy = (predict(model, images[val]).argmax(1) == labels[val]).mean()
        print(f"epoch {epoch + 1}: validation accuracy {accuracy:.3f}", flush=True)
    MODEL.parent.mkdir(exist_ok=True)
    torch.save(model.state_dict(), MODEL)

    threshold = pick_threshold(predict(model, images[val]), labels[val], TARGET)
    test_images, test_labels = load_split("t10k")
    p = predict(model, test_images)
    sent = route(p, threshold)
    auto = sent >= 0
    guess = p.argmax(1)

    small = train[:15_000]
    simple = LogisticRegression(max_iter=200).fit(images[small].reshape(-1, 784) / 255.0, labels[small])
    confusion = np.zeros((10, 10), int)
    np.add.at(confusion, (test_labels, guess), 1)
    result = {
        "test_photos": len(test_labels),
        "accuracy_all": float((guess == test_labels).mean()),
        "accuracy_logistic_regression": float(simple.score(test_images.reshape(-1, 784) / 255.0, test_labels)),
        "confidence_cutoff": threshold,
        "share_sorted_automatically": float(auto.mean()),
        "accuracy_sorted_automatically": float((sent[auto] == test_labels[auto]).mean()),
        "accuracy_if_model_guessed_the_rest": float((guess[~auto] == test_labels[~auto]).mean()),
        "category": {c: {"accuracy": float(confusion[i, i] / confusion[i].sum()),
                         "sent_to_person": float((~auto)[test_labels == i].mean())} for i, c in enumerate(CLASSES)},
        "confusion": confusion.tolist(),
    }
    (ROOT / "results").mkdir(exist_ok=True)
    (ROOT / "results" / "scores.json").write_text(json.dumps(result, indent=1))
    print(json.dumps({k: v for k, v in result.items() if k != "confusion"}, indent=1))


if __name__ == "__main__":
    main()
