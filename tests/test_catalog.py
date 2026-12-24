import json

import numpy as np

from catalog import CLASSES, ROOT, load_model, load_split, pick_threshold, predict, route


def test_probabilities():
    images, _ = load_split("t10k")
    p = predict(load_model(), images[:50])
    assert p.shape == (50, len(CLASSES))
    assert np.allclose(p.sum(1), 1, atol=1e-5)


def test_saved_scores_match_the_model():
    saved = json.loads((ROOT / "results" / "scores.json").read_text())
    images, labels = load_split("t10k")
    p = predict(load_model(), images)
    sent = route(p, saved["confidence_cutoff"])
    auto = sent >= 0
    assert abs((p.argmax(1) == labels).mean() - saved["accuracy_all"]) < 0.002
    assert abs(auto.mean() - saved["share_sorted_automatically"]) < 0.002
    assert abs((sent[auto] == labels[auto]).mean() - saved["accuracy_sorted_automatically"]) < 0.002


def test_threshold_reaches_target():
    p = np.array([[0.9, 0.1], [0.8, 0.2], [0.3, 0.7], [0.55, 0.45]])
    labels = np.array([0, 0, 1, 1])  # the least certain photo is wrong
    cut = pick_threshold(p, labels, target=1.0)
    assert cut == 0.7
    assert route(p, cut).tolist() == [0, 0, 1, -1]


def test_impossible_target_sends_everything_to_a_person():
    p = np.array([[0.9, 0.1], [0.8, 0.2]])
    assert (route(p, pick_threshold(p, np.array([1, 1]), 0.98)) == -1).all()
